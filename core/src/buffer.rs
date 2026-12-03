//! Format-agnostic PCM sample storage.
//!
//! Nothing in this module is specific to audio clean-up: the same buffer type is
//! intended to carry the audio track of a video file in a later phase, which is
//! why the names avoid speaking of "podcasts" or "voice".

use crate::error::{CoreError, Result};

/// The shape of a stream of PCM frames: how fast it plays and how wide it is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AudioSpec {
    /// Frames per second.
    pub sample_rate: u32,
    /// Samples per frame.
    pub channels: u16,
}

impl AudioSpec {
    /// Build a spec, rejecting values that cannot describe real audio.
    pub fn new(sample_rate: u32, channels: u16) -> Result<Self> {
        if sample_rate == 0 {
            return Err(CoreError::InvalidArgument("sample rate must be > 0".into()));
        }
        if channels == 0 {
            return Err(CoreError::InvalidArgument(
                "channel count must be > 0".into(),
            ));
        }
        Ok(Self {
            sample_rate,
            channels,
        })
    }

    /// Same as [`AudioSpec::new`] but panics on invalid input. For tests and constants.
    pub fn new_unchecked(sample_rate: u32, channels: u16) -> Self {
        Self {
            sample_rate,
            channels,
        }
    }

    /// Channel count as a `usize`, which is what indexing wants.
    #[inline]
    pub fn channel_count(&self) -> usize {
        self.channels as usize
    }
}

/// Interleaved 32-bit float PCM, plus the spec needed to interpret it.
///
/// Samples are nominally in `[-1.0, 1.0]`; values outside that range are kept as
/// they are so that analysis stages can still see what a decoder produced.
#[derive(Debug, Clone, PartialEq)]
pub struct SampleBuffer {
    samples: Vec<f32>,
    spec: AudioSpec,
}

impl SampleBuffer {
    /// Wrap interleaved samples. The length must be a whole number of frames.
    pub fn new(samples: Vec<f32>, spec: AudioSpec) -> Result<Self> {
        if samples.len() % spec.channel_count() != 0 {
            return Err(CoreError::InvalidArgument(format!(
                "{} samples is not a whole number of {}-channel frames",
                samples.len(),
                spec.channels
            )));
        }
        Ok(Self { samples, spec })
    }

    /// An empty buffer with the given spec.
    pub fn empty(spec: AudioSpec) -> Self {
        Self {
            samples: Vec::new(),
            spec,
        }
    }

    /// A buffer of digital silence `frames` long.
    pub fn silence(spec: AudioSpec, frames: usize) -> Self {
        Self {
            samples: vec![0.0; frames * spec.channel_count()],
            spec,
        }
    }

    /// Build from per-channel planar data. Every plane must be the same length.
    pub fn from_planes(planes: &[Vec<f32>], sample_rate: u32) -> Result<Self> {
        if planes.is_empty() {
            return Err(CoreError::InvalidArgument("no channel planes".into()));
        }
        let frames = planes[0].len();
        if planes.iter().any(|p| p.len() != frames) {
            return Err(CoreError::InvalidArgument(
                "channel planes have differing lengths".into(),
            ));
        }
        let channels = u16::try_from(planes.len())
            .map_err(|_| CoreError::InvalidArgument("too many channels".into()))?;
        let spec = AudioSpec::new(sample_rate, channels)?;
        let mut samples = Vec::with_capacity(frames * planes.len());
        for frame in 0..frames {
            for plane in planes {
                samples.push(plane[frame]);
            }
        }
        Ok(Self { samples, spec })
    }

    /// The buffer's spec.
    #[inline]
    pub fn spec(&self) -> AudioSpec {
        self.spec
    }

    /// Interleaved samples.
    #[inline]
    pub fn samples(&self) -> &[f32] {
        &self.samples
    }

    /// Interleaved samples, mutably, for in-place stages.
    #[inline]
    pub fn samples_mut(&mut self) -> &mut [f32] {
        &mut self.samples
    }

    /// Replace the sample data, keeping the spec. The length must stay frame-aligned.
    pub fn set_samples(&mut self, samples: Vec<f32>) -> Result<()> {
        if samples.len() % self.spec.channel_count() != 0 {
            return Err(CoreError::InvalidArgument(
                "replacement samples are not frame-aligned".into(),
            ));
        }
        self.samples = samples;
        Ok(())
    }

    /// Consume the buffer and hand back the interleaved samples.
    pub fn into_samples(self) -> Vec<f32> {
        self.samples
    }

    /// Number of frames held.
    #[inline]
    pub fn frame_count(&self) -> usize {
        self.samples.len() / self.spec.channel_count()
    }

    /// Whether the buffer holds no frames.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// Playing time in seconds.
    pub fn duration_secs(&self) -> f64 {
        self.frame_count() as f64 / self.spec.sample_rate as f64
    }

    /// One sample, by frame and channel. `None` if either index is out of range.
    #[inline]
    pub fn sample(&self, frame: usize, channel: usize) -> Option<f32> {
        if channel >= self.spec.channel_count() {
            return None;
        }
        self.samples
            .get(frame * self.spec.channel_count() + channel)
            .copied()
    }

    /// Copy out one channel as a contiguous plane.
    pub fn channel(&self, channel: usize) -> Result<Vec<f32>> {
        let channels = self.spec.channel_count();
        if channel >= channels {
            return Err(CoreError::InvalidArgument(format!(
                "channel {channel} out of range for {channels}-channel audio"
            )));
        }
        Ok(self
            .samples
            .iter()
            .skip(channel)
            .step_by(channels)
            .copied()
            .collect())
    }

    /// Copy out every channel as planes.
    pub fn to_planes(&self) -> Vec<Vec<f32>> {
        (0..self.spec.channel_count())
            .map(|c| self.channel(c).expect("channel index is in range"))
            .collect()
    }

    /// Downmix to one channel by averaging. A mono buffer is cloned as-is.
    pub fn to_mono(&self) -> SampleBuffer {
        let channels = self.spec.channel_count();
        if channels == 1 {
            return self.clone();
        }
        let scale = 1.0 / channels as f32;
        let samples = self
            .samples
            .chunks_exact(channels)
            .map(|frame| frame.iter().sum::<f32>() * scale)
            .collect();
        SampleBuffer {
            samples,
            spec: AudioSpec {
                sample_rate: self.spec.sample_rate,
                channels: 1,
            },
        }
    }

    /// Append another buffer. Both must share a spec.
    pub fn append(&mut self, other: &SampleBuffer) -> Result<()> {
        if other.spec != self.spec {
            return Err(CoreError::SpecMismatch {
                expected: self.spec,
                found: other.spec,
            });
        }
        self.samples.extend_from_slice(&other.samples);
        Ok(())
    }

    /// A copy of the frames in `range`, clamped to what the buffer holds.
    pub fn slice_frames(&self, start: usize, end: usize) -> SampleBuffer {
        let channels = self.spec.channel_count();
        let frames = self.frame_count();
        let start = start.min(frames);
        let end = end.clamp(start, frames);
        SampleBuffer {
            samples: self.samples[start * channels..end * channels].to_vec(),
            spec: self.spec,
        }
    }

    /// Keep only the frames in `[start, end)`.
    pub fn retain_frames(&mut self, start: usize, end: usize) {
        let channels = self.spec.channel_count();
        let frames = self.frame_count();
        let start = start.min(frames);
        let end = end.clamp(start, frames);
        self.samples = self.samples[start * channels..end * channels].to_vec();
    }

    /// Multiply every sample by `gain`.
    pub fn apply_gain(&mut self, gain: f32) {
        for s in &mut self.samples {
            *s *= gain;
        }
    }

    /// Largest absolute sample value.
    pub fn peak(&self) -> f32 {
        self.samples.iter().fold(0.0f32, |m, s| m.max(s.abs()))
    }

    /// Largest absolute sample value in dBFS, or `f32::NEG_INFINITY` for silence.
    pub fn peak_dbfs(&self) -> f32 {
        let p = self.peak();
        if p <= 0.0 {
            f32::NEG_INFINITY
        } else {
            20.0 * p.log10()
        }
    }

    /// Root-mean-square of every sample, across all channels.
    pub fn rms(&self) -> f32 {
        if self.samples.is_empty() {
            return 0.0;
        }
        let sum: f64 = self.samples.iter().map(|s| (*s as f64) * (*s as f64)).sum();
        (sum / self.samples.len() as f64).sqrt() as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_signals::{sine, SPEC_MONO_48K};

    #[test]
    fn rejects_ragged_sample_counts() {
        let spec = AudioSpec::new(48_000, 2).unwrap();
        assert!(SampleBuffer::new(vec![0.0; 5], spec).is_err());
        assert!(SampleBuffer::new(vec![0.0; 6], spec).is_ok());
    }

    #[test]
    fn frame_count_and_duration_follow_the_spec() {
        let buf = sine(SPEC_MONO_48K, 1_000.0, 0.5, 1.0);
        assert_eq!(buf.frame_count(), 48_000);
        assert!((buf.duration_secs() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn interleave_round_trips_through_planes() {
        let left = vec![0.1, 0.2, 0.3];
        let right = vec![-0.1, -0.2, -0.3];
        let buf = SampleBuffer::from_planes(&[left.clone(), right.clone()], 48_000).unwrap();
        assert_eq!(buf.samples(), &[0.1, -0.1, 0.2, -0.2, 0.3, -0.3]);
        assert_eq!(buf.channel(0).unwrap(), left);
        assert_eq!(buf.channel(1).unwrap(), right);
        assert_eq!(buf.to_planes(), vec![left, right]);
    }

    #[test]
    fn to_mono_averages_the_channels() {
        let buf = SampleBuffer::from_planes(&[vec![1.0, 0.0], vec![0.0, 1.0]], 48_000).unwrap();
        let mono = buf.to_mono();
        assert_eq!(mono.spec().channels, 1);
        assert_eq!(mono.samples(), &[0.5, 0.5]);
    }

    #[test]
    fn to_mono_on_mono_is_a_clone() {
        let buf = sine(SPEC_MONO_48K, 440.0, 0.25, 0.01);
        assert_eq!(buf.to_mono(), buf);
    }

    #[test]
    fn peak_and_rms_describe_a_sine() {
        let buf = sine(SPEC_MONO_48K, 1_000.0, 0.5, 1.0);
        assert!((buf.peak() - 0.5).abs() < 1e-3);
        // RMS of a sine is amplitude / sqrt(2).
        assert!((buf.rms() - 0.5 / 2.0f32.sqrt()).abs() < 1e-3);
        assert!((buf.peak_dbfs() - (-6.02)).abs() < 0.1);
    }

    #[test]
    fn slicing_and_retaining_agree() {
        let buf = sine(SPEC_MONO_48K, 440.0, 0.3, 0.1);
        let sliced = buf.slice_frames(100, 200);
        let mut retained = buf.clone();
        retained.retain_frames(100, 200);
        assert_eq!(sliced, retained);
        assert_eq!(sliced.frame_count(), 100);
    }
}
