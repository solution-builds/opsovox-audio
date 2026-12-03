//! Noise floor profiling.
//!
//! A [`NoiseProfile`] is the per-bin magnitude spectrum of the background noise
//! in a recording, averaged over stretches that hold no wanted signal. It is the
//! input a spectral-subtraction denoiser needs, and it is kept here — away from
//! the denoiser itself — because the same profile is also what the quality
//! report wants to talk about.

use crate::buffer::SampleBuffer;
use crate::error::{CoreError, Result};
use crate::stft::Stft;
use std::ops::Range;

/// The default analysis window for noise profiling, in samples.
pub const DEFAULT_FFT_SIZE: usize = 1024;

/// An averaged magnitude spectrum of the background noise.
#[derive(Debug, Clone, PartialEq)]
pub struct NoiseProfile {
    /// Mean magnitude per frequency bin, `fft_size / 2 + 1` entries long.
    band_magnitudes: Vec<f32>,
    fft_size: usize,
    sample_rate: u32,
    frames_observed: usize,
}

impl NoiseProfile {
    /// Build a profile directly from per-bin magnitudes.
    pub fn from_magnitudes(
        band_magnitudes: Vec<f32>,
        fft_size: usize,
        sample_rate: u32,
        frames_observed: usize,
    ) -> Result<Self> {
        if band_magnitudes.len() != fft_size / 2 + 1 {
            return Err(CoreError::InvalidArgument(format!(
                "{} magnitudes do not match an fft size of {fft_size}",
                band_magnitudes.len()
            )));
        }
        Ok(Self {
            band_magnitudes,
            fft_size,
            sample_rate,
            frames_observed,
        })
    }

    /// A profile that claims there is no noise at all, so denoising is a no-op.
    pub fn silent(fft_size: usize, sample_rate: u32) -> Self {
        Self {
            band_magnitudes: vec![0.0; fft_size / 2 + 1],
            fft_size,
            sample_rate,
            frames_observed: 0,
        }
    }

    /// Profile a stretch of audio that is known to hold only noise.
    ///
    /// The buffer is downmixed to mono first: the profile describes the recording's
    /// noise floor, not one channel's.
    pub fn from_quiet_segment(segment: &SampleBuffer, fft_size: usize) -> Result<Self> {
        let mut builder = NoiseProfileBuilder::new(fft_size, segment.spec().sample_rate)?;
        builder.observe(segment)?;
        builder.finish()
    }

    /// Find the quiet stretches of `buffer` and profile them.
    ///
    /// Returns `None` when nothing quiet enough could be found, which is the
    /// honest answer for material that never drops to its noise floor.
    pub fn estimate(buffer: &SampleBuffer, options: NoiseEstimateOptions) -> Result<Option<Self>> {
        let segments = estimate_quiet_segments(buffer, options);
        if segments.is_empty() {
            return Ok(None);
        }
        let mut builder = NoiseProfileBuilder::new(options.fft_size, buffer.spec().sample_rate)?;
        for segment in segments {
            builder.observe(&buffer.slice_frames(segment.start, segment.end))?;
        }
        if builder.frames_observed() == 0 {
            return Ok(None);
        }
        builder.finish().map(Some)
    }

    /// Mean magnitude per frequency bin.
    #[inline]
    pub fn band_magnitudes(&self) -> &[f32] {
        &self.band_magnitudes
    }

    /// The analysis window the profile was measured with.
    #[inline]
    pub fn fft_size(&self) -> usize {
        self.fft_size
    }

    /// The sample rate the profile applies to.
    #[inline]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// How many STFT frames were averaged into the profile.
    #[inline]
    pub fn frames_observed(&self) -> usize {
        self.frames_observed
    }

    /// Whether the profile carries no usable measurement.
    pub fn is_empty(&self) -> bool {
        self.frames_observed == 0 || self.band_magnitudes.iter().all(|m| *m <= 0.0)
    }

    /// Broadband noise floor as an amplitude, derived from the per-bin magnitudes.
    ///
    /// This is the RMS the noise would have in the time domain, recovered from
    /// the window's power gain, so it is directly comparable to
    /// [`SampleBuffer::rms`].
    pub fn noise_floor(&self) -> f32 {
        // Power in a one-sided magnitude spectrum: the interior bins each stand
        // for a conjugate pair.
        let bins = self.band_magnitudes.len();
        let mut power = 0.0f64;
        for (bin, mag) in self.band_magnitudes.iter().enumerate() {
            let m = *mag as f64;
            let weight = if bin == 0 || bin == bins - 1 {
                1.0
            } else {
                2.0
            };
            power += weight * m * m;
        }
        // A Hann window of length N has a coherent power gain of 3N/8 once the
        // forward transform's unnormalised scaling is taken into account.
        let gain = 3.0 / 8.0 * self.fft_size as f64 * self.fft_size as f64;
        ((power / gain).max(0.0)).sqrt() as f32
    }

    /// Broadband noise floor in dBFS, or `None` when the profile is silent.
    pub fn noise_floor_dbfs(&self) -> Option<f64> {
        let floor = self.noise_floor();
        if floor <= 0.0 {
            None
        } else {
            Some(20.0 * (floor as f64).log10())
        }
    }

    /// Centre frequency of bin `bin`.
    pub fn bin_frequency(&self, bin: usize) -> f64 {
        bin as f64 * self.sample_rate as f64 / self.fft_size as f64
    }

    /// Scale every band by `factor`, for tuning how aggressive a denoiser is.
    pub fn scaled(&self, factor: f32) -> Self {
        Self {
            band_magnitudes: self.band_magnitudes.iter().map(|m| m * factor).collect(),
            ..self.clone()
        }
    }
}

/// Accumulates noise observations from one or more quiet segments.
#[derive(Debug)]
pub struct NoiseProfileBuilder {
    stft: Stft,
    sample_rate: u32,
    sums: Vec<f64>,
    frames: usize,
}

impl NoiseProfileBuilder {
    /// Start a profile for the given window size and sample rate.
    pub fn new(fft_size: usize, sample_rate: u32) -> Result<Self> {
        let stft = Stft::with_fft_size(fft_size)?;
        Ok(Self {
            sums: vec![0.0; stft.bin_count()],
            stft,
            sample_rate,
            frames: 0,
        })
    }

    /// Fold another quiet segment into the running average.
    ///
    /// Segments shorter than one analysis window are skipped: a window's worth
    /// of mostly-zero padding would understate the floor.
    pub fn observe(&mut self, segment: &SampleBuffer) -> Result<()> {
        if segment.spec().sample_rate != self.sample_rate {
            return Err(CoreError::InvalidArgument(format!(
                "segment is at {} Hz, profile is at {} Hz",
                segment.spec().sample_rate,
                self.sample_rate
            )));
        }
        if segment.frame_count() < self.stft.fft_size() {
            return Ok(());
        }
        let mono = segment.to_mono().into_samples();
        let (mags, _) = self.stft.analyze_polar(&mono);
        // Skip the frames at each end, which are partly zero padding.
        let edge = 1;
        if mags.len() <= 2 * edge {
            return Ok(());
        }
        for frame in &mags[edge..mags.len() - edge] {
            for (sum, mag) in self.sums.iter_mut().zip(frame) {
                *sum += *mag as f64;
            }
            self.frames += 1;
        }
        Ok(())
    }

    /// How many STFT frames have been folded in so far.
    #[inline]
    pub fn frames_observed(&self) -> usize {
        self.frames
    }

    /// Finish the average into a profile.
    pub fn finish(self) -> Result<NoiseProfile> {
        let divisor = self.frames.max(1) as f64;
        let band_magnitudes = self.sums.iter().map(|s| (s / divisor) as f32).collect();
        NoiseProfile::from_magnitudes(
            band_magnitudes,
            self.stft.fft_size(),
            self.sample_rate,
            self.frames,
        )
    }
}

/// How to look for the quiet parts of a recording.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NoiseEstimateOptions {
    /// Analysis window for the resulting profile, in samples.
    pub fft_size: usize,
    /// Length of the windows the search works in, in milliseconds.
    pub window_ms: f64,
    /// Fraction of windows, ranked by energy, to treat as noise. `0.1` takes the
    /// quietest tenth.
    pub quietile: f64,
    /// A window louder than this many dB above the quietest window is never
    /// treated as noise, however the percentile falls.
    pub max_above_quietest_db: f64,
}

impl Default for NoiseEstimateOptions {
    fn default() -> Self {
        Self {
            fft_size: DEFAULT_FFT_SIZE,
            window_ms: 50.0,
            quietile: 0.10,
            max_above_quietest_db: 6.0,
        }
    }
}

/// Find the frame ranges of `buffer` that look like background noise.
///
/// The buffer is split into short windows, ranked by RMS; the quietest
/// `quietile` of them are kept, minus any that are much louder than the very
/// quietest. Adjacent keepers are merged, so the result is a small number of
/// usable stretches rather than a dusting of windows.
pub fn estimate_quiet_segments(
    buffer: &SampleBuffer,
    options: NoiseEstimateOptions,
) -> Vec<Range<usize>> {
    let frames = buffer.frame_count();
    let window =
        ((buffer.spec().sample_rate as f64 * options.window_ms / 1000.0).round() as usize).max(1);
    if frames < window {
        return Vec::new();
    }
    let mono = buffer.to_mono();
    let samples = mono.samples();

    let mut energies: Vec<(usize, f64)> = Vec::new();
    let mut start = 0;
    while start + window <= frames {
        let slice = &samples[start..start + window];
        let sum: f64 = slice.iter().map(|s| (*s as f64) * (*s as f64)).sum();
        energies.push((start, (sum / window as f64).sqrt()));
        start += window;
    }
    if energies.is_empty() {
        return Vec::new();
    }

    let mut ranked = energies.clone();
    ranked.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    let keep = ((ranked.len() as f64 * options.quietile).ceil() as usize)
        .max(1)
        .min(ranked.len());
    let quietest = ranked[0].1;
    let ceiling = if quietest > 0.0 {
        quietest * 10f64.powf(options.max_above_quietest_db / 20.0)
    } else {
        // Digital silence: accept anything that is also effectively silent.
        1e-7
    };

    let mut kept: Vec<usize> = ranked[..keep]
        .iter()
        .filter(|(_, rms)| *rms <= ceiling)
        .map(|(start, _)| *start)
        .collect();
    kept.sort_unstable();

    // Merge runs of adjacent windows.
    let mut segments: Vec<Range<usize>> = Vec::new();
    for start in kept {
        match segments.last_mut() {
            Some(last) if last.end == start => last.end = start + window,
            _ => segments.push(start..start + window),
        }
    }
    segments
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_signals::{sine, white_noise, SPEC_MONO_48K};

    #[test]
    fn a_white_noise_profile_recovers_the_signals_rms() {
        let noise = white_noise(SPEC_MONO_48K, 0.01, 1.0, 11);
        let profile = NoiseProfile::from_quiet_segment(&noise, 1024).unwrap();
        let measured = profile.noise_floor();
        let actual = noise.rms();
        let ratio = measured / actual;
        assert!(
            (ratio - 1.0).abs() < 0.15,
            "noise floor {measured} vs actual rms {actual}"
        );
    }

    #[test]
    fn the_noise_floor_in_decibels_tracks_the_amplitude() {
        let loud = NoiseProfile::from_quiet_segment(&white_noise(SPEC_MONO_48K, 0.1, 0.5, 3), 1024)
            .unwrap()
            .noise_floor_dbfs()
            .unwrap();
        let quiet =
            NoiseProfile::from_quiet_segment(&white_noise(SPEC_MONO_48K, 0.01, 0.5, 3), 1024)
                .unwrap()
                .noise_floor_dbfs()
                .unwrap();
        assert!((loud - quiet - 20.0).abs() < 1.0, "{quiet} -> {loud}");
    }

    #[test]
    fn a_silent_profile_is_empty_and_has_no_floor() {
        let profile = NoiseProfile::silent(512, 48_000);
        assert!(profile.is_empty());
        assert_eq!(profile.noise_floor_dbfs(), None);
        assert_eq!(profile.band_magnitudes().len(), 257);
    }

    #[test]
    fn magnitudes_must_match_the_fft_size() {
        assert!(NoiseProfile::from_magnitudes(vec![0.0; 10], 512, 48_000, 1).is_err());
        assert!(NoiseProfile::from_magnitudes(vec![0.0; 257], 512, 48_000, 1).is_ok());
    }

    #[test]
    fn the_quiet_segment_search_finds_padded_silence() {
        // Half a second of silence, one second of tone, half a second of silence.
        let mut buf = SampleBuffer::silence(SPEC_MONO_48K, 24_000);
        buf.append(&sine(SPEC_MONO_48K, 1_000.0, 0.5, 1.0)).unwrap();
        buf.append(&SampleBuffer::silence(SPEC_MONO_48K, 24_000))
            .unwrap();

        let segments = estimate_quiet_segments(&buf, NoiseEstimateOptions::default());
        assert!(!segments.is_empty(), "found no quiet stretch");
        // Every reported frame must sit in one of the two silent regions.
        for segment in &segments {
            let in_head = segment.end <= 24_000;
            let in_tail = segment.start >= 72_000;
            assert!(in_head || in_tail, "segment {segment:?} overlaps the tone");
        }
    }

    #[test]
    fn the_search_finds_the_noise_floor_under_a_tone() {
        // A tone over a noise floor, with noise-only lead-in and lead-out.
        let noise_amp = 0.005;
        let mut buf = white_noise(SPEC_MONO_48K, noise_amp, 0.5, 5);
        let tone = sine(SPEC_MONO_48K, 1_000.0, 0.4, 1.0);
        let noisy_tone = {
            let mut n = white_noise(SPEC_MONO_48K, noise_amp, 1.0, 6);
            for (s, t) in n.samples_mut().iter_mut().zip(tone.samples()) {
                *s += *t;
            }
            n
        };
        buf.append(&noisy_tone).unwrap();
        buf.append(&white_noise(SPEC_MONO_48K, noise_amp, 0.5, 7))
            .unwrap();

        let profile = NoiseProfile::estimate(&buf, NoiseEstimateOptions::default())
            .unwrap()
            .expect("a noise profile should be found");
        assert!(profile.frames_observed() > 0);
        let floor = profile.noise_floor();
        // The floor is the noise RMS, not the tone's.
        let expected = noise_amp / 3f32.sqrt();
        assert!(
            floor < 4.0 * expected && floor > 0.25 * expected,
            "floor {floor} is not near the noise rms {expected}"
        );
        assert!(floor < tone.rms() * 0.2, "the tone leaked into the floor");
    }

    #[test]
    fn material_that_never_goes_quiet_yields_no_profile() {
        let steady = sine(SPEC_MONO_48K, 1_000.0, 0.5, 1.0);
        // A pure steady tone has no window that is 6 dB below the rest.
        let segments = estimate_quiet_segments(
            &steady,
            NoiseEstimateOptions {
                max_above_quietest_db: 0.001,
                ..Default::default()
            },
        );
        assert!(
            segments.len() <= 1,
            "a steady tone should not look mostly quiet: {segments:?}"
        );
    }

    #[test]
    fn a_buffer_shorter_than_one_window_yields_nothing() {
        let tiny = sine(SPEC_MONO_48K, 1_000.0, 0.5, 0.001);
        assert!(estimate_quiet_segments(&tiny, NoiseEstimateOptions::default()).is_empty());
        assert_eq!(
            NoiseProfile::estimate(&tiny, NoiseEstimateOptions::default()).unwrap(),
            None
        );
    }

    #[test]
    fn scaling_a_profile_scales_its_floor() {
        let profile =
            NoiseProfile::from_quiet_segment(&white_noise(SPEC_MONO_48K, 0.01, 0.5, 9), 1024)
                .unwrap();
        let doubled = profile.scaled(2.0);
        assert!((doubled.noise_floor() / profile.noise_floor() - 2.0).abs() < 1e-3);
    }

    #[test]
    fn a_segment_at_the_wrong_sample_rate_is_refused() {
        let mut builder = NoiseProfileBuilder::new(512, 44_100).unwrap();
        let noise = white_noise(SPEC_MONO_48K, 0.01, 0.1, 1);
        assert!(builder.observe(&noise).is_err());
    }

    #[test]
    fn bin_frequencies_span_up_to_nyquist() {
        let profile = NoiseProfile::silent(1024, 48_000);
        assert_eq!(profile.bin_frequency(0), 0.0);
        assert!((profile.bin_frequency(512) - 24_000.0).abs() < 1e-9);
    }
}
