//! The analysis stage: what is wrong with this recording?
//!
//! Analysis is read-only and independently callable. The pipeline runs it once
//! before processing and once after, and the quality report shows both.

use crate::error::Result;
use opsovox_core::buffer::{AudioSpec, SampleBuffer};
use opsovox_core::loudness::{LoudnessMeter, BLOCK_SECS};
use opsovox_core::noise::{NoiseEstimateOptions, NoiseProfile};

/// A sample at or beyond this magnitude counts as clipped.
pub const CLIP_THRESHOLD: f32 = 0.999;
/// How many consecutive clipped samples make a run worth reporting.
pub const MIN_CLIP_RUN: usize = 2;
/// Below this amplitude a frame counts as silence for the head/tail scan.
pub const SILENCE_THRESHOLD: f32 = 0.0015;

/// Everything measured about one buffer.
#[derive(Debug, Clone, PartialEq)]
pub struct Analysis {
    /// The buffer's shape.
    pub spec: AudioSpec,
    /// Playing time, in seconds.
    pub duration_secs: f64,
    /// Gated integrated loudness, in LUFS. `None` if there was nothing to measure.
    pub integrated_lufs: Option<f64>,
    /// The loudest 400 ms block, in LUFS.
    pub momentary_peak_lufs: Option<f64>,
    /// Largest absolute sample, in dBFS.
    pub sample_peak_dbfs: Option<f64>,
    /// Broadband noise floor, in dBFS, when a quiet stretch could be found.
    pub noise_floor_dbfs: Option<f64>,
    /// Samples at or beyond [`CLIP_THRESHOLD`].
    pub clipped_samples: usize,
    /// Runs of at least [`MIN_CLIP_RUN`] consecutive clipped samples.
    pub clip_runs: usize,
    /// Leading silence, in seconds.
    pub leading_silence_secs: f64,
    /// Trailing silence, in seconds.
    pub trailing_silence_secs: f64,
    /// Whether the material is long enough for a gated loudness measurement.
    pub measurable: bool,
}

impl Analysis {
    /// Signal-to-noise ratio implied by the loudness and the noise floor, in dB.
    ///
    /// A rough figure, since the two are measured on different scales; it is
    /// useful for deciding whether denoising is worth doing.
    pub fn noise_margin_db(&self) -> Option<f64> {
        match (self.integrated_lufs, self.noise_floor_dbfs) {
            (Some(loudness), Some(floor)) => Some(loudness - floor),
            _ => None,
        }
    }

    /// Whether clipping is bad enough to be worth repairing.
    pub fn is_clipped(&self) -> bool {
        self.clip_runs > 0
    }
}

/// Count clipped samples, and the runs they form within each channel.
///
/// Runs are counted per channel: consecutive samples of the interleaved stream
/// belong to different channels, so a run has to be looked for along one
/// channel's own samples.
pub fn count_clipping(buffer: &SampleBuffer, threshold: f32) -> (usize, usize) {
    let channels = buffer.spec().channel_count();
    let samples = buffer.samples();
    let mut clipped = 0usize;
    let mut runs = 0usize;
    for channel in 0..channels {
        let mut run_len = 0usize;
        for sample in samples.iter().skip(channel).step_by(channels) {
            if sample.abs() >= threshold {
                clipped += 1;
                run_len += 1;
                if run_len == MIN_CLIP_RUN {
                    runs += 1;
                }
            } else {
                run_len = 0;
            }
        }
    }
    (clipped, runs)
}

/// Frames of silence at the start and the end of `buffer`.
pub fn silence_bounds(buffer: &SampleBuffer, threshold: f32) -> (usize, usize) {
    let channels = buffer.spec().channel_count();
    let frames = buffer.frame_count();
    let samples = buffer.samples();
    let frame_is_silent = |frame: usize| {
        samples[frame * channels..(frame + 1) * channels]
            .iter()
            .all(|s| s.abs() < threshold)
    };

    let mut leading = 0usize;
    while leading < frames && frame_is_silent(leading) {
        leading += 1;
    }
    if leading == frames {
        // Entirely silent: call it all leading silence and no trailing.
        return (frames, 0);
    }
    let mut trailing = 0usize;
    while trailing < frames - leading && frame_is_silent(frames - 1 - trailing) {
        trailing += 1;
    }
    (leading, trailing)
}

/// Measure a buffer, with the default noise search.
pub fn analyze(buffer: &SampleBuffer) -> Result<Analysis> {
    analyze_with(buffer, NoiseEstimateOptions::default())
}

/// Measure a buffer, choosing how the noise floor is searched for.
pub fn analyze_with(buffer: &SampleBuffer, noise: NoiseEstimateOptions) -> Result<Analysis> {
    let loudness = LoudnessMeter::measure(buffer)?;
    let (clipped_samples, clip_runs) = count_clipping(buffer, CLIP_THRESHOLD);
    let (leading, trailing) = silence_bounds(buffer, SILENCE_THRESHOLD);
    let noise_floor_dbfs = NoiseProfile::estimate(buffer, noise)?
        .as_ref()
        .and_then(NoiseProfile::noise_floor_dbfs);
    let rate = buffer.spec().sample_rate as f64;

    Ok(Analysis {
        spec: buffer.spec(),
        duration_secs: buffer.duration_secs(),
        integrated_lufs: loudness.integrated_lufs,
        momentary_peak_lufs: loudness.momentary_peak_lufs,
        sample_peak_dbfs: loudness.sample_peak_dbfs,
        noise_floor_dbfs,
        clipped_samples,
        clip_runs,
        leading_silence_secs: leading as f64 / rate,
        trailing_silence_secs: trailing as f64 / rate,
        measurable: buffer.duration_secs() >= BLOCK_SECS,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use opsovox_core::test_signals::{
        clipped_sine, mix, sine, white_noise, with_leading_silence, SPEC_MONO_48K, SPEC_STEREO_48K,
    };

    #[test]
    fn a_clean_tone_reports_no_clipping_and_no_silence() {
        let a = analyze(&sine(SPEC_MONO_48K, 1_000.0, 0.5, 1.0)).unwrap();
        assert_eq!(a.clipped_samples, 0);
        assert_eq!(a.clip_runs, 0);
        assert!(!a.is_clipped());
        assert!(a.leading_silence_secs < 0.01);
        assert!(a.trailing_silence_secs < 0.01);
        assert!(a.measurable);
        assert!(a.integrated_lufs.is_some());
    }

    #[test]
    fn clipping_is_counted_in_samples_and_in_runs() {
        let a = analyze(&clipped_sine(SPEC_MONO_48K, 100.0, 2.0, 0.5, 1.0)).unwrap();
        assert!(
            a.clipped_samples > 1_000,
            "only {} clipped",
            a.clipped_samples
        );
        // A 100 Hz tone over half a second has a hundred half-cycles, positive
        // and negative, and each one is flattened.
        assert!(
            (95..=105).contains(&a.clip_runs),
            "expected about 100 runs, got {}",
            a.clip_runs
        );
        assert!(a.is_clipped());
    }

    #[test]
    fn a_single_stray_peak_is_not_called_a_clipping_run() {
        let mut buf = sine(SPEC_MONO_48K, 1_000.0, 0.5, 0.5);
        buf.samples_mut()[1_000] = 1.0;
        let a = analyze(&buf).unwrap();
        assert_eq!(a.clipped_samples, 1);
        assert_eq!(a.clip_runs, 0);
    }

    #[test]
    fn leading_and_trailing_silence_are_measured() {
        let tone = sine(SPEC_MONO_48K, 1_000.0, 0.5, 1.0);
        let mut buf = with_leading_silence(&tone, 0.5);
        buf.append(&SampleBuffer::silence(SPEC_MONO_48K, 12_000))
            .unwrap();
        let a = analyze(&buf).unwrap();
        assert!(
            (a.leading_silence_secs - 0.5).abs() < 0.01,
            "{}",
            a.leading_silence_secs
        );
        assert!(
            (a.trailing_silence_secs - 0.25).abs() < 0.01,
            "{}",
            a.trailing_silence_secs
        );
    }

    #[test]
    fn an_entirely_silent_buffer_is_all_leading_silence() {
        let buf = SampleBuffer::silence(SPEC_MONO_48K, 48_000);
        let a = analyze(&buf).unwrap();
        assert!((a.leading_silence_secs - 1.0).abs() < 1e-9);
        assert_eq!(a.trailing_silence_secs, 0.0);
        assert_eq!(a.integrated_lufs, None);
        assert_eq!(a.sample_peak_dbfs, None);
    }

    #[test]
    fn the_noise_floor_is_found_under_a_tone() {
        let noise_amp = 0.004;
        let clean = sine(SPEC_MONO_48K, 1_000.0, 0.4, 1.0);
        let mut buf = white_noise(SPEC_MONO_48K, noise_amp, 0.5, 21);
        buf.append(&mix(
            &clean,
            &white_noise(SPEC_MONO_48K, noise_amp, 1.0, 22),
        ))
        .unwrap();
        buf.append(&white_noise(SPEC_MONO_48K, noise_amp, 0.5, 23))
            .unwrap();

        let a = analyze(&buf).unwrap();
        let floor = a.noise_floor_dbfs.expect("a floor should be found");
        let expected = 20.0 * ((noise_amp / 3f32.sqrt()) as f64).log10();
        assert!(
            (floor - expected).abs() < 8.0,
            "floor {floor} dBFS, expected near {expected} dBFS"
        );
        assert!(a.noise_margin_db().unwrap() > 10.0);
    }

    #[test]
    fn short_material_is_marked_unmeasurable() {
        let a = analyze(&sine(SPEC_MONO_48K, 1_000.0, 0.5, 0.1)).unwrap();
        assert!(!a.measurable);
        assert_eq!(a.integrated_lufs, None, "no gating block completed");
        assert!(a.sample_peak_dbfs.is_some(), "peak is still measurable");
    }

    #[test]
    fn analysis_works_on_stereo() {
        let a = analyze(&sine(SPEC_STEREO_48K, 1_000.0, 0.5, 1.0)).unwrap();
        assert_eq!(a.spec.channels, 2);
        assert!(a.integrated_lufs.is_some());
    }

    #[test]
    fn silence_bounds_treat_a_quiet_frame_as_silent_only_in_every_channel() {
        // One channel stays at zero while the other carries signal: not silence.
        let buf = SampleBuffer::from_planes(&[vec![0.0; 100], vec![0.5; 100]], 48_000).unwrap();
        let (leading, trailing) = silence_bounds(&buf, SILENCE_THRESHOLD);
        assert_eq!((leading, trailing), (0, 0));
    }
}
