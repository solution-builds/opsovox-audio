//! The limiting stage: hold the peaks under a ceiling without audible pumping.
//!
//! A look-ahead peak limiter. The gain needed to keep each sample under the
//! ceiling is computed, smoothed with a fast attack and a slow release, and the
//! signal is delayed by the look-ahead window so the gain is already down by the
//! time a transient arrives.

use crate::error::{EngineError, Result};
use crate::report::StageOutcome;
use opsovox_core::buffer::SampleBuffer;

/// This stage's name, as it appears in the report.
pub const STAGE_NAME: &str = "limit";

/// How to limit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LimitOptions {
    /// The highest peak the output may reach, in dBFS.
    pub ceiling_dbfs: f64,
    /// How far ahead the limiter looks, in milliseconds.
    pub lookahead_ms: f64,
    /// Release time, in milliseconds: how slowly the gain comes back.
    pub release_ms: f64,
}

impl Default for LimitOptions {
    fn default() -> Self {
        Self {
            ceiling_dbfs: -1.0,
            lookahead_ms: 5.0,
            release_ms: 50.0,
        }
    }
}

impl LimitOptions {
    /// Options for a given ceiling, leaving the timing at its defaults.
    pub fn at_ceiling(ceiling_dbfs: f64) -> Self {
        Self {
            ceiling_dbfs,
            ..Default::default()
        }
    }

    fn validate(&self) -> Result<()> {
        if !self.ceiling_dbfs.is_finite() || self.ceiling_dbfs > 0.0 {
            return Err(EngineError::invalid(
                STAGE_NAME,
                "the ceiling must be finite and at or below 0 dBFS",
            ));
        }
        if !self.lookahead_ms.is_finite() || self.lookahead_ms <= 0.0 {
            return Err(EngineError::invalid(
                STAGE_NAME,
                "look-ahead must be > 0 ms",
            ));
        }
        if !self.release_ms.is_finite() || self.release_ms <= 0.0 {
            return Err(EngineError::invalid(STAGE_NAME, "release must be > 0 ms"));
        }
        Ok(())
    }
}

/// Hold `buffer`'s peaks under the ceiling, in place.
///
/// The limiter is linked across channels: one gain envelope is applied to every
/// channel, so the stereo image does not shift when one side is louder.
pub fn limit(buffer: &mut SampleBuffer, options: LimitOptions) -> Result<StageOutcome> {
    options.validate()?;

    let ceiling = 10f32.powf((options.ceiling_dbfs / 20.0) as f32);
    let peak_before = buffer.peak();
    if peak_before <= ceiling {
        return Ok(StageOutcome::skipped(
            STAGE_NAME,
            format!(
                "the peak is already {:.2} dBFS, under the {:.2} dBFS ceiling",
                buffer.peak_dbfs(),
                options.ceiling_dbfs
            ),
        ));
    }

    let channels = buffer.spec().channel_count();
    let frames = buffer.frame_count();
    let rate = buffer.spec().sample_rate as f64;
    let lookahead = ((rate * options.lookahead_ms / 1000.0).round() as usize).max(1);
    let release_coeff = (-1.0 / (rate * options.release_ms / 1000.0)).exp() as f32;

    // The frame-wise peak across channels, which is what drives the gain.
    let frame_peaks: Vec<f32> = buffer
        .samples()
        .chunks_exact(channels)
        .map(|frame| frame.iter().fold(0.0f32, |m, s| m.max(s.abs())))
        .collect();

    // The gain each frame needs on its own.
    let target_gain: Vec<f32> = frame_peaks
        .iter()
        .map(|p| if *p > ceiling { ceiling / *p } else { 1.0 })
        .collect();

    // Look-ahead: a frame's gain must already be low enough for everything
    // inside the window ahead of it. A running minimum over the window.
    let mut required = vec![1.0f32; frames];
    for (frame, slot) in required.iter_mut().enumerate() {
        let end = (frame + lookahead).min(frames);
        *slot = target_gain[frame..end]
            .iter()
            .copied()
            .fold(1.0f32, f32::min);
    }

    // Smooth: instant attack, exponential release.
    let mut envelope = Vec::with_capacity(frames);
    let mut current = 1.0f32;
    for want in required {
        current = if want < current {
            want
        } else {
            want + (current - want) * release_coeff
        };
        envelope.push(current);
    }

    let mut max_reduction_db = 0.0f64;
    let samples = buffer.samples_mut();
    for (frame, gain) in envelope.iter().enumerate() {
        if *gain < 1.0 {
            let reduction = -20.0 * (*gain as f64).log10();
            max_reduction_db = max_reduction_db.max(reduction);
        }
        for channel in 0..channels {
            samples[frame * channels + channel] *= *gain;
        }
    }

    // The smoothed envelope can leave a sample a hair over the ceiling; a final
    // hard clamp guarantees the promise the ceiling makes.
    for sample in buffer.samples_mut() {
        *sample = sample.clamp(-ceiling, ceiling);
    }

    Ok(StageOutcome::applied(
        STAGE_NAME,
        format!(
            "held peaks from {:.2} dBFS to {:.2} dBFS, up to {max_reduction_db:.1} dB of gain reduction",
            20.0 * (peak_before as f64).log10(),
            options.ceiling_dbfs
        ),
    )
    .with_gain_db(-max_reduction_db))
}

#[cfg(test)]
mod tests {
    use super::*;
    use opsovox_core::loudness::LoudnessMeter;
    use opsovox_core::test_signals::{sine, SPEC_MONO_48K, SPEC_STEREO_48K};

    #[test]
    fn peaks_end_up_under_the_ceiling() {
        for ceiling in [-0.1, -1.0, -3.0] {
            let mut buf = sine(SPEC_MONO_48K, 1_000.0, 0.99, 1.0);
            let outcome = limit(&mut buf, LimitOptions::at_ceiling(ceiling)).unwrap();
            assert!(outcome.applied, "{}", outcome.detail);
            let limit_linear = 10f32.powf((ceiling / 20.0) as f32);
            assert!(
                buf.peak() <= limit_linear + 1e-6,
                "ceiling {ceiling}: peak {} > {limit_linear}",
                buf.peak()
            );
        }
    }

    #[test]
    fn audio_already_under_the_ceiling_is_untouched() {
        let mut buf = sine(SPEC_MONO_48K, 1_000.0, 0.3, 0.5);
        let original = buf.clone();
        let outcome = limit(&mut buf, LimitOptions::at_ceiling(-1.0)).unwrap();
        assert!(!outcome.applied);
        assert!(outcome.detail.contains("already"));
        assert_eq!(buf, original);
    }

    #[test]
    fn a_lone_transient_is_caught_without_flattening_the_rest() {
        let mut buf = sine(SPEC_MONO_48K, 1_000.0, 0.4, 1.0);
        // A single loud spike in the middle.
        for i in 24_000..24_010 {
            buf.samples_mut()[i] = 2.0;
        }
        let quiet_before = buf.slice_frames(0, 10_000).rms();
        limit(&mut buf, LimitOptions::at_ceiling(-1.0)).unwrap();
        let ceiling = 10f32.powf(-1.0 / 20.0);
        assert!(buf.peak() <= ceiling + 1e-6);
        // The first 0.2 s is far outside the look-ahead window, so it keeps its level.
        let quiet_after = buf.slice_frames(0, 10_000).rms();
        assert!(
            (quiet_after / quiet_before - 1.0).abs() < 0.05,
            "the quiet part was pulled down: {quiet_before} -> {quiet_after}"
        );
    }

    #[test]
    fn the_gain_comes_down_before_the_transient_arrives() {
        let mut buf = sine(SPEC_MONO_48K, 1_000.0, 0.4, 1.0);
        for i in 24_000..24_010 {
            buf.samples_mut()[i] = 2.0;
        }
        let before = buf.clone();
        limit(
            &mut buf,
            LimitOptions {
                ceiling_dbfs: -1.0,
                lookahead_ms: 5.0,
                release_ms: 50.0,
            },
        )
        .unwrap();
        // 2 ms ahead of the spike the signal must already be attenuated: that is
        // what look-ahead buys over a plain clipper.
        let idx = 24_000 - 96;
        let ratio = (buf.samples()[idx] / before.samples()[idx]).abs();
        assert!(ratio < 0.95, "no look-ahead attenuation: ratio {ratio}");
    }

    #[test]
    fn limiting_keeps_the_stereo_image() {
        // One channel twice as loud as the other: the ratio must survive.
        let loud = sine(SPEC_MONO_48K, 1_000.0, 0.99, 0.5).into_samples();
        let quiet: Vec<f32> = loud.iter().map(|s| s * 0.5).collect();
        let mut buf = SampleBuffer::from_planes(&[loud, quiet], 48_000).unwrap();
        limit(&mut buf, LimitOptions::at_ceiling(-3.0)).unwrap();
        let left = buf.channel(0).unwrap();
        let right = buf.channel(1).unwrap();
        let worst = left
            .iter()
            .zip(&right)
            .skip(1_000)
            .take(10_000)
            .map(|(l, r)| (l * 0.5 - r).abs())
            .fold(0.0f32, f32::max);
        assert!(worst < 1e-5, "the channels drifted apart by {worst}");
    }

    #[test]
    fn frame_count_and_spec_survive() {
        let mut buf = sine(SPEC_STEREO_48K, 1_000.0, 0.99, 0.5);
        let frames = buf.frame_count();
        limit(&mut buf, LimitOptions::default()).unwrap();
        assert_eq!(buf.frame_count(), frames);
        assert_eq!(buf.spec(), SPEC_STEREO_48K);
    }

    #[test]
    fn limiting_costs_little_loudness_on_a_steady_tone() {
        let mut buf = sine(SPEC_MONO_48K, 1_000.0, 0.99, 2.0);
        let before = LoudnessMeter::measure_integrated(&buf).unwrap().unwrap();
        limit(&mut buf, LimitOptions::at_ceiling(-1.0)).unwrap();
        let after = LoudnessMeter::measure_integrated(&buf).unwrap().unwrap();
        // The tone is uniformly over the ceiling, so it is scaled by about 1 dB.
        assert!(
            (before - after - 0.92).abs() < 0.3,
            "loudness fell by {} dB",
            before - after
        );
    }

    #[test]
    fn nonsensical_options_are_refused() {
        let mut buf = sine(SPEC_MONO_48K, 1_000.0, 0.99, 0.2);
        for bad in [
            LimitOptions {
                ceiling_dbfs: 1.0,
                ..Default::default()
            },
            LimitOptions {
                lookahead_ms: 0.0,
                ..Default::default()
            },
            LimitOptions {
                release_ms: 0.0,
                ..Default::default()
            },
        ] {
            assert!(limit(&mut buf, bad).is_err(), "{bad:?} was accepted");
        }
    }
}
