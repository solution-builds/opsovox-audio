//! The loudness normalisation stage: move the material to a loudness target.

use crate::error::{EngineError, Result};
use crate::report::StageOutcome;
use opsovox_core::buffer::SampleBuffer;
use opsovox_core::loudness::LoudnessMeter;

/// This stage's name, as it appears in the report.
pub const STAGE_NAME: &str = "normalize_loudness";

/// How to normalise.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NormalizeOptions {
    /// Where the integrated loudness should end up, in LUFS.
    pub target_lufs: f64,
    /// Never apply more than this much gain, in dB, so a very quiet recording
    /// does not have its noise floor lifted into the open.
    pub max_gain_db: f64,
    /// Never apply more attenuation than this, in dB.
    pub max_attenuation_db: f64,
    /// Skip the stage when the material is already within this many LU of the
    /// target: a fraction of a decibel is not worth touching the audio for.
    pub tolerance_lu: f64,
}

impl Default for NormalizeOptions {
    fn default() -> Self {
        Self {
            target_lufs: -16.0,
            max_gain_db: 30.0,
            max_attenuation_db: 30.0,
            tolerance_lu: 0.1,
        }
    }
}

impl NormalizeOptions {
    /// Options for a given target, leaving the guard rails at their defaults.
    pub fn targeting(target_lufs: f64) -> Self {
        Self {
            target_lufs,
            ..Default::default()
        }
    }

    fn validate(&self) -> Result<()> {
        if !self.target_lufs.is_finite() || self.target_lufs > 0.0 {
            return Err(EngineError::invalid(
                STAGE_NAME,
                "the loudness target must be finite and at or below 0 LUFS",
            ));
        }
        if self.max_gain_db < 0.0 || self.max_attenuation_db < 0.0 {
            return Err(EngineError::invalid(
                STAGE_NAME,
                "the gain limits must be non-negative magnitudes",
            ));
        }
        if self.tolerance_lu < 0.0 {
            return Err(EngineError::invalid(
                STAGE_NAME,
                "the tolerance must be >= 0",
            ));
        }
        Ok(())
    }
}

/// What normalisation did, beyond what the report records.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NormalizeResult {
    /// Loudness before, in LUFS.
    pub before_lufs: Option<f64>,
    /// The gain applied, in dB.
    pub gain_db: f64,
    /// Whether a guard rail stopped the stage from reaching the target.
    pub clamped: bool,
}

/// Move `buffer` to `options.target_lufs`, in place.
pub fn normalize_loudness(
    buffer: &mut SampleBuffer,
    options: NormalizeOptions,
) -> Result<(StageOutcome, NormalizeResult)> {
    options.validate()?;

    let summary = LoudnessMeter::measure(buffer)?;
    let Some(current) = summary.integrated_lufs else {
        return Ok((
            StageOutcome::skipped(STAGE_NAME, "there is no measurable loudness to normalise"),
            NormalizeResult {
                before_lufs: None,
                gain_db: 0.0,
                clamped: false,
            },
        ));
    };

    let wanted = options.target_lufs - current;
    if wanted.abs() <= options.tolerance_lu {
        return Ok((
            StageOutcome::skipped(
                STAGE_NAME,
                format!(
                    "already at {current:.1} LUFS, within {:.1} LU of the {:.1} LUFS target",
                    options.tolerance_lu, options.target_lufs
                ),
            ),
            NormalizeResult {
                before_lufs: Some(current),
                gain_db: 0.0,
                clamped: false,
            },
        ));
    }

    let gain_db = wanted.clamp(-options.max_attenuation_db, options.max_gain_db);
    let clamped = (gain_db - wanted).abs() > 1e-9;
    buffer.apply_gain(10f32.powf((gain_db / 20.0) as f32));

    let detail = if clamped {
        format!(
            "applied {gain_db:+.1} dB, short of the {wanted:+.1} dB the {:.1} LUFS target wanted",
            options.target_lufs
        )
    } else {
        format!(
            "applied {gain_db:+.1} dB to move {current:.1} LUFS to the {:.1} LUFS target",
            options.target_lufs
        )
    };

    Ok((
        StageOutcome::applied(STAGE_NAME, detail).with_gain_db(gain_db),
        NormalizeResult {
            before_lufs: Some(current),
            gain_db,
            clamped,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use opsovox_core::test_signals::{sine, SPEC_MONO_48K, SPEC_STEREO_48K};

    fn measured(buffer: &SampleBuffer) -> f64 {
        LoudnessMeter::measure_integrated(buffer)
            .unwrap()
            .expect("measurable")
    }

    #[test]
    fn normalising_lands_within_half_a_loudness_unit_of_the_target() {
        for target in [-23.0, -16.0, -14.0] {
            // 0.3 amplitude sits near -13.5 LUFS, clear of every target here,
            // so the stage always has work to do.
            let mut buf = sine(SPEC_MONO_48K, 1_000.0, 0.3, 3.0);
            let (outcome, result) =
                normalize_loudness(&mut buf, NormalizeOptions::targeting(target)).unwrap();
            assert!(outcome.applied, "{}", outcome.detail);
            assert!(!result.clamped);
            let after = measured(&buf);
            assert!(
                (after - target).abs() < 0.5,
                "target {target}, landed at {after}"
            );
        }
    }

    #[test]
    fn a_too_loud_recording_is_pulled_down() {
        let mut buf = sine(SPEC_MONO_48K, 1_000.0, 0.9, 3.0);
        let before = measured(&buf);
        let (outcome, result) =
            normalize_loudness(&mut buf, NormalizeOptions::targeting(-23.0)).unwrap();
        assert!(outcome.applied);
        assert!(result.gain_db < 0.0, "gain was {}", result.gain_db);
        assert!(measured(&buf) < before);
    }

    #[test]
    fn material_already_on_target_is_left_untouched() {
        let mut buf = sine(SPEC_MONO_48K, 1_000.0, 0.1, 3.0);
        normalize_loudness(&mut buf, NormalizeOptions::targeting(-16.0)).unwrap();
        let on_target = buf.clone();
        let (outcome, result) =
            normalize_loudness(&mut buf, NormalizeOptions::targeting(-16.0)).unwrap();
        assert!(!outcome.applied, "{}", outcome.detail);
        assert_eq!(result.gain_db, 0.0);
        assert_eq!(buf, on_target);
    }

    #[test]
    fn the_gain_limit_stops_a_very_quiet_recording_from_being_hauled_up() {
        let mut buf = sine(SPEC_MONO_48K, 1_000.0, 0.0005, 3.0);
        let options = NormalizeOptions {
            target_lufs: -16.0,
            max_gain_db: 6.0,
            ..Default::default()
        };
        let (outcome, result) = normalize_loudness(&mut buf, options).unwrap();
        assert!(outcome.applied);
        assert!(result.clamped);
        assert!((result.gain_db - 6.0).abs() < 1e-9);
        assert!(outcome.detail.contains("short of"));
    }

    #[test]
    fn the_attenuation_limit_is_respected_too() {
        let mut buf = sine(SPEC_MONO_48K, 1_000.0, 0.95, 3.0);
        let options = NormalizeOptions {
            target_lufs: -40.0,
            max_attenuation_db: 3.0,
            ..Default::default()
        };
        let (_, result) = normalize_loudness(&mut buf, options).unwrap();
        assert!(result.clamped);
        assert!((result.gain_db + 3.0).abs() < 1e-9);
    }

    #[test]
    fn silence_cannot_be_normalised_and_says_so() {
        let mut buf = SampleBuffer::silence(SPEC_MONO_48K, 48_000 * 2);
        let (outcome, result) = normalize_loudness(&mut buf, NormalizeOptions::default()).unwrap();
        assert!(!outcome.applied);
        assert_eq!(result.before_lufs, None);
        assert!(buf.samples().iter().all(|s| *s == 0.0));
    }

    #[test]
    fn stereo_is_normalised_as_a_programme_not_per_channel() {
        let mut buf = sine(SPEC_STEREO_48K, 1_000.0, 0.1, 3.0);
        normalize_loudness(&mut buf, NormalizeOptions::targeting(-16.0)).unwrap();
        let after = measured(&buf);
        assert!((after - (-16.0)).abs() < 0.5, "landed at {after}");
        // Both channels moved by the same amount, so they stay identical.
        assert_eq!(buf.channel(0).unwrap(), buf.channel(1).unwrap());
    }

    #[test]
    fn nonsensical_options_are_refused() {
        let mut buf = sine(SPEC_MONO_48K, 1_000.0, 0.1, 1.0);
        for bad in [
            NormalizeOptions {
                target_lufs: 6.0,
                ..Default::default()
            },
            NormalizeOptions {
                max_gain_db: -1.0,
                ..Default::default()
            },
            NormalizeOptions {
                tolerance_lu: -1.0,
                ..Default::default()
            },
        ] {
            assert!(
                normalize_loudness(&mut buf, bad).is_err(),
                "{bad:?} was accepted"
            );
        }
    }
}
