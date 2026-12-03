//! The declip stage: repair samples that were recorded past full scale.
//!
//! Clipping cannot be undone, only guessed at. Each flat-topped run is replaced
//! by a cubic Hermite interpolation through the samples on either side, which
//! restores a plausible peak, and the whole buffer is then attenuated so the
//! reconstructed peaks fit back inside full scale.

use crate::analyze::{count_clipping, CLIP_THRESHOLD, MIN_CLIP_RUN};
use crate::error::{EngineError, Result};
use crate::report::StageOutcome;
use opsovox_core::buffer::SampleBuffer;

/// This stage's name, as it appears in the report.
pub const STAGE_NAME: &str = "declip";

/// How to repair clipping.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeclipOptions {
    /// A sample at or beyond this magnitude is treated as clipped.
    pub threshold: f32,
    /// Runs longer than this many samples are left alone: past a few
    /// milliseconds the material is saturated rather than clipped, and guessing
    /// does more harm than good.
    pub max_run_samples: usize,
    /// Where to leave the repaired peaks, in dBFS.
    pub ceiling_dbfs: f32,
}

impl Default for DeclipOptions {
    fn default() -> Self {
        Self {
            threshold: CLIP_THRESHOLD,
            max_run_samples: 512,
            ceiling_dbfs: -1.0,
        }
    }
}

impl DeclipOptions {
    fn validate(&self) -> Result<()> {
        if !(self.threshold > 0.0 && self.threshold <= 1.0) {
            return Err(EngineError::invalid(
                STAGE_NAME,
                "threshold must be in (0, 1]",
            ));
        }
        if self.max_run_samples == 0 {
            return Err(EngineError::invalid(
                STAGE_NAME,
                "max run length must be at least 1 sample",
            ));
        }
        if self.ceiling_dbfs > 0.0 {
            return Err(EngineError::invalid(
                STAGE_NAME,
                "ceiling must be at or below 0 dBFS",
            ));
        }
        Ok(())
    }
}

/// Catmull-Rom cubic through four points, evaluated at `t` in `[0, 1]` between
/// `p1` and `p2`.
fn cubic(p0: f32, p1: f32, p2: f32, p3: f32, t: f32) -> f32 {
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * ((2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)
}

/// Repair one channel's clipped runs, returning how many it repaired.
fn declip_plane(plane: &mut [f32], options: DeclipOptions) -> usize {
    let len = plane.len();
    let mut repaired = 0usize;
    let mut i = 0usize;
    while i < len {
        if plane[i].abs() < options.threshold {
            i += 1;
            continue;
        }
        let start = i;
        let mut end = i;
        while end < len && plane[end].abs() >= options.threshold {
            end += 1;
        }
        let run = end - start;
        i = end;

        if run < MIN_CLIP_RUN || run > options.max_run_samples {
            continue;
        }
        // Anchor on the two good samples either side of the run; without them
        // (a run at the very edge) there is nothing to interpolate through.
        if start < 2 || end + 1 >= len {
            continue;
        }
        let p0 = plane[start - 2];
        let p1 = plane[start - 1];
        let p2 = plane[end];
        let p3 = plane[end + 1];
        let steps = run + 1;
        for (offset, slot) in plane[start..end].iter_mut().enumerate() {
            let t = (offset + 1) as f32 / steps as f32;
            *slot = cubic(p0, p1, p2, p3, t);
        }
        repaired += 1;
    }
    repaired
}

/// Repair clipping in `buffer` in place.
pub fn declip(buffer: &mut SampleBuffer, options: DeclipOptions) -> Result<StageOutcome> {
    options.validate()?;

    let (clipped_before, runs_before) = count_clipping(buffer, options.threshold);
    if runs_before == 0 {
        return Ok(StageOutcome::skipped(
            STAGE_NAME,
            if clipped_before == 0 {
                "nothing was clipped".to_string()
            } else {
                format!("{clipped_before} samples touched full scale but formed no run")
            },
        ));
    }

    let channels = buffer.spec().channel_count();
    let frames = buffer.frame_count();
    let mut planes = buffer.to_planes();
    let mut repaired = 0usize;
    for plane in &mut planes {
        repaired += declip_plane(plane, options);
    }

    let mut samples = vec![0.0f32; frames * channels];
    for (channel, plane) in planes.iter().enumerate() {
        for (frame, value) in plane.iter().enumerate() {
            samples[frame * channels + channel] = *value;
        }
    }
    buffer.set_samples(samples)?;

    // The reconstructed peaks overshoot full scale by design; pull them back.
    let ceiling = 10f32.powf(options.ceiling_dbfs / 20.0);
    let peak = buffer.peak();
    let mut gain_db = 0.0f64;
    if peak > ceiling {
        let gain = ceiling / peak;
        buffer.apply_gain(gain);
        gain_db = 20.0 * (gain as f64).log10();
    }

    if repaired == 0 {
        return Ok(StageOutcome::skipped(
            STAGE_NAME,
            format!(
                "{runs_before} clipped runs were all too long or too close to an edge to repair"
            ),
        ));
    }

    Ok(StageOutcome::applied(
        STAGE_NAME,
        format!("interpolated {repaired} of {runs_before} clipped runs ({clipped_before} samples)"),
    )
    .with_gain_db(gain_db))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analyze::analyze;
    use opsovox_core::test_signals::{clipped_sine, sine, SPEC_MONO_48K, SPEC_STEREO_48K};

    #[test]
    fn declipping_reduces_the_clipped_sample_count() {
        let mut buf = clipped_sine(SPEC_MONO_48K, 200.0, 2.0, 0.5, 1.0);
        let before = analyze(&buf).unwrap();
        assert!(before.clipped_samples > 0);

        let outcome = declip(&mut buf, DeclipOptions::default()).unwrap();
        assert!(outcome.applied, "{}", outcome.detail);
        let after = analyze(&buf).unwrap();
        assert_eq!(
            after.clipped_samples, 0,
            "{} samples are still clipped",
            after.clipped_samples
        );
        assert!(after.clip_runs < before.clip_runs);
    }

    #[test]
    fn repaired_peaks_land_under_the_ceiling() {
        let mut buf = clipped_sine(SPEC_MONO_48K, 200.0, 2.0, 0.5, 1.0);
        let options = DeclipOptions {
            ceiling_dbfs: -1.0,
            ..Default::default()
        };
        declip(&mut buf, options).unwrap();
        let ceiling = 10f32.powf(-1.0 / 20.0);
        assert!(
            buf.peak() <= ceiling + 1e-4,
            "peak {} exceeds the ceiling {ceiling}",
            buf.peak()
        );
    }

    #[test]
    fn the_flat_tops_become_curved_again() {
        let mut buf = clipped_sine(SPEC_MONO_48K, 200.0, 2.0, 0.2, 1.0);
        declip(&mut buf, DeclipOptions::default()).unwrap();
        // Find the highest sample and check its neighbours are lower: a flat top
        // would have several samples at exactly the same value.
        let (peak_idx, peak) = buf
            .samples()
            .iter()
            .enumerate()
            .skip(1)
            .take(buf.samples().len() - 2)
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, v)| (i, *v))
            .unwrap();
        assert!(buf.samples()[peak_idx - 1] < peak);
        assert!(buf.samples()[peak_idx + 1] < peak);
    }

    #[test]
    fn clean_audio_is_left_untouched() {
        let mut buf = sine(SPEC_MONO_48K, 1_000.0, 0.5, 0.2);
        let original = buf.clone();
        let outcome = declip(&mut buf, DeclipOptions::default()).unwrap();
        assert!(!outcome.applied);
        assert!(outcome.detail.contains("nothing was clipped"));
        assert_eq!(buf, original);
    }

    #[test]
    fn a_single_full_scale_sample_is_not_a_run_to_repair() {
        let mut buf = sine(SPEC_MONO_48K, 1_000.0, 0.5, 0.2);
        buf.samples_mut()[500] = 1.0;
        let outcome = declip(&mut buf, DeclipOptions::default()).unwrap();
        assert!(!outcome.applied);
        assert!(outcome.detail.contains("no run"));
    }

    #[test]
    fn saturated_stretches_longer_than_the_limit_are_left_alone() {
        // A whole second held at full scale is not recoverable clipping.
        let mut buf = SampleBuffer::new(vec![1.0; 48_000], SPEC_MONO_48K).unwrap();
        let outcome = declip(
            &mut buf,
            DeclipOptions {
                max_run_samples: 64,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!outcome.applied);
        assert!(outcome.detail.contains("too long"));
    }

    #[test]
    fn stereo_channels_are_repaired_independently() {
        let clipped = clipped_sine(SPEC_MONO_48K, 200.0, 2.0, 0.2, 1.0);
        let clean = sine(SPEC_MONO_48K, 200.0, 0.3, 0.2);
        let mut buf = SampleBuffer::from_planes(
            &[clipped.into_samples(), clean.clone().into_samples()],
            48_000,
        )
        .unwrap();
        let outcome = declip(&mut buf, DeclipOptions::default()).unwrap();
        assert!(outcome.applied);
        assert_eq!(buf.spec().channels, 2);
        // Channel 1 was clean; after the post-repair attenuation it should still
        // be a scaled copy of itself, with the same shape.
        let channel = buf.channel(1).unwrap();
        let ratio = channel[100] / clean.samples()[100];
        assert!(channel
            .iter()
            .zip(clean.samples())
            .skip(10)
            .take(1_000)
            .all(|(a, b)| (a - b * ratio).abs() < 1e-4));
    }

    #[test]
    fn frame_count_and_spec_survive() {
        let mut buf = clipped_sine(SPEC_STEREO_48K, 200.0, 2.0, 0.2, 1.0);
        let frames = buf.frame_count();
        declip(&mut buf, DeclipOptions::default()).unwrap();
        assert_eq!(buf.frame_count(), frames);
        assert_eq!(buf.spec(), SPEC_STEREO_48K);
    }

    #[test]
    fn nonsensical_options_are_refused() {
        let mut buf = clipped_sine(SPEC_MONO_48K, 200.0, 2.0, 0.1, 1.0);
        for bad in [
            DeclipOptions {
                threshold: 0.0,
                ..Default::default()
            },
            DeclipOptions {
                max_run_samples: 0,
                ..Default::default()
            },
            DeclipOptions {
                ceiling_dbfs: 3.0,
                ..Default::default()
            },
        ] {
            assert!(declip(&mut buf, bad).is_err(), "{bad:?} was accepted");
        }
    }

    #[test]
    fn the_interpolant_passes_through_its_anchors() {
        assert!((cubic(0.0, 1.0, 2.0, 3.0, 0.0) - 1.0).abs() < 1e-6);
        assert!((cubic(0.0, 1.0, 2.0, 3.0, 1.0) - 2.0).abs() < 1e-6);
        // A straight line stays straight.
        assert!((cubic(0.0, 1.0, 2.0, 3.0, 0.5) - 1.5).abs() < 1e-6);
    }
}
