//! The trim-silence stage: drop dead air from the head and tail.

use crate::analyze::{silence_bounds, SILENCE_THRESHOLD};
use crate::error::{EngineError, Result};
use crate::report::StageOutcome;
use opsovox_core::buffer::SampleBuffer;

/// This stage's name, as it appears in the report.
pub const STAGE_NAME: &str = "trim_silence";

/// How to trim silence.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrimOptions {
    /// A frame quieter than this in every channel counts as silence.
    pub threshold: f32,
    /// How much silence to leave in place at each end, in milliseconds. Trimming
    /// flush to the first sample makes speech sound clipped.
    pub padding_ms: f64,
    /// Trim the start.
    pub trim_head: bool,
    /// Trim the end.
    pub trim_tail: bool,
}

impl Default for TrimOptions {
    fn default() -> Self {
        Self {
            threshold: SILENCE_THRESHOLD,
            padding_ms: 100.0,
            trim_head: true,
            trim_tail: true,
        }
    }
}

impl TrimOptions {
    fn validate(&self) -> Result<()> {
        if !self.threshold.is_finite() || self.threshold < 0.0 {
            return Err(EngineError::invalid(STAGE_NAME, "threshold must be >= 0"));
        }
        if !self.padding_ms.is_finite() || self.padding_ms < 0.0 {
            return Err(EngineError::invalid(STAGE_NAME, "padding must be >= 0 ms"));
        }
        Ok(())
    }
}

/// Trim silence from the ends of `buffer` in place.
///
/// A buffer that is silent throughout is left as it is: removing everything
/// would be a surprising thing for a clean-up pass to do.
pub fn trim_silence(buffer: &mut SampleBuffer, options: TrimOptions) -> Result<StageOutcome> {
    options.validate()?;

    let frames = buffer.frame_count();
    if frames == 0 {
        return Ok(StageOutcome::skipped(STAGE_NAME, "the buffer is empty"));
    }

    let (leading, trailing) = silence_bounds(buffer, options.threshold);
    if leading == frames {
        return Ok(StageOutcome::skipped(
            STAGE_NAME,
            "the material is silent throughout, so nothing was trimmed",
        ));
    }

    let padding = (buffer.spec().sample_rate as f64 * options.padding_ms / 1000.0).round() as usize;
    let start = if options.trim_head {
        leading.saturating_sub(padding)
    } else {
        0
    };
    let end = if options.trim_tail {
        (frames - trailing + padding).min(frames)
    } else {
        frames
    };

    let removed = frames - (end - start);
    if removed == 0 {
        return Ok(StageOutcome::skipped(
            STAGE_NAME,
            "there was no silence beyond the padding to trim",
        ));
    }

    buffer.retain_frames(start, end);
    let rate = buffer.spec().sample_rate as f64;
    Ok(StageOutcome::applied(
        STAGE_NAME,
        format!(
            "trimmed {:.2} s from the start and {:.2} s from the end",
            start as f64 / rate,
            (frames - end) as f64 / rate
        ),
    )
    .with_frames_removed(removed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use opsovox_core::test_signals::{sine, with_leading_silence, SPEC_MONO_48K, SPEC_STEREO_48K};

    fn padded_tone(head_secs: f64, tail_secs: f64) -> SampleBuffer {
        let tone = sine(SPEC_MONO_48K, 1_000.0, 0.5, 1.0);
        let mut buf = with_leading_silence(&tone, head_secs);
        buf.append(&SampleBuffer::silence(
            SPEC_MONO_48K,
            (48_000.0 * tail_secs) as usize,
        ))
        .unwrap();
        buf
    }

    #[test]
    fn known_leading_silence_is_removed_down_to_the_padding() {
        let mut buf = padded_tone(1.0, 0.0);
        let outcome = trim_silence(
            &mut buf,
            TrimOptions {
                padding_ms: 100.0,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(outcome.applied, "{}", outcome.detail);
        // One second of silence, less 100 ms of padding, leaves 1.1 s in total.
        assert!(
            (buf.duration_secs() - 1.1).abs() < 0.01,
            "duration is {}",
            buf.duration_secs()
        );
        // A sine starts at zero, so the leading-silence scan may claim one more
        // frame than was padded on.
        let removed = outcome.frames_removed.unwrap();
        assert!(
            (43_200..=43_210).contains(&removed),
            "removed {removed} frames"
        );
    }

    #[test]
    fn trailing_silence_is_removed_too() {
        let mut buf = padded_tone(0.0, 2.0);
        trim_silence(&mut buf, TrimOptions::default()).unwrap();
        assert!(
            (buf.duration_secs() - 1.1).abs() < 0.01,
            "duration is {}",
            buf.duration_secs()
        );
    }

    #[test]
    fn head_and_tail_can_be_trimmed_separately() {
        let mut head_only = padded_tone(1.0, 1.0);
        trim_silence(
            &mut head_only,
            TrimOptions {
                trim_tail: false,
                ..Default::default()
            },
        )
        .unwrap();
        assert!((head_only.duration_secs() - 2.1).abs() < 0.01);

        let mut tail_only = padded_tone(1.0, 1.0);
        trim_silence(
            &mut tail_only,
            TrimOptions {
                trim_head: false,
                ..Default::default()
            },
        )
        .unwrap();
        assert!((tail_only.duration_secs() - 2.1).abs() < 0.01);
    }

    #[test]
    fn zero_padding_trims_flush_to_the_signal() {
        let mut buf = padded_tone(0.5, 0.5);
        trim_silence(
            &mut buf,
            TrimOptions {
                padding_ms: 0.0,
                ..Default::default()
            },
        )
        .unwrap();
        assert!((buf.duration_secs() - 1.0).abs() < 0.01);
    }

    #[test]
    fn audio_with_no_dead_air_is_left_alone() {
        let mut buf = sine(SPEC_MONO_48K, 1_000.0, 0.5, 1.0);
        let original = buf.clone();
        let outcome = trim_silence(&mut buf, TrimOptions::default()).unwrap();
        assert!(!outcome.applied);
        assert_eq!(buf, original);
    }

    #[test]
    fn silence_throughout_is_not_trimmed_to_nothing() {
        let mut buf = SampleBuffer::silence(SPEC_MONO_48K, 48_000);
        let outcome = trim_silence(&mut buf, TrimOptions::default()).unwrap();
        assert!(!outcome.applied);
        assert!(outcome.detail.contains("silent throughout"));
        assert_eq!(buf.frame_count(), 48_000);
    }

    #[test]
    fn an_empty_buffer_is_handled() {
        let mut buf = SampleBuffer::empty(SPEC_MONO_48K);
        let outcome = trim_silence(&mut buf, TrimOptions::default()).unwrap();
        assert!(!outcome.applied);
        assert!(buf.is_empty());
    }

    #[test]
    fn padding_larger_than_the_silence_trims_nothing() {
        let mut buf = padded_tone(0.05, 0.05);
        let outcome = trim_silence(
            &mut buf,
            TrimOptions {
                padding_ms: 500.0,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!outcome.applied);
        assert!((buf.duration_secs() - 1.1).abs() < 0.01);
    }

    #[test]
    fn stereo_is_trimmed_as_a_whole() {
        let tone = sine(SPEC_STEREO_48K, 1_000.0, 0.5, 0.5);
        let mut buf = with_leading_silence(&tone, 1.0);
        trim_silence(&mut buf, TrimOptions::default()).unwrap();
        assert_eq!(buf.spec().channels, 2);
        assert!((buf.duration_secs() - 0.6).abs() < 0.01);
    }

    #[test]
    fn nonsensical_options_are_refused() {
        let mut buf = padded_tone(0.5, 0.5);
        assert!(trim_silence(
            &mut buf,
            TrimOptions {
                padding_ms: -1.0,
                ..Default::default()
            }
        )
        .is_err());
    }
}
