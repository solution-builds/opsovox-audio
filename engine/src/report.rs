//! What the pipeline measured and what it changed.
//!
//! The report is a first-class output, not a log: the "quality report" feature
//! reads it, the CLI prints it, and a later API phase is expected to serialise
//! it.

use crate::analyze::Analysis;
use std::fmt;

/// What one stage did to the audio.
#[derive(Debug, Clone, PartialEq)]
pub struct StageOutcome {
    /// The stage's name, as [`crate::stage::Stage::name`] gives it.
    pub name: &'static str,
    /// Whether the stage changed the audio at all.
    pub applied: bool,
    /// A human-readable account of what it did, or why it did nothing.
    pub detail: String,
    /// Broadband gain the stage applied, in dB, when that is the right summary.
    pub gain_db: Option<f64>,
    /// Frames removed by the stage, for the trimming stages.
    pub frames_removed: Option<usize>,
}

impl StageOutcome {
    /// A stage that ran and changed something.
    pub fn applied(name: &'static str, detail: impl Into<String>) -> Self {
        Self {
            name,
            applied: true,
            detail: detail.into(),
            gain_db: None,
            frames_removed: None,
        }
    }

    /// A stage that deliberately did nothing, with the reason.
    pub fn skipped(name: &'static str, detail: impl Into<String>) -> Self {
        Self {
            name,
            applied: false,
            detail: detail.into(),
            gain_db: None,
            frames_removed: None,
        }
    }

    /// Record the broadband gain this stage applied.
    pub fn with_gain_db(mut self, gain_db: f64) -> Self {
        self.gain_db = Some(gain_db);
        self
    }

    /// Record how many frames this stage removed.
    pub fn with_frames_removed(mut self, frames: usize) -> Self {
        self.frames_removed = Some(frames);
        self
    }
}

/// Something worth telling the user about the material itself.
#[derive(Debug, Clone, PartialEq)]
pub enum Warning {
    /// The input was clipped before it ever reached the pipeline.
    InputClipped {
        /// How many samples sat at or above full scale.
        samples: usize,
        /// How many separate runs of clipping those samples formed.
        runs: usize,
    },
    /// The noise floor is high enough to be audible after processing.
    HighNoiseFloor {
        /// Measured noise floor, in dBFS.
        floor_dbfs: f64,
    },
    /// No quiet stretch was found, so the noise floor could not be profiled.
    NoNoiseProfile,
    /// The material is quieter than the loudness target by more than this much,
    /// so reaching the target would amplify the noise floor noticeably.
    LargeGainRequired {
        /// The gain that would be needed, in dB.
        gain_db: f64,
    },
    /// The material was too short to measure loudness over a gating block.
    TooShortToMeasure {
        /// How long it was, in seconds.
        duration_secs: f64,
    },
    /// The output still peaks above the limiter's ceiling.
    OutputAboveCeiling {
        /// Where the output peaks, in dBFS.
        peak_dbfs: f64,
        /// Where it was meant to peak, in dBFS.
        ceiling_dbfs: f64,
    },
}

impl fmt::Display for Warning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Warning::InputClipped { samples, runs } => write!(
                f,
                "the input was already clipped: {samples} samples in {runs} runs"
            ),
            Warning::HighNoiseFloor { floor_dbfs } => {
                write!(f, "the noise floor is high at {floor_dbfs:.1} dBFS")
            }
            Warning::NoNoiseProfile => write!(
                f,
                "no quiet stretch was found, so the noise floor could not be profiled"
            ),
            Warning::LargeGainRequired { gain_db } => write!(
                f,
                "reaching the loudness target needs {gain_db:+.1} dB, which will lift the noise floor too"
            ),
            Warning::TooShortToMeasure { duration_secs } => write!(
                f,
                "at {duration_secs:.2} s the material is too short for a loudness measurement"
            ),
            Warning::OutputAboveCeiling {
                peak_dbfs,
                ceiling_dbfs,
            } => write!(
                f,
                "the output peaks at {peak_dbfs:.2} dBFS, above the {ceiling_dbfs:.2} dBFS ceiling"
            ),
        }
    }
}

/// The full account of one clean-up run.
#[derive(Debug, Clone, PartialEq)]
pub struct QualityReport {
    /// What the material looked like on the way in.
    pub input: Analysis,
    /// What it looked like on the way out.
    pub output: Analysis,
    /// Every stage, in the order it ran.
    pub stages: Vec<StageOutcome>,
    /// Anything the user should know about the material.
    pub warnings: Vec<Warning>,
}

impl QualityReport {
    /// Start a report from an input analysis.
    pub fn new(input: Analysis) -> Self {
        Self {
            output: input.clone(),
            input,
            stages: Vec::new(),
            warnings: Vec::new(),
        }
    }

    /// Record a stage outcome.
    pub fn push_stage(&mut self, outcome: StageOutcome) {
        self.stages.push(outcome);
    }

    /// Record a warning, ignoring exact duplicates.
    pub fn push_warning(&mut self, warning: Warning) {
        if !self.warnings.contains(&warning) {
            self.warnings.push(warning);
        }
    }

    /// The stages that actually changed the audio.
    pub fn applied_stages(&self) -> impl Iterator<Item = &StageOutcome> {
        self.stages.iter().filter(|s| s.applied)
    }

    /// Whether a named stage ran and changed something.
    pub fn stage_applied(&self, name: &str) -> bool {
        self.stages.iter().any(|s| s.name == name && s.applied)
    }

    /// Total loudness change from input to output, in LU.
    pub fn loudness_change_lu(&self) -> Option<f64> {
        match (self.input.integrated_lufs, self.output.integrated_lufs) {
            (Some(before), Some(after)) => Some(after - before),
            _ => None,
        }
    }
}

fn format_lufs(value: Option<f64>) -> String {
    value.map_or_else(|| "n/a".to_string(), |v| format!("{v:.1} LUFS"))
}

fn format_dbfs(value: Option<f64>) -> String {
    value.map_or_else(|| "silent".to_string(), |v| format!("{v:.1} dBFS"))
}

impl fmt::Display for QualityReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Quality report")?;
        writeln!(f, "──────────────")?;
        writeln!(
            f,
            "  duration        {:.2} s -> {:.2} s",
            self.input.duration_secs, self.output.duration_secs
        )?;
        writeln!(
            f,
            "  loudness        {} -> {}",
            format_lufs(self.input.integrated_lufs),
            format_lufs(self.output.integrated_lufs)
        )?;
        writeln!(
            f,
            "  true peak       {} -> {}",
            format_dbfs(self.input.sample_peak_dbfs),
            format_dbfs(self.output.sample_peak_dbfs)
        )?;
        writeln!(
            f,
            "  noise floor     {} -> {}",
            format_dbfs(self.input.noise_floor_dbfs),
            format_dbfs(self.output.noise_floor_dbfs)
        )?;
        writeln!(
            f,
            "  clipped samples {} -> {}",
            self.input.clipped_samples, self.output.clipped_samples
        )?;

        writeln!(f)?;
        writeln!(f, "Stages")?;
        writeln!(f, "──────")?;
        for stage in &self.stages {
            let mark = if stage.applied { "✓" } else { "·" };
            writeln!(f, "  {mark} {:<18} {}", stage.name, stage.detail)?;
        }

        if !self.warnings.is_empty() {
            writeln!(f)?;
            writeln!(f, "Warnings")?;
            writeln!(f, "────────")?;
            for warning in &self.warnings {
                writeln!(f, "  ! {warning}")?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use opsovox_core::test_signals::{sine, SPEC_MONO_48K};

    fn analysis() -> Analysis {
        crate::analyze::analyze(&sine(SPEC_MONO_48K, 1_000.0, 0.5, 1.0)).unwrap()
    }

    #[test]
    fn a_new_report_starts_with_input_equal_to_output() {
        let report = QualityReport::new(analysis());
        assert_eq!(report.input, report.output);
        assert!(report.stages.is_empty());
        assert_eq!(report.loudness_change_lu(), Some(0.0));
    }

    #[test]
    fn stage_outcomes_are_queryable_by_name() {
        let mut report = QualityReport::new(analysis());
        report.push_stage(StageOutcome::applied("normalize_loudness", "+4.0 dB").with_gain_db(4.0));
        report.push_stage(StageOutcome::skipped("denoise", "no noise profile"));
        assert!(report.stage_applied("normalize_loudness"));
        assert!(!report.stage_applied("denoise"));
        assert_eq!(report.applied_stages().count(), 1);
        assert_eq!(report.stages[0].gain_db, Some(4.0));
    }

    #[test]
    fn duplicate_warnings_are_collapsed() {
        let mut report = QualityReport::new(analysis());
        report.push_warning(Warning::NoNoiseProfile);
        report.push_warning(Warning::NoNoiseProfile);
        report.push_warning(Warning::HighNoiseFloor { floor_dbfs: -40.0 });
        assert_eq!(report.warnings.len(), 2);
    }

    #[test]
    fn the_display_form_names_every_stage_and_warning() {
        let mut report = QualityReport::new(analysis());
        report.push_stage(StageOutcome::applied(
            "denoise",
            "subtracted a -60 dBFS floor",
        ));
        report.push_stage(StageOutcome::skipped("declip", "nothing was clipped"));
        report.push_warning(Warning::NoNoiseProfile);
        let text = report.to_string();
        assert!(text.contains("denoise"));
        assert!(text.contains("declip"));
        assert!(text.contains("no quiet stretch"));
        assert!(text.contains("loudness"));
    }

    #[test]
    fn warnings_read_as_sentences() {
        assert!(Warning::InputClipped {
            samples: 12,
            runs: 3
        }
        .to_string()
        .contains("12 samples in 3 runs"));
        assert!(Warning::LargeGainRequired { gain_db: 18.0 }
            .to_string()
            .contains("+18.0 dB"));
        assert!(Warning::OutputAboveCeiling {
            peak_dbfs: -0.2,
            ceiling_dbfs: -1.0
        }
        .to_string()
        .contains("-0.20 dBFS"));
    }
}
