//! The stage abstraction.
//!
//! Every processing step in this crate is a plain function that can be called on
//! its own; this trait is the uniform wrapper the pipeline uses to run them in
//! sequence and collect their outcomes. Implementing it is how a caller adds a
//! step of their own without touching [`crate::pipeline`].

use crate::error::Result;
use crate::report::StageOutcome;
use opsovox_core::buffer::SampleBuffer;

/// One step of the clean-up flow.
pub trait Stage {
    /// The stage's name, as it appears in the quality report.
    fn name(&self) -> &'static str;

    /// Process `buffer` in place and say what was done.
    fn apply(&mut self, buffer: &mut SampleBuffer) -> Result<StageOutcome>;
}

/// Adapts a closure into a [`Stage`], for one-off steps.
pub struct FnStage<F> {
    name: &'static str,
    f: F,
}

impl<F> FnStage<F>
where
    F: FnMut(&mut SampleBuffer) -> Result<StageOutcome>,
{
    /// Wrap `f` as a stage called `name`.
    pub fn new(name: &'static str, f: F) -> Self {
        Self { name, f }
    }
}

impl<F> Stage for FnStage<F>
where
    F: FnMut(&mut SampleBuffer) -> Result<StageOutcome>,
{
    fn name(&self) -> &'static str {
        self.name
    }

    fn apply(&mut self, buffer: &mut SampleBuffer) -> Result<StageOutcome> {
        (self.f)(buffer)
    }
}

/// Run `stages` over `buffer` in order, collecting every outcome.
///
/// The first error stops the run; the outcomes gathered so far are lost with it,
/// which is the right trade for a pipeline that must not half-process audio.
pub fn run_stages(
    buffer: &mut SampleBuffer,
    stages: &mut [&mut dyn Stage],
) -> Result<Vec<StageOutcome>> {
    let mut outcomes = Vec::with_capacity(stages.len());
    for stage in stages.iter_mut() {
        outcomes.push(stage.apply(buffer)?);
    }
    Ok(outcomes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::EngineError;
    use opsovox_core::test_signals::{sine, SPEC_MONO_48K};

    #[test]
    fn a_closure_can_be_a_stage() {
        let mut halve = FnStage::new("halve", |buffer: &mut SampleBuffer| {
            buffer.apply_gain(0.5);
            Ok(StageOutcome::applied("halve", "halved the signal"))
        });
        assert_eq!(halve.name(), "halve");

        let mut buf = sine(SPEC_MONO_48K, 1_000.0, 0.5, 0.01);
        let outcome = halve.apply(&mut buf).unwrap();
        assert!(outcome.applied);
        assert!((buf.peak() - 0.25).abs() < 1e-3);
    }

    #[test]
    fn stages_run_in_order_and_every_outcome_is_kept() {
        let mut first = FnStage::new("first", |buffer: &mut SampleBuffer| {
            buffer.apply_gain(2.0);
            Ok(StageOutcome::applied("first", "doubled"))
        });
        let mut second = FnStage::new("second", |_: &mut SampleBuffer| {
            Ok(StageOutcome::skipped("second", "nothing to do"))
        });

        let mut buf = sine(SPEC_MONO_48K, 1_000.0, 0.25, 0.01);
        let outcomes = run_stages(&mut buf, &mut [&mut first, &mut second]).unwrap();
        assert_eq!(outcomes.len(), 2);
        assert_eq!(outcomes[0].name, "first");
        assert!(outcomes[0].applied);
        assert!(!outcomes[1].applied);
        assert!((buf.peak() - 0.5).abs() < 1e-3);
    }

    #[test]
    fn the_first_error_stops_the_run() {
        let mut ran_after = false;
        {
            let mut failing = FnStage::new("failing", |_: &mut SampleBuffer| {
                Err(EngineError::invalid("failing", "always fails"))
            });
            let mut after = FnStage::new("after", |_: &mut SampleBuffer| {
                ran_after = true;
                Ok(StageOutcome::applied("after", "ran"))
            });
            let mut buf = sine(SPEC_MONO_48K, 1_000.0, 0.25, 0.01);
            assert!(run_stages(&mut buf, &mut [&mut failing, &mut after]).is_err());
        }
        assert!(!ran_after, "a stage ran after the failure");
    }

    #[test]
    fn an_empty_stage_list_is_a_no_op() {
        let mut buf = sine(SPEC_MONO_48K, 1_000.0, 0.25, 0.01);
        let original = buf.clone();
        assert!(run_stages(&mut buf, &mut []).unwrap().is_empty());
        assert_eq!(buf, original);
    }
}
