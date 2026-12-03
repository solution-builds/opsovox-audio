//! The Opsovox Audio processing engine.
//!
//! A pure library: it decodes through `opsovox-core`, processes buffers in
//! memory, and hands back the audio plus a [`QualityReport`]. It knows nothing
//! about command lines, servers or configuration files, so the CLI, and later an
//! API and an MCP server, can all sit on top of the same functions.
//!
//! Each stage is a free function that can be called on its own:
//!
//! - [`analyze`] — noise floor, loudness, clipping, dead air
//! - [`denoise`] / [`denoise_auto`] — STFT spectral subtraction
//! - [`declip`] — interpolate across flat-topped runs
//! - [`trim_silence`] — drop dead air from the ends
//! - [`normalize_loudness`] — move to a LUFS target
//! - [`limit`] — hold the peaks under a ceiling
//! - [`convert`] / [`convert_to_file`] — resample and encode
//!
//! [`AudioPipeline`] composes them into the auto-clean flow without
//! reimplementing any of them.
//!
//! # Example
//!
//! ```
//! use opsovox_audio_engine::{AudioPipeline, Profile};
//! use opsovox_core::test_signals::{sine, SPEC_MONO_48K};
//!
//! // Stand-in for a decoded recording.
//! let quiet = sine(SPEC_MONO_48K, 440.0, 0.05, 2.0);
//!
//! let outcome = AudioPipeline::from_profile(Profile::Podcast).auto_clean(quiet)?;
//! assert!(outcome.report.stage_applied("normalize_loudness"));
//! println!("{}", outcome.report);
//! # Ok::<(), opsovox_audio_engine::EngineError>(())
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![warn(rust_2018_idioms)]

pub mod analyze;
pub mod convert;
pub mod declip;
pub mod denoise;
pub mod error;
pub mod limit;
pub mod normalize;
pub mod pipeline;
pub mod report;
pub mod stage;
pub mod trim;

pub use analyze::{analyze, analyze_with, Analysis};
pub use convert::{convert, convert_to_file, ConvertOptions, TargetFormat};
pub use declip::{declip, DeclipOptions};
pub use denoise::{denoise, denoise_auto, DenoiseOptions};
pub use error::{EngineError, Result};
pub use limit::{limit, LimitOptions};
pub use normalize::{normalize_loudness, NormalizeOptions, NormalizeResult};
pub use pipeline::{auto_clean_file, AudioPipeline, CleanOutcome, PipelineSettings, Profile};
pub use report::{QualityReport, StageOutcome, Warning};
pub use stage::{run_stages, FnStage, Stage};
pub use trim::{trim_silence, TrimOptions};

/// Re-exported so callers need not depend on `opsovox-core` directly.
pub use opsovox_core;
