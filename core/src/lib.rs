//! Format-agnostic media primitives for Opsovox.
//!
//! This crate holds the parts that are not specific to audio clean-up, and not
//! specific to audio where being general costs nothing: decoding a container
//! into PCM, measuring loudness to ITU-R BS.1770, profiling a recording's noise
//! floor, filter and STFT primitives, resampling and WAV output. A later video
//! phase is meant to depend on this crate unchanged, which is why the names here
//! speak of *media* and *samples* rather than of podcasts or voice.
//!
//! The audio clean-up pipeline that composes these primitives lives in
//! `opsovox-audio-engine`; the command line tool lives in `opsovox-audio-cli`.
//!
//! # Example
//!
//! ```
//! use opsovox_core::loudness::LoudnessMeter;
//! use opsovox_core::test_signals::{sine, SPEC_MONO_48K};
//!
//! let tone = sine(SPEC_MONO_48K, 1_000.0, 0.5, 2.0);
//! let summary = LoudnessMeter::measure(&tone)?;
//! let lufs = summary.integrated_lufs.expect("a tone is not silence");
//! assert!(lufs < 0.0);
//! # Ok::<(), opsovox_core::CoreError>(())
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![warn(rust_2018_idioms)]

pub mod buffer;
pub mod decode;
pub mod encode;
pub mod error;
pub mod filter;
pub mod loudness;
pub mod noise;
pub mod resample;
pub mod stft;
pub mod test_signals;

pub use buffer::{AudioSpec, SampleBuffer};
pub use decode::{decode_file, Decoder, SymphoniaDecoder};
pub use encode::{encode_wav, read_wav, write_wav, WavSampleFormat};
pub use error::{CoreError, Result};
pub use filter::{Biquad, FilterChain, BUTTERWORTH_Q};
pub use loudness::{LoudnessMeter, LoudnessSummary};
pub use noise::{NoiseEstimateOptions, NoiseProfile, NoiseProfileBuilder};
pub use resample::{resample, resample_if_needed};
pub use stft::Stft;
