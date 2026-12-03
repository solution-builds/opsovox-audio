//! Error type shared by every `opsovox-core` primitive.

use std::path::PathBuf;

/// Convenience alias for results produced by this crate.
pub type Result<T> = std::result::Result<T, CoreError>;

/// Everything that can go wrong inside `opsovox-core`.
#[derive(Debug, thiserror::Error)]
pub enum CoreError {
    /// An underlying I/O operation failed.
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),

    /// The container or codec could not be handled.
    #[error("decode error: {0}")]
    Decode(String),

    /// The media file contained no usable audio track.
    #[error("no audio track found in {0}")]
    NoAudioTrack(PathBuf),

    /// WAV reading/writing failed.
    #[error("wav error: {0}")]
    Wav(String),

    /// Resampling failed or was asked for an impossible rate.
    #[error("resample error: {0}")]
    Resample(String),

    /// A caller passed arguments that cannot describe valid audio.
    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    /// Two buffers that had to agree on sample rate or channel count did not.
    #[error("spec mismatch: expected {expected:?}, found {found:?}")]
    SpecMismatch {
        /// The spec that was required.
        expected: crate::buffer::AudioSpec,
        /// The spec that was supplied.
        found: crate::buffer::AudioSpec,
    },
}

impl From<hound::Error> for CoreError {
    fn from(err: hound::Error) -> Self {
        match err {
            hound::Error::IoError(io) => CoreError::Io(io),
            other => CoreError::Wav(other.to_string()),
        }
    }
}
