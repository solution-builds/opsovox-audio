//! Error type for the audio engine.

/// Convenience alias for results produced by this crate.
pub type Result<T> = std::result::Result<T, EngineError>;

/// Everything that can go wrong while cleaning or converting audio.
#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    /// A primitive in `opsovox-core` failed.
    #[error(transparent)]
    Core(#[from] opsovox_core::CoreError),

    /// A target container or codec is not implemented yet.
    #[error("{0} output is not supported yet")]
    UnsupportedFormat(&'static str),

    /// A stage was handed options it cannot act on.
    #[error("invalid {stage} option: {detail}")]
    InvalidOption {
        /// Which stage rejected the options.
        stage: &'static str,
        /// What was wrong with them.
        detail: String,
    },

    /// A stage needs something the material does not provide.
    #[error("cannot {action}: {detail}")]
    NotApplicable {
        /// What was being attempted.
        action: &'static str,
        /// Why it could not be done.
        detail: String,
    },
}

impl EngineError {
    /// Shorthand for [`EngineError::InvalidOption`].
    pub fn invalid(stage: &'static str, detail: impl Into<String>) -> Self {
        EngineError::InvalidOption {
            stage,
            detail: detail.into(),
        }
    }
}
