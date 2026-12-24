//! Errors of probing, starting and reading FFmpeg processes.

use thiserror::Error;
use video_analysis_core::DetectError;

use crate::media::{AudioStreamSelection, AudioStreamSelectionErrorReason, MediaStreamInventory};

#[derive(Debug, Error)]
/// Variants describing FFmpeg error.
pub enum FfmpegError {
    #[error("ffprobe failed for `{input}`: {message}")]
    /// The probe failed variant.
    ProbeFailed {
        /// Input value that triggered this variant.
        input: String,
        /// Diagnostic message for this variant.
        message: String,
    },
    #[error("ffmpeg failed to start for `{input}`: {message}")]
    /// The start failed variant.
    StartFailed {
        /// Input value that triggered this variant.
        input: String,
        /// Diagnostic message for this variant.
        message: String,
    },
    #[error("missing or invalid video metadata: {0}")]
    /// The invalid metadata variant.
    InvalidMetadata(String),
    #[error("invalid audio stream selection {selection:?}: {reason:?}")]
    /// Audio stream selection failed before decode.
    InvalidAudioStreamSelection {
        /// Requested stream selection.
        selection: AudioStreamSelection,
        /// Why the selection failed.
        reason: AudioStreamSelectionErrorReason,
        /// All streams available in the probed input.
        available_streams: MediaStreamInventory,
    },
    #[error("unsupported FFmpeg runtime for decode: {message}")]
    /// The selected runtime cannot perform this decode operation.
    UnsupportedRuntime {
        /// Diagnostic message for this variant.
        message: String,
    },
}

pub(crate) fn into_detect_error(error: FfmpegError) -> DetectError {
    match error {
        FfmpegError::UnsupportedRuntime { message } => DetectError::InvalidArgument(message),
        error => DetectError::Source(error.to_string()),
    }
}
