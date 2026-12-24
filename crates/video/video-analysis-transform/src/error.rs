//! Errors of dataset transforms.

use std::error::Error;
use std::fmt;

#[derive(Debug, Clone, PartialEq)]
/// Variants describing transform error.
pub enum TransformError {
    /// The invalid window seconds variant.
    InvalidWindowSeconds(f64),
    /// The invalid tolerance seconds variant.
    InvalidToleranceSeconds(f64),
}

impl fmt::Display for TransformError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidWindowSeconds(value) => {
                write!(f, "window seconds must be finite and positive, got {value}")
            }
            Self::InvalidToleranceSeconds(value) => {
                write!(
                    f,
                    "tolerance seconds must be finite and non-negative, got {value}"
                )
            }
        }
    }
}

impl Error for TransformError {}

/// Type alias for result.
pub type Result<T> = std::result::Result<T, TransformError>;
