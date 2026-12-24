//! Bucket configuration and the summaries a bucket carries.

use std::collections::BTreeMap;

use video_analysis_core::{DetectError, Result, Timestamp};

use crate::record::DataStreamKind;

#[derive(Debug, Clone, Copy, PartialEq)]
/// Variants describing bucket mode.
pub enum BucketMode {
    /// The fixed duration variant.
    FixedDuration {
        /// The seconds value for this variant.
        seconds: f64,
    },
    /// The record count variant.
    RecordCount {
        /// The records value for this variant.
        records: u64,
    },
    /// The byte size variant.
    ByteSize {
        /// Byte count associated with this variant.
        bytes: u64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq)]
/// Data type for bucket config.
pub struct BucketConfig {
    /// The mode value.
    pub mode: BucketMode,
    /// The max vector dimensions value.
    pub max_vector_dimensions: usize,
}

impl BucketConfig {
    /// Returns fixed duration seconds.
    pub fn fixed_duration_seconds(seconds: f64) -> Result<Self> {
        let config = Self {
            mode: BucketMode::FixedDuration { seconds },
            ..Self::default()
        };
        config.validate()?;
        Ok(config)
    }

    /// Returns record count.
    pub fn record_count(records: u64) -> Result<Self> {
        let config = Self {
            mode: BucketMode::RecordCount { records },
            ..Self::default()
        };
        config.validate()?;
        Ok(config)
    }

    /// Returns byte size.
    pub fn byte_size(bytes: u64) -> Result<Self> {
        let config = Self {
            mode: BucketMode::ByteSize { bytes },
            ..Self::default()
        };
        config.validate()?;
        Ok(config)
    }

    /// Returns max vector dimensions.
    pub fn max_vector_dimensions(mut self, dimensions: usize) -> Self {
        self.max_vector_dimensions = dimensions;
        self
    }

    pub(crate) fn validate(self) -> Result<()> {
        match self.mode {
            BucketMode::FixedDuration { seconds } if seconds <= 0.0 || !seconds.is_finite() => {
                Err(DetectError::InvalidArgument(
                    "bucket duration must be a finite positive value".to_string(),
                ))
            }
            BucketMode::RecordCount { records: 0 } => Err(DetectError::InvalidArgument(
                "bucket record count must be positive".to_string(),
            )),
            BucketMode::ByteSize { bytes: 0 } => Err(DetectError::InvalidArgument(
                "bucket byte size must be positive".to_string(),
            )),
            _ => Ok(()),
        }
    }
}

impl Default for BucketConfig {
    fn default() -> Self {
        Self {
            mode: BucketMode::RecordCount { records: 1_000 },
            max_vector_dimensions: 256,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
/// Data type for data bucket.
pub struct DataBucket {
    /// The bucket index value.
    pub bucket_index: u64,
    /// The mode value.
    pub mode: BucketMode,
    /// The records value.
    pub records: u64,
    /// The estimated bytes value.
    pub estimated_bytes: u64,
    /// The start timestamp value.
    pub start_timestamp: Option<Timestamp>,
    /// The end timestamp value.
    pub end_timestamp: Option<Timestamp>,
    /// The streams value.
    pub streams: BTreeMap<String, StreamSummary>,
}

#[derive(Debug, Default, Clone, PartialEq)]
/// Data type for stream summary.
pub struct StreamSummary {
    /// The records value.
    pub records: u64,
    /// The estimated bytes value.
    pub estimated_bytes: u64,
    /// The first sequence value.
    pub first_sequence: Option<u64>,
    /// The last sequence value.
    pub last_sequence: Option<u64>,
    /// The first timestamp value.
    pub first_timestamp: Option<Timestamp>,
    /// The last timestamp value.
    pub last_timestamp: Option<Timestamp>,
    /// The payload counts value.
    pub payload_counts: BTreeMap<DataStreamKind, u64>,
    /// The video value.
    pub video: VideoSummary,
    /// The audio value.
    pub audio: AudioSummary,
    /// Text content for this value.
    pub text: TextSummary,
    /// The numeric value.
    pub numeric: NumericSummary,
    /// The vector value.
    pub vector: VectorSummary,
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
/// Data type for video summary.
pub struct VideoSummary {
    /// The frames value.
    pub frames: u64,
    /// The pixels value.
    pub pixels: u64,
    /// The max width value.
    pub max_width: u32,
    /// The max height value.
    pub max_height: u32,
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
/// Data type for audio summary.
pub struct AudioSummary {
    /// The frames value.
    pub frames: u64,
    /// The samples per channel value.
    pub samples_per_channel: u64,
    /// The max channels value.
    pub max_channels: u16,
    /// The sample rates value.
    pub sample_rates: BTreeMap<u32, u64>,
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
/// Data type for text summary.
pub struct TextSummary {
    /// The segments value.
    pub segments: u64,
    /// The bytes value.
    pub bytes: u64,
    /// The chars value.
    pub chars: u64,
    /// The words value.
    pub words: u64,
}

#[derive(Debug, Default, Clone, PartialEq)]
/// Data type for numeric summary.
pub struct NumericSummary {
    /// Number of items represented by this value.
    pub count: u64,
    /// The finite count value.
    pub finite_count: u64,
    /// The non finite count value.
    pub non_finite_count: u64,
    /// The min value.
    pub min: Option<f64>,
    /// The max value.
    pub max: Option<f64>,
    /// The mean value.
    pub mean: Option<f64>,
}

#[derive(Debug, Default, Clone, PartialEq)]
/// Data type for vector summary.
pub struct VectorSummary {
    /// Number of items represented by this value.
    pub count: u64,
    /// The finite count value.
    pub finite_count: u64,
    /// The non finite count value.
    pub non_finite_count: u64,
    /// The dimensions value.
    pub dimensions: Option<usize>,
    /// The mismatched dimensions value.
    pub mismatched_dimensions: u64,
    /// The tracked dimensions value.
    pub tracked_dimensions: usize,
    /// The tracked mean count value.
    pub tracked_mean_count: u64,
    /// The mean value.
    pub mean: Vec<f64>,
    /// The min norm value.
    pub min_norm: Option<f64>,
    /// The max norm value.
    pub max_norm: Option<f64>,
    /// The mean norm value.
    pub mean_norm: Option<f64>,
}
