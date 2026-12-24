#![doc = include_str!("../README.md")]

mod aggregator;
mod bucket;
mod record;
pub mod surface;
#[cfg(test)]
mod test_support;

pub use aggregator::BucketAggregator;
pub use bucket::{
    AudioSummary, BucketConfig, BucketMode, DataBucket, NumericSummary, StreamSummary, TextSummary,
    VectorSummary, VideoSummary,
};
pub use record::{DataPayload, DataRecord, DataStreamKind};
