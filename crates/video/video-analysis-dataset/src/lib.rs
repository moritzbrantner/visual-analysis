#![doc = include_str!("../README.md")]

mod analysis_records;
mod canonical_wire;
mod dataset;
mod media_records;
mod record;
pub mod surface;
#[cfg(test)]
mod test_support;

pub use analysis_records::{
    metric_records, AnalysisEventRecord, BoundingBoxRecord, CutRecord, FeatureRecord, FeatureValue,
    MetricRecord, ObservationKindRecord, ObservationRecord, SceneRecord, TrackRecord,
};
pub use dataset::{AnalysisDataset, DatasetMetadata, DATASET_SCHEMA_VERSION};
pub use media_records::{
    AudioFrameRecord, AudioSampleFormatRecord, FramePositionRecord, PixelFormatRecord,
    TextSegmentRecord, TimestampRecord, VideoFrameRecord,
};
pub use record::DatasetRecord;
