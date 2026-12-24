#![doc = include_str!("../README.md")]

mod dedupe;
mod error;
mod group;
mod join;
mod order;
mod resample;
pub mod surface;
#[cfg(test)]
mod test_support;

pub use dedupe::{dedupe_by, dedupe_records, record_identity_key};
pub use error::{Result, TransformError};
pub use group::{group_by_scene, window_by_time, SceneGroup, TimeWindow};
pub use join::{
    join_by_frame, join_by_time, FrameJoinOptions, JoinedRecordPair, TemporalJoinOptions,
};
pub use order::{
    filter_dataset, filter_records, merge_sorted_by_time, record_frame_index, record_scene_index,
    record_timestamp_seconds, sort_by_time,
};
pub use resample::{resample_numeric_features, Aggregation};
