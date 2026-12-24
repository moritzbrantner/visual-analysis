#![doc = include_str!("../README.md")]

mod analyzer;
mod bounding_box;
mod collision;
mod detection;
pub mod surface;
#[cfg(test)]
mod test_support;
mod tracker;

pub use analyzer::ObjectTrackingAnalyzer;
pub use bounding_box::{bbox_intersection, bbox_intersects, bbox_iou};
pub use collision::{
    detect_detection_collisions, detect_detection_collisions_with_broad_phase,
    detect_track_collisions, detect_track_collisions_with_broad_phase, CollisionBroadPhaseOptions,
    CollisionBroadPhaseStrategy, CollisionCellSize, CollisionOptions, ObjectCollision,
};
pub use detection::{ObjectDetectionBackend, TrackedDetection};
pub use tracker::{IouTracker, ObjectTrack, TrackingOptions};
