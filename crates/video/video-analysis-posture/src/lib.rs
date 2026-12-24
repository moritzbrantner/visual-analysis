#![doc = include_str!("../README.md")]

mod analyzer;
pub mod geometry;
mod keypoint;
mod kinematics;
mod onnx;
mod pose;
mod skeleton;
pub mod surface;
#[cfg(test)]
mod test_support;

use video_analysis_core::DetectError;

pub use geometry::{LineSegment3, Point3, Vector3};

pub use analyzer::{PostureAnalyzer, PostureBackend, PostureLiftBackend, PostureOptions};
pub use keypoint::{Keypoint, Keypoint3d, KeypointSpace};
pub use kinematics::{
    bone_lengths, interpolate_missing_joints, joint_angle_3d_degrees, joint_angle_degrees,
    normalize_pose3d, smooth_pose_sequence,
};
pub use onnx::{
    pose_2d_options_from_bundle, preprocess_frame_for_model, validate_onnx_pose_bundle,
    OnnxPose2dEstimator, OnnxPose2dOptions, OnnxPose2dRunner, OnnxPoseBundleInfo,
    OnnxPoseLiftRunner, OnnxPoseLifter, OnnxPoseLifterOptions, UnavailablePose2dRunner,
    UnavailablePoseLiftRunner,
};
pub use pose::{Pose3dEstimate, PoseEstimate, PoseSequence, StickFigure3d};
pub use skeleton::{Skeleton, SkeletonEdge};

fn invalid_argument(message: impl Into<String>) -> DetectError {
    DetectError::InvalidArgument(message.into())
}
