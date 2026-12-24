//! ONNX pose estimator and pose lifter.

mod bundle;
mod lifter;
mod pose_2d;
#[cfg(any(feature = "onnx", test))]
mod pose_2d_output;

use video_analysis_core::{DetectError, Result};

#[cfg(any(feature = "onnx", test))]
use crate::invalid_argument;

pub use bundle::{pose_2d_options_from_bundle, validate_onnx_pose_bundle, OnnxPoseBundleInfo};

pub use pose_2d::{
    preprocess_frame_for_model, OnnxPose2dEstimator, OnnxPose2dOptions, OnnxPose2dRunner,
    UnavailablePose2dRunner,
};

pub use lifter::{
    OnnxPoseLiftRunner, OnnxPoseLifter, OnnxPoseLifterOptions, UnavailablePoseLiftRunner,
};

fn validate_threshold(value: f32) -> Result<()> {
    if !value.is_finite() || !(0.0..=1.0).contains(&value) {
        return Err(DetectError::InvalidArgument(
            "ONNX score threshold must be finite and in the range 0..=1".to_string(),
        ));
    }
    Ok(())
}

#[cfg(any(feature = "onnx", test))]
fn runtime_onnx_error(error: runtime_onnx::OnnxRuntimeError) -> DetectError {
    match error {
        runtime_onnx::OnnxRuntimeError::InvalidArgument(message)
        | runtime_onnx::OnnxRuntimeError::InvalidTensorShape(message) => invalid_argument(message),
        runtime_onnx::OnnxRuntimeError::Io(error) => DetectError::Io(error),
        other => DetectError::Source(other.to_string()),
    }
}
