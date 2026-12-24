//! Lifts 2D poses to 3D with an ONNX model.

use video_analysis_core::{DetectError, Result};

use super::bundle::validate_onnx_pose_bundle;
#[cfg(any(feature = "onnx", test))]
use super::runtime_onnx_error;
use super::validate_threshold;
use crate::analyzer::PostureLiftBackend;
#[cfg(any(feature = "onnx", test))]
use crate::geometry::Point3;
#[cfg(any(feature = "onnx", test))]
use crate::invalid_argument;
#[cfg(any(feature = "onnx", test))]
use crate::keypoint::Keypoint3d;
use crate::pose::{Pose3dEstimate, PoseEstimate, PoseSequence};

#[derive(Debug, Clone, PartialEq)]
/// Data type for ONNX pose lifter options.
pub struct OnnxPoseLifterOptions {
    /// The min pose score value.
    pub min_pose_score: f32,
}

impl Default for OnnxPoseLifterOptions {
    fn default() -> Self {
        Self {
            min_pose_score: 0.0,
        }
    }
}

#[derive(Debug, Clone, Default)]
/// Data type for unavailable pose lift runner.
pub struct UnavailablePoseLiftRunner;

/// Trait for ONNX pose lift runner implementations.
pub trait OnnxPoseLiftRunner {
    /// Runs pose lift.
    fn run_pose_lift(
        &mut self,
        sequence: &PoseSequence<PoseEstimate>,
    ) -> Result<PoseSequence<Pose3dEstimate>>;
}

impl OnnxPoseLiftRunner for UnavailablePoseLiftRunner {
    fn run_pose_lift(
        &mut self,
        _sequence: &PoseSequence<PoseEstimate>,
    ) -> Result<PoseSequence<Pose3dEstimate>> {
        Err(DetectError::Source(
            "native ONNX pose lifting execution is unavailable; construct with a runner or enable an executor"
                .to_string(),
        ))
    }
}

#[cfg(feature = "onnx")]
impl OnnxPoseLiftRunner for runtime_onnx::OnnxSession {
    fn run_pose_lift(
        &mut self,
        sequence: &PoseSequence<PoseEstimate>,
    ) -> Result<PoseSequence<Pose3dEstimate>> {
        use runtime_onnx::{OnnxRunner, OnnxTensorValue};

        let input = pose_lift_input_tensor(sequence)?;
        let metadata = self.metadata().map_err(runtime_onnx_error)?;
        let input_name = runtime_onnx::input_name(&metadata, 0)
            .map_err(runtime_onnx_error)?
            .to_string();
        let outputs = self
            .run(vec![runtime_onnx::OnnxNamedTensor {
                name: input_name,
                tensor: OnnxTensorValue::F32(input),
            }])
            .map_err(runtime_onnx_error)?;
        let output = pose_lift_output_tensor(&outputs)?;
        decode_pose_lift_tensor(output, sequence)
    }
}

#[derive(Debug, Clone)]
/// Data type for ONNX pose lifter.
pub struct OnnxPoseLifter<R = UnavailablePoseLiftRunner> {
    options: OnnxPoseLifterOptions,
    runner: R,
}

#[cfg(not(feature = "onnx"))]
impl OnnxPoseLifter<UnavailablePoseLiftRunner> {
    /// Builds this value from bundle.
    pub fn from_bundle(bundle: model_runtime::ModelBundle) -> Result<Self> {
        validate_onnx_pose_bundle(&bundle, model_runtime::ModelTask::PoseLifting3d)?;
        Ok(Self {
            options: OnnxPoseLifterOptions::default(),
            runner: UnavailablePoseLiftRunner,
        })
    }
}

#[cfg(feature = "onnx")]
impl OnnxPoseLifter<runtime_onnx::OnnxSession> {
    /// Builds this value from bundle.
    pub fn from_bundle(bundle: model_runtime::ModelBundle) -> Result<Self> {
        let info = validate_onnx_pose_bundle(&bundle, model_runtime::ModelTask::PoseLifting3d)?;
        Ok(Self {
            options: OnnxPoseLifterOptions::default(),
            runner: runtime_onnx::OnnxSession::from_file(info.model_path)
                .map_err(runtime_onnx_error)?,
        })
    }
}

impl<R: OnnxPoseLiftRunner> OnnxPoseLifter<R> {
    /// Builds this value from runner.
    pub fn from_runner(bundle: model_runtime::ModelBundle, runner: R) -> Result<Self> {
        validate_onnx_pose_bundle(&bundle, model_runtime::ModelTask::PoseLifting3d)?;
        Ok(Self {
            options: OnnxPoseLifterOptions::default(),
            runner,
        })
    }

    /// Returns this value with options.
    pub fn with_options(options: OnnxPoseLifterOptions, runner: R) -> Result<Self> {
        validate_threshold(options.min_pose_score)?;
        Ok(Self { options, runner })
    }
}

impl<R: OnnxPoseLiftRunner> PostureLiftBackend for OnnxPoseLifter<R> {
    fn lift_sequence(
        &mut self,
        sequence: &PoseSequence<PoseEstimate>,
    ) -> Result<PoseSequence<Pose3dEstimate>> {
        let mut lifted = self.runner.run_pose_lift(sequence)?;
        lifted
            .frames
            .retain(|pose| pose.score.unwrap_or(1.0) >= self.options.min_pose_score);
        Ok(lifted)
    }
}

#[cfg(feature = "onnx")]
fn pose_lift_input_tensor(
    sequence: &PoseSequence<PoseEstimate>,
) -> Result<runtime_onnx::OnnxF32Tensor> {
    let first = sequence
        .frames
        .first()
        .ok_or_else(|| invalid_argument("ONNX pose lifter requires a non-empty sequence"))?;
    let joint_count = first.keypoints.len();
    if joint_count == 0 {
        return Err(invalid_argument(
            "ONNX pose lifter requires at least one keypoint",
        ));
    }
    let mut values = Vec::with_capacity(sequence.frames.len() * joint_count * 3);
    for pose in &sequence.frames {
        if pose.keypoints.len() != joint_count {
            return Err(invalid_argument(
                "ONNX pose lifter input poses must have the same joint count",
            ));
        }
        for keypoint in &pose.keypoints {
            values.push(keypoint.x);
            values.push(keypoint.y);
            values.push(keypoint.score.unwrap_or(1.0));
        }
    }
    runtime_onnx::OnnxF32Tensor::new(vec![sequence.frames.len(), joint_count, 3], values)
        .map_err(runtime_onnx_error)
}

#[cfg(any(feature = "onnx", test))]
fn decode_pose_lift_tensor(
    tensor: &runtime_onnx::OnnxF32Tensor,
    source: &PoseSequence<PoseEstimate>,
) -> Result<PoseSequence<Pose3dEstimate>> {
    let (frame_count, joint_count) = match tensor.shape.as_slice() {
        [frames, joints, 3] => (*frames, *joints),
        [1, frames, joints, 3] => (*frames, *joints),
        [batch, _, _, 3] => {
            return Err(invalid_argument(format!(
                "ONNX pose lift output batch size must be 1, got {batch}"
            )))
        }
        shape => {
            return Err(invalid_argument(format!(
                "unsupported ONNX pose lift output shape `{shape:?}`"
            )))
        }
    };
    if frame_count != source.frames.len() {
        return Err(invalid_argument(format!(
            "ONNX pose lift output frame count {frame_count} does not match input frame count {}",
            source.frames.len()
        )));
    }
    let expected = frame_count
        .checked_mul(joint_count)
        .and_then(|value| value.checked_mul(3))
        .ok_or_else(|| invalid_argument("ONNX pose lift output shape is too large"))?;
    if tensor.values.len() != expected {
        return Err(invalid_argument(
            "ONNX pose lift output values do not match shape",
        ));
    }
    let mut frames = Vec::with_capacity(frame_count);
    for (frame_index, source_pose) in source.frames[..frame_count].iter().enumerate() {
        if source_pose.keypoints.len() != joint_count {
            return Err(invalid_argument(format!(
                "ONNX pose lift output joint count {joint_count} does not match input joint count {}",
                source_pose.keypoints.len()
            )));
        }
        let mut keypoints = Vec::with_capacity(joint_count);
        // The length check above guarantees exactly joint_count keypoints.
        for (joint_index, source_keypoint) in source_pose.keypoints.iter().enumerate() {
            let start = (frame_index * joint_count + joint_index) * 3;
            keypoints.push(Keypoint3d::new(
                source_keypoint.name.clone(),
                Point3::new(
                    tensor.values[start],
                    tensor.values[start + 1],
                    tensor.values[start + 2],
                ),
            )?);
        }
        let mut pose = Pose3dEstimate::new(keypoints)?;
        pose.id = source_pose.id.clone();
        pose.label = source_pose.label.clone();
        pose.score = source_pose.score;
        pose.attributes = source_pose.attributes.clone();
        frames.push(pose);
    }
    Ok(PoseSequence::new(frames))
}

#[cfg(any(feature = "onnx", test))]
fn pose_lift_output_tensor(
    outputs: &[runtime_onnx::OnnxNamedTensor],
) -> Result<&runtime_onnx::OnnxF32Tensor> {
    runtime_onnx::f32_output_by_preferred_name_or_index(
        outputs,
        &["keypoints", "poses", "output"],
        0,
    )
    .map_err(runtime_onnx_error)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Point3;
    use crate::keypoint::Keypoint;
    use crate::test_support::f32_tensor;

    #[test]
    fn decodes_pose_lift_tensor_and_preserves_source_metadata() {
        let source_pose = PoseEstimate::new([
            Keypoint::new("hip", 0.1, 0.2).unwrap().score(0.9).unwrap(),
            Keypoint::new("knee", 0.3, 0.4).unwrap().score(0.8).unwrap(),
        ])
        .unwrap()
        .id("pose-1")
        .label("person")
        .attribute("timestamp", "00:00:01");
        let source = PoseSequence::new([source_pose]);
        let tensor = f32_tensor(vec![1, 2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let lifted = decode_pose_lift_tensor(&tensor, &source).unwrap();
        assert_eq!(lifted.frames[0].id.as_deref(), Some("pose-1"));
        assert_eq!(lifted.frames[0].label.as_deref(), Some("person"));
        assert_eq!(lifted.frames[0].attributes["timestamp"], "00:00:01");
        assert_eq!(
            lifted.frames[0].keypoint("knee").unwrap().position,
            Point3::new(4.0, 5.0, 6.0)
        );
    }

    #[test]
    fn decodes_pose_lift_batched_tensor_layout() {
        let source = PoseSequence::new([PoseEstimate::new([
            Keypoint::new("hip", 0.1, 0.2).unwrap(),
            Keypoint::new("knee", 0.3, 0.4).unwrap(),
        ])
        .unwrap()]);
        let tensor = f32_tensor(vec![1, 1, 2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let lifted = decode_pose_lift_tensor(&tensor, &source).unwrap();
        assert_eq!(
            lifted.frames[0].keypoint("knee").unwrap().position,
            Point3::new(4.0, 5.0, 6.0)
        );
    }

    #[test]
    fn pose_lift_output_selection_prefers_named_output() {
        let outputs = vec![
            runtime_onnx::OnnxNamedTensor {
                name: "aux".to_string(),
                tensor: runtime_onnx::OnnxTensorValue::F32(
                    runtime_onnx::OnnxF32Tensor::new(vec![1], vec![0.0]).unwrap(),
                ),
            },
            runtime_onnx::OnnxNamedTensor {
                name: "output_poses".to_string(),
                tensor: runtime_onnx::OnnxTensorValue::F32(f32_tensor(
                    vec![1, 1, 3],
                    vec![1.0, 2.0, 3.0],
                )),
            },
        ];
        assert_eq!(
            pose_lift_output_tensor(&outputs).unwrap().shape,
            vec![1, 1, 3]
        );
    }

    #[test]
    fn pose_lift_tensor_rejects_unsupported_shape() {
        let source = PoseSequence::new([PoseEstimate::new([
            Keypoint::new("hip", 0.1, 0.2).unwrap()
        ])
        .unwrap()]);
        let tensor = f32_tensor(vec![1, 3], vec![0.0; 3]);
        assert!(decode_pose_lift_tensor(&tensor, &source).is_err());
    }

    #[test]
    fn pose_lift_tensor_rejects_batch_larger_than_one() {
        let source = PoseSequence::new([PoseEstimate::new([
            Keypoint::new("hip", 0.1, 0.2).unwrap()
        ])
        .unwrap()]);
        let tensor = f32_tensor(vec![2, 1, 1, 3], vec![0.0; 6]);
        let err = decode_pose_lift_tensor(&tensor, &source).unwrap_err();
        assert!(err.to_string().contains("batch size"));
    }
}
