//! 2D pose estimation with an ONNX model.

use image_analysis_core::ImageView;
use image_analysis_processing::{
    preprocess_image_for_model, validate_image_model_preprocessing, ImageModelPreprocessing,
    ImageModelTensor,
};
use video_analysis_core::{DetectError, Result, VideoFrame};

use super::bundle::pose_2d_options_from_bundle;
#[cfg(feature = "onnx")]
use super::bundle::validate_onnx_pose_bundle;
#[cfg(feature = "onnx")]
use super::pose_2d_output::{
    decode_pose_2d_tensor, decode_yolov8_pose_tensor, pose_2d_output_tensor, pose_scores_output,
};
#[cfg(feature = "onnx")]
use super::runtime_onnx_error;
use super::validate_threshold;
use crate::analyzer::PostureBackend;
use crate::invalid_argument;
use crate::keypoint::KeypointSpace;
use crate::pose::PoseEstimate;
use crate::skeleton::Skeleton;

#[derive(Debug, Clone, PartialEq)]
/// Data type for ONNX pose2d options.
pub struct OnnxPose2dOptions {
    /// The preprocessing value.
    pub preprocessing: ImageModelPreprocessing,
    /// The skeleton value.
    pub skeleton: Skeleton,
    /// The output space value.
    pub output_space: KeypointSpace,
    /// The min pose score value.
    pub min_pose_score: f32,
    /// The min keypoint score value.
    pub min_keypoint_score: f32,
}

impl Default for OnnxPose2dOptions {
    fn default() -> Self {
        Self {
            preprocessing: ImageModelPreprocessing::default(),
            skeleton: Skeleton::coco_17(),
            output_space: KeypointSpace::Normalized,
            min_pose_score: 0.0,
            min_keypoint_score: 0.0,
        }
    }
}

/// Trait for ONNX pose2d runner implementations.
pub trait OnnxPose2dRunner {
    /// Runs pose 2d.
    fn run_pose_2d(&mut self, input: &ImageModelTensor) -> Result<Vec<PoseEstimate>>;
}

#[derive(Debug, Clone, Default)]
/// Data type for unavailable pose2d runner.
pub struct UnavailablePose2dRunner;

impl OnnxPose2dRunner for UnavailablePose2dRunner {
    fn run_pose_2d(&mut self, _input: &ImageModelTensor) -> Result<Vec<PoseEstimate>> {
        Err(DetectError::Source(
            "native ONNX 2D pose execution is unavailable; construct with a runner or enable an executor"
                .to_string(),
        ))
    }
}

#[cfg(feature = "onnx")]
impl OnnxPose2dRunner for runtime_onnx::OnnxSession {
    fn run_pose_2d(&mut self, input: &ImageModelTensor) -> Result<Vec<PoseEstimate>> {
        use runtime_onnx::{OnnxRunner, OnnxTensor, OnnxTensorValue};

        let metadata = self.metadata().map_err(runtime_onnx_error)?;
        let input_name = runtime_onnx::input_name(&metadata, 0)
            .map_err(runtime_onnx_error)?
            .to_string();
        let outputs = self
            .run(vec![runtime_onnx::OnnxNamedTensor {
                name: input_name,
                tensor: OnnxTensorValue::F32(
                    OnnxTensor::new(
                        vec![
                            1,
                            input.channels,
                            input.height as usize,
                            input.width as usize,
                        ],
                        input.values.clone(),
                    )
                    .map_err(runtime_onnx_error)?,
                ),
            }])
            .map_err(runtime_onnx_error)?;
        let pose_tensor = pose_2d_output_tensor(&outputs)?;
        let scores = pose_scores_output(&outputs).map(|tensor| tensor.values.as_slice());
        match decode_pose_2d_tensor(pose_tensor, None, scores) {
            Ok(poses) => Ok(poses),
            Err(generic_error) => decode_yolov8_pose_tensor(
                pose_tensor,
                &Skeleton::coco_17(),
                input.width,
                input.height,
            )
            .map_err(|_| generic_error),
        }
    }
}

#[derive(Debug, Clone)]
/// Data type for ONNX pose2d estimator.
pub struct OnnxPose2dEstimator<R = UnavailablePose2dRunner> {
    options: OnnxPose2dOptions,
    runner: R,
}

#[cfg(not(feature = "onnx"))]
impl OnnxPose2dEstimator<UnavailablePose2dRunner> {
    /// Builds this value from bundle.
    pub fn from_bundle(bundle: model_runtime::ModelBundle) -> Result<Self> {
        Ok(Self {
            options: pose_2d_options_from_bundle(&bundle)?,
            runner: UnavailablePose2dRunner,
        })
    }
}

#[cfg(feature = "onnx")]
impl OnnxPose2dEstimator<runtime_onnx::OnnxSession> {
    /// Builds this value from bundle.
    pub fn from_bundle(bundle: model_runtime::ModelBundle) -> Result<Self> {
        let info = validate_onnx_pose_bundle(&bundle, model_runtime::ModelTask::PoseEstimation2d)?;
        Ok(Self {
            options: pose_2d_options_from_bundle(&bundle)?,
            runner: runtime_onnx::OnnxSession::from_file(info.model_path)
                .map_err(runtime_onnx_error)?,
        })
    }
}

impl<R: OnnxPose2dRunner> OnnxPose2dEstimator<R> {
    /// Builds this value from runner.
    pub fn from_runner(bundle: model_runtime::ModelBundle, runner: R) -> Result<Self> {
        Ok(Self {
            options: pose_2d_options_from_bundle(&bundle)?,
            runner,
        })
    }

    /// Returns this value with options.
    pub fn with_options(options: OnnxPose2dOptions, runner: R) -> Result<Self> {
        validate_image_model_preprocessing(&options.preprocessing)?;
        validate_threshold(options.min_pose_score)?;
        validate_threshold(options.min_keypoint_score)?;
        Ok(Self { options, runner })
    }

    /// Returns options.
    pub fn options(&self) -> &OnnxPose2dOptions {
        &self.options
    }

    /// Predicts poses from a video frame.
    pub fn predict_frame(&mut self, frame: &VideoFrame<'_>) -> Result<Vec<PoseEstimate>> {
        let input = preprocess_frame_for_model(frame, &self.options.preprocessing)?;
        let mut poses = self.runner.run_pose_2d(&input)?;
        validate_and_apply_pose_skeleton(&mut poses, &self.options.skeleton)?;
        poses.retain(|pose| pose.score.unwrap_or(1.0) >= self.options.min_pose_score);
        for pose in &mut poses {
            pose.keypoints.retain(|keypoint| {
                keypoint.score.unwrap_or(1.0) >= self.options.min_keypoint_score
            });
        }
        Ok(poses)
    }
}

impl<R: OnnxPose2dRunner> PostureBackend for OnnxPose2dEstimator<R> {
    fn estimate_frame(&mut self, frame: &VideoFrame<'_>) -> Result<Vec<PoseEstimate>> {
        self.predict_frame(frame)
    }
}

fn validate_and_apply_pose_skeleton(poses: &mut [PoseEstimate], skeleton: &Skeleton) -> Result<()> {
    for pose in poses {
        if pose.keypoints.len() != skeleton.keypoints.len() {
            return Err(invalid_argument(format!(
                "ONNX pose output joint count {} does not match skeleton joint count {}",
                pose.keypoints.len(),
                skeleton.keypoints.len()
            )));
        }
        for (keypoint, name) in pose.keypoints.iter_mut().zip(&skeleton.keypoints) {
            keypoint.name = name.clone();
        }
    }
    Ok(())
}

/// Returns preprocess frame.
pub fn preprocess_frame_for_model(
    frame: &VideoFrame<'_>,
    options: &ImageModelPreprocessing,
) -> Result<ImageModelTensor> {
    let image = ImageView::from_video_frame(frame)?;
    preprocess_image_for_model(&image, options)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keypoint::Keypoint;
    use crate::test_support::frame;

    #[test]
    fn pose_estimator_validates_and_applies_skeleton() {
        struct Backend;

        impl OnnxPose2dRunner for Backend {
            fn run_pose_2d(&mut self, _input: &ImageModelTensor) -> Result<Vec<PoseEstimate>> {
                Ok(vec![PoseEstimate::new([
                    Keypoint::new("a", 0.1, 0.2)?.score(0.9)?,
                    Keypoint::new("b", 0.3, 0.4)?.score(0.8)?,
                ])?])
            }
        }

        let options = OnnxPose2dOptions {
            preprocessing: ImageModelPreprocessing {
                input_width: 100,
                input_height: 100,
                ..ImageModelPreprocessing::default()
            },
            skeleton: Skeleton::new(["hip", "knee"]),
            ..OnnxPose2dOptions::default()
        };
        let owned = frame();
        let mut estimator = OnnxPose2dEstimator::with_options(options, Backend).unwrap();
        let poses = estimator.predict_frame(&owned.as_frame()).unwrap();
        assert_eq!(poses[0].keypoints[0].name, "hip");
        assert_eq!(poses[0].keypoints[1].name, "knee");
    }

    #[test]
    fn pose_estimator_applies_pose_and_keypoint_thresholds_after_validation() {
        struct Backend;

        impl OnnxPose2dRunner for Backend {
            fn run_pose_2d(&mut self, _input: &ImageModelTensor) -> Result<Vec<PoseEstimate>> {
                Ok(vec![
                    PoseEstimate::new([
                        Keypoint::new("a", 0.1, 0.2)?.score(0.9)?,
                        Keypoint::new("b", 0.3, 0.4)?.score(0.9)?,
                    ])?
                    .score(0.4)?,
                    PoseEstimate::new([
                        Keypoint::new("a", 0.1, 0.2)?.score(0.2)?,
                        Keypoint::new("b", 0.3, 0.4)?.score(0.8)?,
                    ])?
                    .score(0.9)?,
                ])
            }
        }

        let options = OnnxPose2dOptions {
            skeleton: Skeleton::new(["hip", "knee"]),
            min_pose_score: 0.5,
            min_keypoint_score: 0.5,
            ..OnnxPose2dOptions::default()
        };
        let owned = frame();
        let mut estimator = OnnxPose2dEstimator::with_options(options, Backend).unwrap();
        let poses = estimator.predict_frame(&owned.as_frame()).unwrap();
        assert_eq!(poses.len(), 1);
        assert_eq!(poses[0].keypoints.len(), 1);
        assert_eq!(poses[0].keypoints[0].name, "knee");
    }
}
