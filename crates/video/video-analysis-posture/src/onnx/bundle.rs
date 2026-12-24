//! Validation of a pose model bundle and the options read from it.

use std::path::{Path, PathBuf};

use image_analysis_processing::{
    image_model_preprocessing_from_config, validate_image_model_preprocessing,
    ImageModelPreprocessing,
};
use video_analysis_core::{DetectError, Result};

use super::pose_2d::OnnxPose2dOptions;
use crate::keypoint::KeypointSpace;
use crate::skeleton::Skeleton;

#[derive(Debug, Clone, PartialEq)]
/// Data type for ONNX pose bundle info.
pub struct OnnxPoseBundleInfo {
    /// The config path value.
    pub config_path: PathBuf,
    /// The preprocessor config path value.
    pub preprocessor_config_path: Option<PathBuf>,
    /// The model path value.
    pub model_path: PathBuf,
}

/// Validates ONNX pose bundle.
pub fn validate_onnx_pose_bundle(
    bundle: &model_runtime::ModelBundle,
    task: model_runtime::ModelTask,
) -> Result<OnnxPoseBundleInfo> {
    if bundle.manifest.task != task {
        return Err(DetectError::InvalidArgument(format!(
            "ONNX pose bundle {} task must be {:?}, got {:?}",
            bundle_descriptor(bundle),
            task,
            bundle.manifest.task
        )));
    }
    let config_path = required_bundle_file(bundle, "config.json")?;
    let preprocessor_config_path = bundle.file_path("preprocessor_config.json");
    let onnx_files = bundle_files_with_extension(bundle, "onnx");
    let model_path = match onnx_files.as_slice() {
        [path] => path.clone(),
        [] => {
            return Err(DetectError::InvalidArgument(format!(
                "ONNX pose bundle {} must contain exactly one `.onnx` model file selected by extension, found 0",
                bundle_descriptor(bundle)
            )))
        }
        files => {
            return Err(DetectError::InvalidArgument(format!(
                "ONNX pose bundle {} must contain exactly one `.onnx` model file selected by extension, found {}",
                bundle_descriptor(bundle),
                files.len()
            )))
        }
    };
    Ok(OnnxPoseBundleInfo {
        config_path,
        preprocessor_config_path,
        model_path,
    })
}

/// Returns pose 2d options from bundle.
pub fn pose_2d_options_from_bundle(
    bundle: &model_runtime::ModelBundle,
) -> Result<OnnxPose2dOptions> {
    let info = validate_onnx_pose_bundle(bundle, model_runtime::ModelTask::PoseEstimation2d)?;
    let config = read_json(&info.config_path)?;
    let preprocessing = if let Some(path) = &info.preprocessor_config_path {
        image_model_preprocessing_from_config(&read_json(path)?)?
    } else {
        ImageModelPreprocessing::default()
    };
    validate_image_model_preprocessing(&preprocessing)?;
    Ok(OnnxPose2dOptions {
        preprocessing,
        skeleton: skeleton_from_config(&config),
        output_space: KeypointSpace::Normalized,
        min_pose_score: 0.0,
        min_keypoint_score: 0.0,
    })
}

fn skeleton_from_config(config: &serde_json::Value) -> Skeleton {
    if let Some(names) = config
        .get("video_analysis")
        .and_then(|value| value.get("keypoint_names"))
        .or_else(|| config.get("keypoint_names"))
        .and_then(serde_json::Value::as_array)
    {
        let keypoints = names
            .iter()
            .filter_map(serde_json::Value::as_str)
            .map(str::to_string)
            .collect::<Vec<_>>();
        if !keypoints.is_empty() {
            return Skeleton::new(keypoints);
        }
    }
    if let Some(id2label) = config
        .get("id2label")
        .and_then(serde_json::Value::as_object)
    {
        let mut labels = id2label
            .iter()
            .filter_map(|(key, value)| {
                let index = key.parse::<usize>().ok()?;
                let label = value.as_str()?;
                Some((index, label.to_string()))
            })
            .collect::<Vec<_>>();
        labels.sort_by_key(|(index, _)| *index);
        let keypoints = labels
            .into_iter()
            .map(|(_, label)| label)
            .collect::<Vec<_>>();
        if !keypoints.is_empty() {
            return Skeleton::new(keypoints);
        }
    }
    Skeleton::coco_17()
}

fn required_bundle_file(bundle: &model_runtime::ModelBundle, remote_path: &str) -> Result<PathBuf> {
    bundle.file_path(remote_path).ok_or_else(|| {
        DetectError::InvalidArgument(format!(
            "model bundle {} is missing required file `{remote_path}`",
            bundle_descriptor(bundle)
        ))
    })
}

fn bundle_descriptor(bundle: &model_runtime::ModelBundle) -> String {
    format!(
        "`{}` (task {:?})",
        bundle.manifest.name, bundle.manifest.task
    )
}

fn bundle_files_with_extension(
    bundle: &model_runtime::ModelBundle,
    extension: &str,
) -> Vec<PathBuf> {
    bundle
        .manifest
        .files
        .values()
        .filter(|file| {
            Path::new(&file.remote_path)
                .extension()
                .and_then(|value| value.to_str())
                == Some(extension)
        })
        .map(|file| bundle.root.join(&file.local_path))
        .collect()
}

fn read_json(path: &Path) -> Result<serde_json::Value> {
    let data = std::fs::read(path)?;
    serde_json::from_slice(&data).map_err(|err| {
        DetectError::Source(format!("failed to parse JSON `{}`: {err}", path.display()))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skeleton_from_config_reads_numeric_id2label() {
        let config = serde_json::json!({
            "id2label": {
                "2": "right_eye",
                "0": "nose",
                "1": "left_eye"
            }
        });

        let skeleton = skeleton_from_config(&config);

        assert_eq!(skeleton.keypoints, vec!["nose", "left_eye", "right_eye"]);
    }
}
