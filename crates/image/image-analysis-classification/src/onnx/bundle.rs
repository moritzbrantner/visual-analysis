//! Validation of a classification model bundle and the options read from it.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use image_analysis_processing::{
    image_model_preprocessing_from_config, validate_image_model_preprocessing,
    ImageModelPreprocessing,
};
use model_runtime::ModelTask;
use video_analysis_core::{DetectError, Result};

use super::OnnxImageClassificationOptions;

#[derive(Debug, Clone, PartialEq)]
pub(super) struct OnnxClassificationBundleInfo {
    config_path: PathBuf,
    preprocessor_config_path: Option<PathBuf>,
    pub(super) model_path: PathBuf,
    pub(super) labels: BTreeMap<i64, String>,
}

pub(super) fn validate_onnx_classification_bundle(
    bundle: &model_runtime::ModelBundle,
) -> Result<OnnxClassificationBundleInfo> {
    if bundle.manifest.task != ModelTask::ImageClassification {
        return Err(DetectError::InvalidArgument(format!(
            "ONNX image classification bundle task must be image_classification, got {:?}",
            bundle.manifest.task
        )));
    }
    let config_path = required_bundle_file(bundle, "config.json")?;
    let preprocessor_config_path = bundle.file_path("preprocessor_config.json");
    let model_path = first_bundle_file_with_extension(bundle, "onnx").ok_or_else(|| {
        DetectError::InvalidArgument(
            "ONNX image classification bundle must contain an `.onnx` model file".to_string(),
        )
    })?;
    let config = read_json(&config_path)?;
    Ok(OnnxClassificationBundleInfo {
        config_path,
        preprocessor_config_path,
        model_path,
        labels: label_map_from_config(&config)?,
    })
}

/// Returns classification options from bundle.
pub fn classification_options_from_bundle(
    bundle: &model_runtime::ModelBundle,
) -> Result<OnnxImageClassificationOptions> {
    let info = validate_onnx_classification_bundle(bundle)?;
    let preprocessing = if let Some(path) = &info.preprocessor_config_path {
        image_model_preprocessing_from_config(&read_json(path)?)?
    } else {
        ImageModelPreprocessing::default()
    };
    validate_image_model_preprocessing(&preprocessing)?;
    Ok(OnnxImageClassificationOptions {
        preprocessing,
        score_threshold: 0.0,
        labels: info.labels,
        top_k: 5,
    })
}

fn required_bundle_file(bundle: &model_runtime::ModelBundle, remote_path: &str) -> Result<PathBuf> {
    bundle.file_path(remote_path).ok_or_else(|| {
        DetectError::InvalidArgument(format!(
            "model bundle `{}` is missing required file `{remote_path}`",
            bundle.manifest.name
        ))
    })
}

fn first_bundle_file_with_extension(
    bundle: &model_runtime::ModelBundle,
    extension: &str,
) -> Option<PathBuf> {
    bundle
        .manifest
        .files
        .values()
        .find(|file| {
            Path::new(&file.remote_path)
                .extension()
                .and_then(|value| value.to_str())
                == Some(extension)
        })
        .map(|file| bundle.root.join(&file.local_path))
}

fn read_json(path: &Path) -> Result<serde_json::Value> {
    let data = std::fs::read(path)?;
    serde_json::from_slice(&data).map_err(|err| {
        DetectError::Source(format!("failed to parse JSON `{}`: {err}", path.display()))
    })
}

fn label_map_from_config(config: &serde_json::Value) -> Result<BTreeMap<i64, String>> {
    let Some(id2label) = config
        .get("id2label")
        .and_then(serde_json::Value::as_object)
    else {
        return Ok(BTreeMap::new());
    };
    let mut labels = BTreeMap::new();
    for (key, value) in id2label {
        let id = key.parse::<i64>().map_err(|err| {
            DetectError::InvalidArgument(format!("invalid id2label key `{key}`: {err}"))
        })?;
        let label = value.as_str().ok_or_else(|| {
            DetectError::InvalidArgument(format!("id2label value for `{key}` must be a string"))
        })?;
        labels.insert(id, label.to_string());
    }
    Ok(labels)
}
