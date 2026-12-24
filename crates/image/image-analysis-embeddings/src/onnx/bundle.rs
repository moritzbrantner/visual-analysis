//! Validation of an embedding model bundle and the options read from it.

use std::path::{Path, PathBuf};

use image_analysis_processing::{
    image_model_preprocessing_from_config, validate_image_model_preprocessing,
    ImageModelPreprocessing,
};
use model_runtime::ModelTask;
use video_analysis_core::{DetectError, Result};

use super::{OnnxFaceEmbeddingOptions, OnnxImageEmbeddingOptions};

#[derive(Debug, Clone, PartialEq)]
pub(super) struct OnnxEmbeddingBundleInfo {
    config_path: Option<PathBuf>,
    preprocessor_config_path: Option<PathBuf>,
    pub(super) model_path: PathBuf,
}

/// Returns image embedding options from a model-runtime bundle.
pub fn image_embedding_options_from_bundle(
    bundle: &model_runtime::ModelBundle,
) -> Result<OnnxImageEmbeddingOptions> {
    let info = validate_onnx_embedding_bundle(bundle, EmbeddingBundleKind::Image)?;
    let config = read_optional_json(info.config_path.as_deref())?;
    let preprocessing = preprocessing_from_bundle(
        info.preprocessor_config_path.as_deref(),
        OnnxImageEmbeddingOptions::default().preprocessing,
    )?;
    Ok(OnnxImageEmbeddingOptions {
        preprocessing,
        expected_vector_size: config.as_ref().and_then(embedding_size_from_config),
        normalize: true,
    })
}

/// Returns face embedding options from a model-runtime bundle.
pub fn face_embedding_options_from_bundle(
    bundle: &model_runtime::ModelBundle,
) -> Result<OnnxFaceEmbeddingOptions> {
    let info = validate_onnx_embedding_bundle(bundle, EmbeddingBundleKind::Face)?;
    let config = read_optional_json(info.config_path.as_deref())?;
    let preprocessing = preprocessing_from_bundle(
        info.preprocessor_config_path.as_deref(),
        OnnxFaceEmbeddingOptions::default().preprocessing,
    )?;
    Ok(OnnxFaceEmbeddingOptions {
        preprocessing,
        expected_vector_size: config.as_ref().and_then(embedding_size_from_config),
        normalize: true,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum EmbeddingBundleKind {
    Image,
    Face,
}

pub(super) fn validate_onnx_embedding_bundle(
    bundle: &model_runtime::ModelBundle,
    kind: EmbeddingBundleKind,
) -> Result<OnnxEmbeddingBundleInfo> {
    match (kind, &bundle.manifest.task) {
        (EmbeddingBundleKind::Image, ModelTask::ImageEmbedding) => {}
        (EmbeddingBundleKind::Face, ModelTask::FaceEmbedding) => {}
        (EmbeddingBundleKind::Face, ModelTask::Custom(task)) if task == "face_embedding" => {}
        (EmbeddingBundleKind::Image, task) => {
            return Err(DetectError::InvalidArgument(format!(
                "ONNX image embedding bundle {} task must be image_embedding, got {:?}",
                bundle_descriptor(bundle),
                task
            )))
        }
        (EmbeddingBundleKind::Face, task) => {
            return Err(DetectError::InvalidArgument(format!(
                "ONNX face embedding bundle {} task must be face_embedding, got {:?}",
                bundle_descriptor(bundle),
                task
            )))
        }
    }
    let onnx_files = bundle_files_with_extension(bundle, "onnx");
    let model_path = match onnx_files.as_slice() {
        [path] => path.clone(),
        [] => {
            return Err(DetectError::InvalidArgument(format!(
                "ONNX embedding bundle {} must contain exactly one `.onnx` model file selected by extension, found 0",
                bundle_descriptor(bundle)
            )))
        }
        files => {
            return Err(DetectError::InvalidArgument(format!(
                "ONNX embedding bundle {} must contain exactly one `.onnx` model file selected by extension, found {}",
                bundle_descriptor(bundle),
                files.len()
            )))
        }
    };
    Ok(OnnxEmbeddingBundleInfo {
        config_path: bundle.file_path("config.json"),
        preprocessor_config_path: bundle.file_path("preprocessor_config.json"),
        model_path,
    })
}

fn bundle_descriptor(bundle: &model_runtime::ModelBundle) -> String {
    format!(
        "`{}` (task {:?})",
        bundle.manifest.name, bundle.manifest.task
    )
}

fn preprocessing_from_bundle(
    path: Option<&Path>,
    default: ImageModelPreprocessing,
) -> Result<ImageModelPreprocessing> {
    let preprocessing = if let Some(path) = path {
        image_model_preprocessing_from_config(&read_json(path)?)?
    } else {
        default
    };
    validate_image_model_preprocessing(&preprocessing)?;
    Ok(preprocessing)
}

fn embedding_size_from_config(config: &serde_json::Value) -> Option<usize> {
    ["projection_dim", "hidden_size", "embedding_size"]
        .iter()
        .find_map(|key| {
            config
                .get(*key)
                .and_then(serde_json::Value::as_u64)
                .and_then(|value| usize::try_from(value).ok())
                .filter(|value| *value > 0)
        })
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

fn read_optional_json(path: Option<&Path>) -> Result<Option<serde_json::Value>> {
    path.map(read_json).transpose()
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
    use std::collections::BTreeMap;

    use image_analysis_processing::ChannelOrder;
    use model_runtime::{ModelBundle, ModelBundleFile, ModelBundleManifest};

    fn test_bundle(
        task: ModelTask,
        files: &[(&str, &str, &str)],
    ) -> (tempfile::TempDir, ModelBundle) {
        let temp = tempfile::tempdir().unwrap();
        let mut manifest_files = BTreeMap::new();
        for (remote_path, local_path, contents) in files {
            let path = temp.path().join(local_path);
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).unwrap();
            }
            std::fs::write(&path, contents).unwrap();
            manifest_files.insert(
                (*remote_path).to_string(),
                ModelBundleFile {
                    remote_path: (*remote_path).to_string(),
                    local_path: (*local_path).to_string(),
                    size_bytes: contents.len() as u64,
                },
            );
        }
        let bundle = ModelBundle {
            root: temp.path().to_path_buf(),
            manifest: ModelBundleManifest {
                schema_version: 1,
                name: "test".to_string(),
                repo_id: "owner/model".to_string(),
                revision: "main".to_string(),
                task,
                files: manifest_files,
            },
        };
        (temp, bundle)
    }

    #[test]
    fn image_embedding_bundle_reads_config_and_preprocessing() {
        let (_temp, bundle) = test_bundle(
            ModelTask::ImageEmbedding,
            &[
                ("onnx/model.onnx", "onnx/model.onnx", "model"),
                ("config.json", "config.json", r#"{"projection_dim": 512}"#),
                (
                    "preprocessor_config.json",
                    "preprocessor_config.json",
                    r#"{"size":{"width":128,"height":96},"rescale_factor":0.5,"image_mean":[0.1,0.2,0.3],"image_std":[1.0,2.0,3.0],"channel_order":"bgr"}"#,
                ),
            ],
        );
        let options = image_embedding_options_from_bundle(&bundle).unwrap();
        assert_eq!(options.expected_vector_size, Some(512));
        assert_eq!(options.preprocessing.input_width, 128);
        assert_eq!(options.preprocessing.input_height, 96);
        assert_eq!(options.preprocessing.channel_order, ChannelOrder::Bgr);
        assert!(options.normalize);
    }

    #[test]
    fn face_embedding_bundle_accepts_custom_task_and_hidden_size() {
        let (_temp, bundle) = test_bundle(
            ModelTask::Custom("face_embedding".to_string()),
            &[
                ("model.onnx", "model.onnx", "model"),
                ("config.json", "config.json", r#"{"hidden_size": 128}"#),
            ],
        );
        let options = face_embedding_options_from_bundle(&bundle).unwrap();
        assert_eq!(options.expected_vector_size, Some(128));
    }

    #[test]
    fn embedding_bundle_rejects_missing_onnx_and_invalid_task() {
        let (_temp, missing) = test_bundle(
            ModelTask::ImageEmbedding,
            &[("config.json", "config.json", "{}")],
        );
        let err = image_embedding_options_from_bundle(&missing).unwrap_err();
        let message = err.to_string();
        assert!(message.contains("test"));
        assert!(message.contains("ImageEmbedding"));
        assert!(message.contains("found 0"));

        let (_temp, invalid) = test_bundle(
            ModelTask::FaceDetection,
            &[("model.onnx", "model.onnx", "model")],
        );
        let err = image_embedding_options_from_bundle(&invalid).unwrap_err();
        assert!(err.to_string().contains("test"));
    }

    #[test]
    fn embedding_bundle_rejects_multiple_onnx_files_with_count() {
        let (_temp, bundle) = test_bundle(
            ModelTask::ImageEmbedding,
            &[
                ("model-a.onnx", "model-a.onnx", "a"),
                ("model-b.onnx", "model-b.onnx", "b"),
            ],
        );
        let err = image_embedding_options_from_bundle(&bundle).unwrap_err();
        let message = err.to_string();
        assert!(message.contains("found 2"));
        assert!(message.contains("selected by extension"));
    }
}
