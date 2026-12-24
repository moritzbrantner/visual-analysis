//! Validation of a captioning model bundle and the options read from it.

use std::path::{Path, PathBuf};

use image_analysis_processing::{
    image_model_preprocessing_from_config, validate_image_model_preprocessing,
};
use model_runtime::ModelTask;
use video_analysis_core::{DetectError, Result};

use super::{validate_captioning_max_tokens, OnnxImageCaptioningOptions};

#[derive(Debug, Clone, PartialEq)]
pub(super) struct OnnxCaptioningBundleInfo {
    pub(super) config_path: PathBuf,
    pub(super) preprocessor_config_path: Option<PathBuf>,
    pub(super) tokenizer_config_path: Option<PathBuf>,
    pub(super) tokenizer_path: PathBuf,
    pub(super) encoder_path: PathBuf,
    pub(super) decoder_path: PathBuf,
}

pub(super) fn validate_onnx_captioning_bundle(
    bundle: &model_runtime::ModelBundle,
) -> Result<OnnxCaptioningBundleInfo> {
    match &bundle.manifest.task {
        ModelTask::Custom(task) if task == "image_captioning" => {}
        task => {
            return Err(DetectError::InvalidArgument(format!(
                "ONNX image captioning bundle {} task must be image_captioning, got {:?}",
                bundle_descriptor(bundle),
                task
            )))
        }
    }
    let config_path = required_bundle_file(bundle, "config.json")?;
    let preprocessor_config_path = bundle.file_path("preprocessor_config.json");
    let tokenizer_config_path = bundle.file_path("tokenizer_config.json");
    let tokenizer_path = required_bundle_file(bundle, "tokenizer.json")?;
    let encoder_path = bundle
        .manifest
        .files
        .values()
        .find(|file| file.remote_path.ends_with(".onnx") && file.remote_path.contains("encoder"))
        .map(|file| bundle.root.join(&file.local_path))
        .ok_or_else(|| {
            DetectError::InvalidArgument(format!(
                "ONNX image captioning bundle {} must contain an encoder `.onnx` model selected by remote path containing `encoder`",
                bundle_descriptor(bundle)
            ))
        })?;
    let decoder_path = bundle
        .manifest
        .files
        .values()
        .find(|file| file.remote_path.ends_with(".onnx") && file.remote_path.contains("decoder"))
        .map(|file| bundle.root.join(&file.local_path))
        .ok_or_else(|| {
            DetectError::InvalidArgument(format!(
                "ONNX image captioning bundle {} must contain a decoder `.onnx` model selected by remote path containing `decoder`",
                bundle_descriptor(bundle)
            ))
        })?;
    Ok(OnnxCaptioningBundleInfo {
        config_path,
        preprocessor_config_path,
        tokenizer_config_path,
        tokenizer_path,
        encoder_path,
        decoder_path,
    })
}

/// Returns ONNX image captioning options from a model-runtime bundle.
pub fn captioning_options_from_bundle(
    bundle: &model_runtime::ModelBundle,
) -> Result<OnnxImageCaptioningOptions> {
    let info = validate_onnx_captioning_bundle(bundle)?;
    let config = read_json(&info.config_path)?;
    let preprocessing = if let Some(path) = &info.preprocessor_config_path {
        image_model_preprocessing_from_config(&read_json(path)?)?
    } else {
        OnnxImageCaptioningOptions::default().preprocessing
    };
    validate_image_model_preprocessing(&preprocessing)?;
    let options = OnnxImageCaptioningOptions {
        preprocessing,
        max_new_tokens: config
            .get("max_new_tokens")
            .or_else(|| config.get("max_length"))
            .and_then(serde_json::Value::as_u64)
            .and_then(|value| usize::try_from(value).ok())
            .unwrap_or(32),
        decoder_start_token_id: config_token_id(&config, "decoder_start_token_id"),
        eos_token_id: config_token_id(&config, "eos_token_id"),
        pad_token_id: config_token_id(&config, "pad_token_id"),
    };
    validate_captioning_max_tokens(options.max_new_tokens)?;
    Ok(options)
}

fn config_token_id(config: &serde_json::Value, key: &str) -> Option<u32> {
    config
        .get(key)
        .and_then(serde_json::Value::as_u64)
        .and_then(|value| u32::try_from(value).ok())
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

pub(super) fn read_json(path: &Path) -> Result<serde_json::Value> {
    let data = std::fs::read(path)?;
    serde_json::from_slice(&data).map_err(|err| {
        DetectError::Source(format!("failed to parse JSON `{}`: {err}", path.display()))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    use model_runtime::{ModelBundle, ModelBundleFile, ModelBundleManifest};

    fn test_bundle(files: &[(&str, &str, &str)]) -> (tempfile::TempDir, ModelBundle) {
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
                name: "caption-test".to_string(),
                repo_id: "owner/model".to_string(),
                revision: "main".to_string(),
                task: ModelTask::Custom("image_captioning".to_string()),
                files: manifest_files,
            },
        };
        (temp, bundle)
    }

    #[test]
    fn captioning_options_from_bundle_reads_config_and_preprocessing() {
        let (_temp, bundle) = test_bundle(&[
            (
                "config.json",
                "config.json",
                r#"{"decoder_start_token_id":1,"eos_token_id":2,"pad_token_id":0,"max_new_tokens":12}"#,
            ),
            (
                "preprocessor_config.json",
                "preprocessor_config.json",
                r#"{"size":{"width":128,"height":96},"rescale_factor":0.5}"#,
            ),
            ("tokenizer.json", "tokenizer.json", "{}"),
            (
                "onnx/encoder_model.onnx",
                "onnx/encoder_model.onnx",
                "encoder",
            ),
            (
                "onnx/decoder_model.onnx",
                "onnx/decoder_model.onnx",
                "decoder",
            ),
        ]);
        let options = captioning_options_from_bundle(&bundle).unwrap();
        assert_eq!(options.decoder_start_token_id, Some(1));
        assert_eq!(options.eos_token_id, Some(2));
        assert_eq!(options.pad_token_id, Some(0));
        assert_eq!(options.max_new_tokens, 12);
        assert_eq!(options.preprocessing.input_width, 128);
        assert_eq!(options.preprocessing.input_height, 96);
    }

    #[test]
    fn captioning_bundle_allows_missing_preprocessor_config() {
        let (_temp, bundle) = test_bundle(&[
            (
                "config.json",
                "config.json",
                r#"{"decoder_start_token_id":1,"eos_token_id":2}"#,
            ),
            ("tokenizer.json", "tokenizer.json", "{}"),
            (
                "onnx/encoder_model.onnx",
                "onnx/encoder_model.onnx",
                "encoder",
            ),
            (
                "onnx/decoder_model.onnx",
                "onnx/decoder_model.onnx",
                "decoder",
            ),
        ]);
        let options = captioning_options_from_bundle(&bundle).unwrap();
        assert_eq!(options.preprocessing.input_width, 224);
        assert_eq!(options.preprocessing.input_height, 224);
    }

    #[test]
    fn captioning_bundle_missing_tokenizer_reports_required_filename() {
        let (_temp, bundle) = test_bundle(&[
            (
                "config.json",
                "config.json",
                r#"{"decoder_start_token_id":1,"eos_token_id":2}"#,
            ),
            (
                "onnx/encoder_model.onnx",
                "onnx/encoder_model.onnx",
                "encoder",
            ),
            (
                "onnx/decoder_model.onnx",
                "onnx/decoder_model.onnx",
                "decoder",
            ),
        ]);
        let err = captioning_options_from_bundle(&bundle).unwrap_err();
        let message = err.to_string();
        assert!(message.contains("caption-test"));
        assert!(message.contains("tokenizer.json"));
        assert!(message.contains("image_captioning"));
    }
}
