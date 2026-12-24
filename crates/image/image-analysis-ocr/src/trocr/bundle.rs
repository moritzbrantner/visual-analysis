//! Validation of a TrOCR model bundle and the options read from it.

use std::path::{Path, PathBuf};

use image_analysis_processing::{
    image_model_preprocessing_from_config, validate_image_model_preprocessing,
};
use model_runtime::{HuggingFaceModelSpec, ModelTask};
use video_analysis_core::{DetectError, Result};

use super::{validate_trocr_max_tokens, OnnxTrOcrOptions};

#[derive(Debug, Clone, PartialEq)]
pub(super) struct OnnxTrOcrBundleInfo {
    pub(super) config_path: PathBuf,
    pub(super) generation_config_path: Option<PathBuf>,
    pub(super) preprocessor_config_path: PathBuf,
    pub(super) tokenizer_config_path: Option<PathBuf>,
    pub(super) tokenizer_path: PathBuf,
    pub(super) encoder_path: PathBuf,
    pub(super) decoder_path: PathBuf,
}

pub(super) fn validate_onnx_trocr_bundle(
    bundle: &model_runtime::ModelBundle,
) -> Result<OnnxTrOcrBundleInfo> {
    match &bundle.manifest.task {
        ModelTask::Custom(task)
            if task == "optical_character_recognition" || task == "image_to_text" => {}
        task => {
            return Err(DetectError::InvalidArgument(format!(
                "ONNX TrOCR bundle {} task must be optical_character_recognition, got {:?}",
                bundle_descriptor(bundle),
                task
            )))
        }
    }
    let config_path = required_bundle_file(bundle, "config.json")?;
    let preprocessor_config_path = required_bundle_file(bundle, "preprocessor_config.json")?;
    let tokenizer_path = required_bundle_file(bundle, "tokenizer.json")?;
    let generation_config_path = bundle.file_path("generation_config.json");
    let tokenizer_config_path = bundle.file_path("tokenizer_config.json");
    let encoder_path = bundle
        .manifest
        .files
        .values()
        .find(|file| file.remote_path.ends_with(".onnx") && file.remote_path.contains("encoder"))
        .map(|file| bundle.root.join(&file.local_path))
        .ok_or_else(|| {
            DetectError::InvalidArgument(format!(
                "ONNX TrOCR bundle {} must contain an encoder `.onnx` model selected by remote path containing `encoder`",
                bundle_descriptor(bundle)
            ))
        })?;
    let decoder_path = bundle
        .manifest
        .files
        .values()
        .find(|file| {
            file.remote_path.ends_with(".onnx")
                && file.remote_path.contains("decoder")
                && !file.remote_path.contains("with_past")
                && !file.remote_path.contains("merged")
        })
        .map(|file| bundle.root.join(&file.local_path))
        .ok_or_else(|| {
            DetectError::InvalidArgument(format!(
                "ONNX TrOCR bundle {} must contain a decoder `.onnx` model selected by remote path containing `decoder` and excluding `with_past`/`merged`",
                bundle_descriptor(bundle)
            ))
        })?;
    Ok(OnnxTrOcrBundleInfo {
        config_path,
        generation_config_path,
        preprocessor_config_path,
        tokenizer_config_path,
        tokenizer_path,
        encoder_path,
        decoder_path,
    })
}

/// Returns ONNX TrOCR options from a model-runtime bundle.
pub fn onnx_trocr_options_from_bundle(
    bundle: &model_runtime::ModelBundle,
) -> Result<OnnxTrOcrOptions> {
    let info = validate_onnx_trocr_bundle(bundle)?;
    let config = read_json(&info.config_path)?;
    let generation = info
        .generation_config_path
        .as_deref()
        .map(read_json)
        .transpose()?;
    let preprocessing =
        image_model_preprocessing_from_config(&read_json(&info.preprocessor_config_path)?)?;
    validate_image_model_preprocessing(&preprocessing)?;
    let mut options = OnnxTrOcrOptions {
        preprocessing,
        max_new_tokens: token_config_usize(&config, "max_new_tokens")
            .or_else(|| {
                generation
                    .as_ref()
                    .and_then(|value| token_config_usize(value, "max_new_tokens"))
            })
            .or_else(|| {
                generation
                    .as_ref()
                    .and_then(|value| token_config_usize(value, "max_length"))
            })
            .or_else(|| token_config_usize(&config, "max_length"))
            .unwrap_or(128),
        decoder_start_token_id: token_id_from_configs(
            &config,
            generation.as_ref(),
            "decoder_start_token_id",
        ),
        eos_token_id: token_id_from_configs(&config, generation.as_ref(), "eos_token_id"),
        pad_token_id: token_id_from_configs(&config, generation.as_ref(), "pad_token_id"),
    };
    if options.decoder_start_token_id.is_none() {
        options.decoder_start_token_id =
            token_id_from_configs(&config, generation.as_ref(), "bos_token_id");
    }
    validate_trocr_max_tokens(options.max_new_tokens)?;
    Ok(options)
}

fn token_config_usize(config: &serde_json::Value, key: &str) -> Option<usize> {
    config
        .get(key)
        .and_then(serde_json::Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
}

fn token_id_from_configs(
    config: &serde_json::Value,
    generation: Option<&serde_json::Value>,
    key: &str,
) -> Option<u32> {
    generation
        .and_then(|value| config_token_id(value, key))
        .or_else(|| config_token_id(config, key))
}

fn config_token_id(config: &serde_json::Value, key: &str) -> Option<u32> {
    let value = config.get(key)?;
    value
        .as_u64()
        .or_else(|| value.as_array()?.first()?.as_u64())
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

pub(super) fn bundle_spec(bundle: &model_runtime::ModelBundle) -> HuggingFaceModelSpec {
    HuggingFaceModelSpec::new(
        bundle.manifest.repo_id.clone(),
        bundle.manifest.task.clone(),
    )
    .name(bundle.manifest.name.clone())
    .revision(bundle.manifest.revision.clone())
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
                name: "trocr-test".to_string(),
                repo_id: "Xenova/trocr-base-printed".to_string(),
                revision: "main".to_string(),
                task: ModelTask::Custom("optical_character_recognition".to_string()),
                files: manifest_files,
            },
        };
        (temp, bundle)
    }

    #[test]
    fn onnx_trocr_bundle_validates_required_files_and_decoder_selection() {
        let (_temp, bundle) = test_bundle(&[
            (
                "config.json",
                "config.json",
                r#"{"decoder_start_token_id":1,"eos_token_id":2}"#,
            ),
            (
                "generation_config.json",
                "generation_config.json",
                r#"{"max_new_tokens":12}"#,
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
                "onnx/decoder_model_merged.onnx",
                "onnx/decoder_model_merged.onnx",
                "merged",
            ),
            (
                "onnx/decoder_model.onnx",
                "onnx/decoder_model.onnx",
                "decoder",
            ),
        ]);
        let info = validate_onnx_trocr_bundle(&bundle).unwrap();
        assert!(info.decoder_path.ends_with("onnx/decoder_model.onnx"));
        let options = onnx_trocr_options_from_bundle(&bundle).unwrap();
        assert_eq!(options.decoder_start_token_id, Some(1));
        assert_eq!(options.eos_token_id, Some(2));
        assert_eq!(options.max_new_tokens, 12);
        assert_eq!(options.preprocessing.input_width, 128);
        assert_eq!(options.preprocessing.input_height, 96);
    }

    #[test]
    fn onnx_trocr_bundle_reports_missing_encoder_decoder_tokenizer() {
        let (_temp, bundle) = test_bundle(&[
            ("config.json", "config.json", r#"{}"#),
            (
                "preprocessor_config.json",
                "preprocessor_config.json",
                r#"{"size":384}"#,
            ),
        ]);
        let error = onnx_trocr_options_from_bundle(&bundle)
            .unwrap_err()
            .to_string();
        assert!(error.contains("tokenizer.json"));

        let (_temp, bundle) = test_bundle(&[
            ("config.json", "config.json", r#"{}"#),
            (
                "preprocessor_config.json",
                "preprocessor_config.json",
                r#"{"size":384}"#,
            ),
            ("tokenizer.json", "tokenizer.json", "{}"),
        ]);
        let error = validate_onnx_trocr_bundle(&bundle).unwrap_err().to_string();
        assert!(error.contains("encoder"));

        let (_temp, bundle) = test_bundle(&[
            ("config.json", "config.json", r#"{}"#),
            (
                "preprocessor_config.json",
                "preprocessor_config.json",
                r#"{"size":384}"#,
            ),
            ("tokenizer.json", "tokenizer.json", "{}"),
            (
                "onnx/encoder_model.onnx",
                "onnx/encoder_model.onnx",
                "encoder",
            ),
            (
                "onnx/decoder_model_merged.onnx",
                "onnx/decoder_model_merged.onnx",
                "merged",
            ),
        ]);
        let error = validate_onnx_trocr_bundle(&bundle).unwrap_err().to_string();
        assert!(error.contains("decoder"));
        assert!(error.contains("with_past"));
    }

    #[test]
    fn token_ids_read_generation_before_config_and_arrays() {
        let config = serde_json::json!({"eos_token_id": [9], "decoder_start_token_id": 1});
        let generation = serde_json::json!({"eos_token_id": 2, "pad_token_id": 0});
        assert_eq!(
            token_id_from_configs(&config, Some(&generation), "eos_token_id"),
            Some(2)
        );
        assert_eq!(
            token_id_from_configs(&config, Some(&generation), "decoder_start_token_id"),
            Some(1)
        );
        assert_eq!(
            token_id_from_configs(&config, Some(&generation), "pad_token_id"),
            Some(0)
        );
    }
}
