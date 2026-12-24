//! Classification model presets, tasks and the catalog that lists them.

use model_runtime::{HuggingFaceModelSpec, ModelRuntimeBackend, ModelTask};
use serde::{Deserialize, Serialize};

/// Classification task family for still images.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImageClassificationTask {
    /// Whole-image classification.
    ImageClassification,
}

impl ImageClassificationTask {
    /// Returns all classification task variants.
    pub const ALL: &'static [Self] = &[Self::ImageClassification];

    /// Returns the stable API path segment for this task.
    pub fn path_segment(self) -> &'static str {
        match self {
            Self::ImageClassification => "classify",
        }
    }
}

/// Runtime families for image classification execution and postprocessing.
pub type ImageClassificationRuntime = ModelRuntimeBackend;

/// Classification model metadata for UI and CLI discovery.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ImageClassificationCatalogEntry {
    /// Stable local entry id.
    pub id: String,
    /// Upstream model id or strategy id.
    pub model_id: String,
    /// Task family.
    pub task: ImageClassificationTask,
    /// Preferred runtime.
    pub runtime: ImageClassificationRuntime,
    /// Whether the runtime is available in the default contributor build.
    pub supported: bool,
    /// Optional fallback entry id.
    pub fallback: Option<String>,
    /// Human-readable note for unsupported or fallback-only paths.
    pub note: Option<String>,
}

/// Variants describing image classification preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ImageClassificationPreset {
    /// The ViT base patch16 224 variant.
    #[default]
    VitBasePatch16_224,
}

impl ImageClassificationPreset {
    /// Returns the model spec for this preset.
    pub fn model_spec(self) -> HuggingFaceModelSpec {
        match self {
            Self::VitBasePatch16_224 => HuggingFaceModelSpec::new(
                "Xenova/vit-base-patch16-224",
                ModelTask::ImageClassification,
            )
            .name("vit-base-patch16-224")
            .file("config.json")
            .file("preprocessor_config.json")
            .first_available_file(["onnx/model_quantized.onnx", "onnx/model.onnx"]),
        }
    }
}

/// Returns classification catalog entries.
pub fn image_classification_catalog(
    task: Option<ImageClassificationTask>,
) -> Vec<ImageClassificationCatalogEntry> {
    let entries = vec![catalog_entry(
        "vit-base-patch16-224",
        ImageClassificationTask::ImageClassification,
        ImageClassificationPreset::VitBasePatch16_224.model_spec(),
        ModelRuntimeBackend::Onnx,
        cfg!(feature = "local-onnx"),
        Some("imported-classification"),
        Some("Server-only ONNX execution uses runtime-onnx inside image-analysis-classification; imported labels remain the WASM fallback."),
    )];

    entries
        .into_iter()
        .filter(|entry| task.is_none_or(|task| entry.task == task))
        .collect()
}

/// Compatibility alias for callers migrating off aggregate task catalog names.
pub fn model_catalog(
    task: Option<ImageClassificationTask>,
) -> Vec<ImageClassificationCatalogEntry> {
    image_classification_catalog(task)
}

/// Parses a classification task string.
pub fn parse_task(input: &str) -> Option<ImageClassificationTask> {
    ImageClassificationTask::ALL
        .iter()
        .copied()
        .find(|task| task.path_segment() == input)
        .or(match input {
            "image_classification" | "classification" => {
                Some(ImageClassificationTask::ImageClassification)
            }
            _ => None,
        })
}

/// Returns preset ids registered for image classification.
pub fn registered_image_classification_presets() -> Vec<String> {
    image_classification_catalog(None)
        .into_iter()
        .map(|entry| entry.id)
        .collect()
}

/// Returns a schema-oriented summary.
pub fn schema_summary() -> serde_json::Value {
    serde_json::json!({
        "tasks": ImageClassificationTask::ALL
            .iter()
            .map(|task| task.path_segment())
            .collect::<Vec<_>>(),
        "models": image_classification_catalog(None),
        "registeredPresets": registered_image_classification_presets()
    })
}

fn catalog_entry(
    id: &str,
    task: ImageClassificationTask,
    spec: HuggingFaceModelSpec,
    runtime: ModelRuntimeBackend,
    supported: bool,
    fallback: Option<&str>,
    note: Option<&str>,
) -> ImageClassificationCatalogEntry {
    ImageClassificationCatalogEntry {
        id: id.to_string(),
        model_id: spec.repo_id_value().unwrap_or(id).to_string(),
        task,
        runtime,
        supported,
        fallback: fallback.map(str::to_string),
        note: note.map(str::to_string),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classification_catalog_reports_preset() {
        let catalog = image_classification_catalog(None);
        assert!(catalog
            .iter()
            .any(|entry| entry.id == "vit-base-patch16-224"));
        assert_eq!(
            parse_task("classify"),
            Some(ImageClassificationTask::ImageClassification)
        );
    }
}
