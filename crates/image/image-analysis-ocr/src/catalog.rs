//! OCR model presets, techniques and the catalog that lists them.

use std::collections::BTreeMap;
use std::str::FromStr;

use model_runtime::{HuggingFaceModelSpec, ModelRuntimeBackend, ModelTask};
use serde::{Deserialize, Serialize};
use video_analysis_core::{DetectError, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
/// Variants describing OCR model presets.
pub enum OcrPreset {
    #[default]
    /// Printed document text recognition with TrOCR.
    TrOcrBasePrinted,
    /// Handwritten text recognition with TrOCR.
    TrOcrBaseHandwritten,
    /// Printed document text recognition with Xenova TrOCR ONNX encoder/decoder files.
    TrOcrBasePrintedOnnx,
    /// Handwritten text recognition with Xenova TrOCR ONNX encoder/decoder files.
    TrOcrBaseHandwrittenOnnx,
    /// OCR-focused document understanding with Donut on CORD receipts.
    DonutBaseCordV2,
    /// Document transcription model for academic/scientific pages.
    NougatBase,
}

impl OcrPreset {
    /// Constant for all.
    pub const ALL: &'static [Self] = &[
        Self::TrOcrBasePrinted,
        Self::TrOcrBaseHandwritten,
        Self::TrOcrBasePrintedOnnx,
        Self::TrOcrBaseHandwrittenOnnx,
        Self::DonutBaseCordV2,
        Self::NougatBase,
    ];

    /// Borrows this value as a str.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::TrOcrBasePrinted => "trocr-base-printed",
            Self::TrOcrBaseHandwritten => "trocr-base-handwritten",
            Self::TrOcrBasePrintedOnnx => "trocr-base-printed-onnx",
            Self::TrOcrBaseHandwrittenOnnx => "trocr-base-handwritten-onnx",
            Self::DonutBaseCordV2 => "donut-base-cord-v2",
            Self::NougatBase => "nougat-base",
        }
    }

    /// Returns repo identifier.
    pub fn repo_id(self) -> &'static str {
        match self {
            Self::TrOcrBasePrinted => "microsoft/trocr-base-printed",
            Self::TrOcrBaseHandwritten => "microsoft/trocr-base-handwritten",
            Self::TrOcrBasePrintedOnnx => "Xenova/trocr-base-printed",
            Self::TrOcrBaseHandwrittenOnnx => "Xenova/trocr-base-handwritten",
            Self::DonutBaseCordV2 => "naver-clova-ix/donut-base-finetuned-cord-v2",
            Self::NougatBase => "facebook/nougat-base",
        }
    }

    /// Returns model spec.
    pub fn model_spec(self) -> HuggingFaceModelSpec {
        let base = HuggingFaceModelSpec::new(
            self.repo_id(),
            ModelTask::Custom("optical_character_recognition".to_string()),
        )
        .name(self.as_str())
        .file("config.json")
        .file("preprocessor_config.json");

        match self {
            Self::TrOcrBasePrinted | Self::TrOcrBaseHandwritten => base
                .first_available_file(["model.safetensors", "pytorch_model.bin"])
                .file("tokenizer.json")
                .file("vocab.json")
                .file("merges.txt"),
            Self::TrOcrBasePrintedOnnx | Self::TrOcrBaseHandwrittenOnnx => base
                .file("tokenizer.json")
                .optional_file("generation_config.json")
                .optional_file("tokenizer_config.json")
                .optional_file("vocab.json")
                .optional_file("merges.txt")
                .first_available_file([
                    "onnx/encoder_model_quantized.onnx",
                    "onnx/encoder_model.onnx",
                    "onnx/encoder_model_fp16.onnx",
                ])
                .first_available_file([
                    "onnx/decoder_model_quantized.onnx",
                    "onnx/decoder_model.onnx",
                    "onnx/decoder_model_fp16.onnx",
                ]),
            Self::DonutBaseCordV2 => base
                .first_available_file(["model.safetensors", "pytorch_model.bin"])
                .file("tokenizer.json")
                .optional_file("sentencepiece.bpe.model"),
            Self::NougatBase => base
                .first_available_file(["model.safetensors", "pytorch_model.bin"])
                .file("tokenizer.json")
                .optional_file("tokenizer_config.json")
                .optional_file("special_tokens_map.json"),
        }
    }
}

impl FromStr for OcrPreset {
    type Err = DetectError;

    fn from_str(input: &str) -> Result<Self> {
        Self::ALL
            .iter()
            .copied()
            .find(|preset| preset.as_str() == input)
            .ok_or_else(|| {
                DetectError::InvalidArgument(format!(
                    "unknown OCR preset `{input}`; expected one of {}",
                    Self::ALL
                        .iter()
                        .map(|preset| preset.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                ))
            })
    }
}

/// Returns default OCR model spec.
pub fn default_ocr_model_spec() -> HuggingFaceModelSpec {
    OcrPreset::default().model_spec()
}

#[derive(Debug, Clone, PartialEq, Eq)]
/// Variants describing OCR technique families.
pub enum OcrTechnique {
    /// A Hugging Face model-backed recognizer.
    HuggingFaceModel(HuggingFaceModelSpec),
    /// A local ONNX encoder-decoder recognizer.
    OnnxModel(HuggingFaceModelSpec),
    /// A local or remote command-style adapter such as Tesseract, EasyOCR, or PaddleOCR.
    ExternalCommand(ExternalOcrCommandSpec),
    /// A deterministic recognizer, usually for tests or simple threshold/layout passes.
    Heuristic,
    /// A custom integration.
    Custom(String),
}

impl OcrTechnique {
    /// Returns a compact technique kind.
    pub fn kind(&self) -> &str {
        match self {
            Self::HuggingFaceModel(_) => "huggingface_model",
            Self::OnnxModel(_) => "onnx_model",
            Self::ExternalCommand(_) => "external_command",
            Self::Heuristic => "heuristic",
            Self::Custom(value) => value.as_str(),
        }
    }

    /// Returns the model runtime backend usually associated with this technique.
    pub fn runtime_backend(&self) -> ModelRuntimeBackend {
        match self {
            Self::HuggingFaceModel(_) => ModelRuntimeBackend::Candle,
            Self::OnnxModel(_) => ModelRuntimeBackend::Onnx,
            Self::ExternalCommand(_) => ModelRuntimeBackend::External,
            Self::Heuristic => ModelRuntimeBackend::Heuristic,
            Self::Custom(value) => ModelRuntimeBackend::Custom(value.clone()),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
/// OCR model metadata for UI, CLI, and server discovery.
pub struct OcrCatalogEntry {
    /// Stable local entry id.
    pub id: String,
    /// Upstream model id or adapter id.
    pub model_id: String,
    /// Preferred runtime.
    pub runtime: ModelRuntimeBackend,
    /// Whether this runtime is available in the current build.
    pub supported: bool,
    /// Optional fallback entry id.
    pub fallback: Option<String>,
    /// Human-readable note for unsupported or setup-required paths.
    pub note: Option<String>,
}

/// Returns OCR catalog entries without downloading or running models.
pub fn ocr_catalog() -> Vec<OcrCatalogEntry> {
    OcrPreset::ALL
        .iter()
        .copied()
        .map(|preset| {
            let spec = preset.model_spec();
            let runtime = match preset {
                OcrPreset::TrOcrBasePrintedOnnx | OcrPreset::TrOcrBaseHandwrittenOnnx => {
                    ModelRuntimeBackend::Onnx
                }
                _ => ModelRuntimeBackend::Candle,
            };
            let supported = matches!(runtime, ModelRuntimeBackend::Onnx) && cfg!(feature = "local-onnx");
            OcrCatalogEntry {
                id: preset.as_str().to_string(),
                model_id: spec.repo_id_value().unwrap_or(preset.as_str()).to_string(),
                runtime,
                supported,
                fallback: if supported {
                    None
                } else {
                    Some("imported-ocr-document".to_string())
                },
                note: match preset {
                    OcrPreset::TrOcrBasePrintedOnnx | OcrPreset::TrOcrBaseHandwrittenOnnx => {
                        Some("Server-only ONNX TrOCR execution requires the `local-onnx` feature and an explicit local model request.".to_string())
                    }
                    _ => Some("Catalog metadata only in this slice; default builds do not execute OCR models.".to_string()),
                },
            }
        })
        .collect()
}

#[derive(Debug, Clone, PartialEq, Eq)]
/// Data type for external OCR command integration metadata.
pub struct ExternalOcrCommandSpec {
    /// Human-readable name.
    pub name: String,
    /// Executable or service command.
    pub command: String,
    /// Default command arguments.
    pub args: Vec<String>,
    /// Attributes for adapter-specific metadata.
    pub attributes: BTreeMap<String, String>,
}

impl ExternalOcrCommandSpec {
    /// Creates a new value.
    pub fn new(name: impl Into<String>, command: impl Into<String>) -> Result<Self> {
        let name = name.into();
        let command = command.into();
        if name.trim().is_empty() || command.trim().is_empty() {
            return Err(DetectError::InvalidArgument(
                "external OCR command name and command are required".to_string(),
            ));
        }
        Ok(Self {
            name,
            command,
            args: Vec::new(),
            attributes: BTreeMap::new(),
        })
    }

    /// Returns arg.
    pub fn arg(mut self, value: impl Into<String>) -> Self {
        self.args.push(value.into());
        self
    }

    /// Returns attribute.
    pub fn attribute(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.attributes.insert(key.into(), value.into());
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::OcrRequest;

    #[test]
    fn default_preset_uses_trocr_printed() {
        assert_eq!(
            default_ocr_model_spec().repo_id_value(),
            Some("microsoft/trocr-base-printed")
        );
        assert_eq!(
            OcrPreset::from_str("trocr-base-handwritten")
                .unwrap()
                .model_spec()
                .repo_id_value(),
            Some("microsoft/trocr-base-handwritten")
        );
    }

    #[test]
    fn onnx_trocr_presets_use_xenova_encoder_decoder_specs() {
        let printed = OcrPreset::TrOcrBasePrintedOnnx.model_spec();
        assert_eq!(printed.repo_id_value(), Some("Xenova/trocr-base-printed"));
        let files = format!("{:?}", printed.files);
        assert!(files.contains("encoder"));
        assert!(files.contains("decoder"));

        let request = OcrRequest::new().model_preset(OcrPreset::TrOcrBaseHandwrittenOnnx);
        assert!(matches!(
            request.technique,
            Some(OcrTechnique::OnnxModel(_))
        ));
        assert!(ocr_catalog()
            .iter()
            .any(|entry| entry.id == "trocr-base-printed-onnx"
                && entry.model_id == "Xenova/trocr-base-printed"));
    }

    #[test]
    fn request_can_select_multiple_model_and_command_techniques() {
        let request = OcrRequest::new()
            .model_preset(OcrPreset::DonutBaseCordV2)
            .languages(["en", "de"])
            .min_confidence(125);
        assert_eq!(request.min_confidence, Some(100));
        assert_eq!(request.languages, ["en".to_string(), "de".to_string()]);
        assert!(matches!(
            request.technique,
            Some(OcrTechnique::HuggingFaceModel(_))
        ));

        let command = ExternalOcrCommandSpec::new("tesseract", "tesseract")
            .unwrap()
            .arg("--psm")
            .arg("6");
        let technique = OcrTechnique::ExternalCommand(command);
        assert_eq!(technique.kind(), "external_command");
        assert_eq!(technique.runtime_backend(), ModelRuntimeBackend::External);
    }
}
