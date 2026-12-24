//! The OCR request and the trait every OCR backend implements.

use std::collections::BTreeMap;

use image_analysis_core::ImageView;
use model_runtime::HuggingFaceModelSpec;
use video_analysis_core::Result;

use crate::catalog::{default_ocr_model_spec, OcrPreset, OcrTechnique};
use crate::document::OcrDocument;

#[derive(Debug, Clone, PartialEq, Eq)]
/// Data type for OCR request options.
pub struct OcrRequest {
    /// Optional technique override.
    pub technique: Option<OcrTechnique>,
    /// Preferred languages, using BCP-47 or engine-specific short codes.
    pub languages: Vec<String>,
    /// Whether recognizers should preserve line/block/page layout when possible.
    pub preserve_layout: bool,
    /// Whether recognizers should include token-level spans when possible.
    pub include_tokens: bool,
    /// Minimum confidence accepted in post-processing.
    pub min_confidence: Option<u8>,
    /// Attributes for adapter-specific options.
    pub attributes: BTreeMap<String, String>,
}

impl Default for OcrRequest {
    fn default() -> Self {
        Self {
            technique: Some(OcrTechnique::HuggingFaceModel(default_ocr_model_spec())),
            languages: Vec::new(),
            preserve_layout: true,
            include_tokens: true,
            min_confidence: None,
            attributes: BTreeMap::new(),
        }
    }
}

impl OcrRequest {
    /// Creates a new value.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns technique.
    pub fn technique(mut self, value: OcrTechnique) -> Self {
        self.technique = Some(value);
        self
    }

    /// Returns model preset.
    pub fn model_preset(mut self, preset: OcrPreset) -> Self {
        self.technique = Some(match preset {
            OcrPreset::TrOcrBasePrintedOnnx | OcrPreset::TrOcrBaseHandwrittenOnnx => {
                OcrTechnique::OnnxModel(preset.model_spec())
            }
            _ => OcrTechnique::HuggingFaceModel(preset.model_spec()),
        });
        self
    }

    /// Returns languages.
    pub fn languages(mut self, values: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.languages = values.into_iter().map(Into::into).collect();
        self
    }

    /// Returns preserve layout.
    pub fn preserve_layout(mut self, value: bool) -> Self {
        self.preserve_layout = value;
        self
    }

    /// Returns include tokens.
    pub fn include_tokens(mut self, value: bool) -> Self {
        self.include_tokens = value;
        self
    }

    /// Returns min confidence.
    pub fn min_confidence(mut self, value: u8) -> Self {
        self.min_confidence = Some(value.min(100));
        self
    }

    /// Returns attribute.
    pub fn attribute(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.attributes.insert(key.into(), value.into());
        self
    }
}

/// Trait for OCR backend implementations.
pub trait OcrBackend {
    /// Returns recognize image.
    fn recognize_image(
        &mut self,
        image: &ImageView<'_>,
        request: &OcrRequest,
    ) -> Result<OcrDocument>;
}

/// Trait for model-backed OCR backend implementations.
pub trait ModelBackedOcrBackend: OcrBackend {
    /// Returns model spec.
    fn model_spec(&self) -> HuggingFaceModelSpec;
}
