//! Structured OCR output: document, blocks, lines, tokens and confidences.

use std::collections::BTreeMap;

use image_analysis_core::ImageView;
use serde::{Deserialize, Serialize};
use video_analysis_core::{BoundingBox, DetectError, Result};

use crate::text_contract::{
    convert_ocr_document_to_text_contract, OcrTextContractOptions, OcrTextDocumentConversion,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
/// Data type for OCR confidence as a 0-100 score.
pub struct OcrConfidence(u8);

impl OcrConfidence {
    /// Creates a new value.
    pub fn new(value: u8) -> Self {
        Self(value.min(100))
    }

    /// Returns raw value.
    pub fn value(self) -> u8 {
        self.0
    }
}

impl From<u8> for OcrConfidence {
    fn from(value: u8) -> Self {
        Self::new(value)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
/// Data type for OCR text token.
pub struct OcrToken {
    /// Text content.
    pub text: String,
    /// Optional region in image coordinates.
    pub region: Option<BoundingBox>,
    /// Optional confidence.
    pub confidence: Option<OcrConfidence>,
    /// Attributes for adapter-specific metadata.
    pub attributes: BTreeMap<String, String>,
}

impl OcrToken {
    /// Creates a new value.
    pub fn new(text: impl Into<String>) -> Result<Self> {
        let text = text.into();
        if text.trim().is_empty() {
            return Err(DetectError::InvalidArgument(
                "OCR token text is required".to_string(),
            ));
        }
        Ok(Self {
            text,
            region: None,
            confidence: None,
            attributes: BTreeMap::new(),
        })
    }

    /// Returns region.
    pub fn region(mut self, value: BoundingBox) -> Self {
        self.region = Some(value);
        self
    }

    /// Returns confidence.
    pub fn confidence(mut self, value: impl Into<OcrConfidence>) -> Self {
        self.confidence = Some(value.into());
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
/// Data type for OCR text line.
pub struct OcrTextLine {
    /// Text content.
    pub text: String,
    /// Optional region in image coordinates.
    pub region: Option<BoundingBox>,
    /// Optional confidence.
    pub confidence: Option<OcrConfidence>,
    /// Tokens in this line.
    pub tokens: Vec<OcrToken>,
    /// Attributes for adapter-specific metadata.
    pub attributes: BTreeMap<String, String>,
}

impl OcrTextLine {
    /// Creates a new value.
    pub fn new(text: impl Into<String>) -> Result<Self> {
        let text = text.into();
        if text.trim().is_empty() {
            return Err(DetectError::InvalidArgument(
                "OCR line text is required".to_string(),
            ));
        }
        Ok(Self {
            text,
            region: None,
            confidence: None,
            tokens: Vec::new(),
            attributes: BTreeMap::new(),
        })
    }

    /// Returns region.
    pub fn region(mut self, value: BoundingBox) -> Self {
        self.region = Some(value);
        self
    }

    /// Returns confidence.
    pub fn confidence(mut self, value: impl Into<OcrConfidence>) -> Self {
        self.confidence = Some(value.into());
        self
    }

    /// Returns token.
    pub fn token(mut self, value: OcrToken) -> Self {
        self.tokens.push(value);
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
/// Variants describing OCR block role.
pub enum OcrBlockKind {
    /// Paragraph-like flowing text.
    Paragraph,
    /// Heading or title text.
    Heading,
    /// Table-like structured text.
    Table,
    /// Form/key-value text.
    Form,
    /// Caption text.
    Caption,
    /// Custom block role.
    Custom(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
/// Data type for OCR text block.
pub struct OcrTextBlock {
    /// Block role.
    pub kind: OcrBlockKind,
    /// Text content.
    pub text: String,
    /// Optional region in image coordinates.
    pub region: Option<BoundingBox>,
    /// Optional confidence.
    pub confidence: Option<OcrConfidence>,
    /// Lines in this block.
    pub lines: Vec<OcrTextLine>,
    /// Attributes for adapter-specific metadata.
    pub attributes: BTreeMap<String, String>,
}

impl OcrTextBlock {
    /// Creates a new paragraph block.
    pub fn paragraph(text: impl Into<String>) -> Result<Self> {
        Self::new(OcrBlockKind::Paragraph, text)
    }

    /// Creates a new value.
    pub fn new(kind: OcrBlockKind, text: impl Into<String>) -> Result<Self> {
        let text = text.into();
        if text.trim().is_empty() {
            return Err(DetectError::InvalidArgument(
                "OCR block text is required".to_string(),
            ));
        }
        Ok(Self {
            kind,
            text,
            region: None,
            confidence: None,
            lines: Vec::new(),
            attributes: BTreeMap::new(),
        })
    }

    /// Returns region.
    pub fn region(mut self, value: BoundingBox) -> Self {
        self.region = Some(value);
        self
    }

    /// Returns confidence.
    pub fn confidence(mut self, value: impl Into<OcrConfidence>) -> Self {
        self.confidence = Some(value.into());
        self
    }

    /// Returns line.
    pub fn line(mut self, value: OcrTextLine) -> Self {
        self.lines.push(value);
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
/// Data type for rich OCR output from an image.
pub struct OcrDocument {
    /// Full extracted text, usually reading-order normalized.
    pub text: String,
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Optional detected language.
    pub language: Option<String>,
    /// Optional confidence.
    pub confidence: Option<OcrConfidence>,
    /// Structured text blocks.
    pub blocks: Vec<OcrTextBlock>,
    /// Attributes for adapter-specific metadata.
    pub attributes: BTreeMap<String, String>,
}

impl OcrDocument {
    /// Creates a new value.
    pub fn new(text: impl Into<String>, width: u32, height: u32) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(DetectError::InvalidDimensions { width, height });
        }
        let text = text.into();
        Ok(Self {
            text,
            width,
            height,
            language: None,
            confidence: None,
            blocks: Vec::new(),
            attributes: BTreeMap::new(),
        })
    }

    /// Builds an empty result from an image.
    pub fn empty_for_image(image: &ImageView<'_>) -> Self {
        Self {
            text: String::new(),
            width: image.width,
            height: image.height,
            language: None,
            confidence: None,
            blocks: Vec::new(),
            attributes: BTreeMap::new(),
        }
    }

    /// Returns language.
    pub fn language(mut self, value: impl Into<String>) -> Self {
        self.language = Some(value.into());
        self
    }

    /// Returns confidence.
    pub fn confidence(mut self, value: impl Into<OcrConfidence>) -> Self {
        self.confidence = Some(value.into());
        self
    }

    /// Returns block.
    pub fn block(mut self, value: OcrTextBlock) -> Self {
        self.blocks.push(value);
        self
    }

    /// Returns attribute.
    pub fn attribute(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.attributes.insert(key.into(), value.into());
        self
    }

    /// Converts this OCR result into the canonical text-core document contract.
    pub fn to_text_document_contract(
        &self,
        options: OcrTextContractOptions,
    ) -> OcrTextDocumentConversion {
        convert_ocr_document_to_text_contract(self, options)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image_analysis_core::OwnedImage;

    #[test]
    fn rich_text_blocks_preserve_layout() {
        let block = OcrTextBlock::new(OcrBlockKind::Heading, "Invoice 42")
            .unwrap()
            .confidence(91)
            .line(
                OcrTextLine::new("Invoice 42")
                    .unwrap()
                    .token(OcrToken::new("Invoice").unwrap())
                    .token(OcrToken::new("42").unwrap()),
            );
        let document = OcrDocument::new("Invoice 42", 320, 180)
            .unwrap()
            .language("en")
            .block(block);
        assert_eq!(document.blocks[0].lines[0].tokens.len(), 2);
        assert_eq!(document.language.as_deref(), Some("en"));
    }

    #[test]
    fn empty_document_uses_image_dimensions() {
        let image = OwnedImage::new_rgb(2, 3, vec![0; 18]).unwrap();
        let document = OcrDocument::empty_for_image(&image.as_view());
        assert_eq!((document.width, document.height), (2, 3));
        assert!(document.text.is_empty());
    }

    #[test]
    fn rejects_empty_structural_text() {
        assert!(OcrToken::new(" ").is_err());
        assert!(OcrTextLine::new("").is_err());
        assert!(OcrTextBlock::paragraph("").is_err());
        assert!(OcrDocument::new("", 0, 1).is_err());
    }
}
