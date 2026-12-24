//! Conversion of OCR output into the text-core document contract.

use std::collections::BTreeMap;

use serde::Deserialize;
use text_core::{
    TextAnnotationSpan, TextDocumentContract, TextProvenance, TextSourceRef, TextSpan,
};

use crate::document::OcrDocument;

#[derive(Debug, Clone, PartialEq, Eq)]
/// Options for converting OCR output into a text-core document contract.
pub struct OcrTextContractOptions {
    /// Stable document id.
    pub id: String,
    /// Optional source id for the originating image.
    pub source_id: Option<String>,
    /// Optional source URI for the originating image.
    pub source_uri: Option<String>,
    /// Provenance operation name.
    pub operation: String,
    /// Optional model id.
    pub model_id: Option<String>,
    /// Runtime label.
    pub runtime: String,
    /// Layout mode label.
    pub layout_mode: String,
    /// Whether to include block spans when they align with document text.
    pub include_block_spans: bool,
    /// Whether to include line spans when they align with document text.
    pub include_line_spans: bool,
    /// Whether to include token spans when they align with document text.
    pub include_token_spans: bool,
    /// Extra attributes to copy into the text document.
    pub attributes: BTreeMap<String, String>,
}

impl Default for OcrTextContractOptions {
    fn default() -> Self {
        Self {
            id: "ocr-document".to_string(),
            source_id: None,
            source_uri: None,
            operation: "image.ocr.toTextDocument".to_string(),
            model_id: None,
            runtime: "ocr".to_string(),
            layout_mode: "single_sequence".to_string(),
            include_block_spans: true,
            include_line_spans: true,
            include_token_spans: true,
            attributes: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
/// Result of converting OCR output into a text-core document contract.
pub struct OcrTextDocumentConversion {
    /// Converted text-core document contract.
    pub document: TextDocumentContract,
    /// Count of OCR blocks aligned to text spans.
    pub aligned_blocks: usize,
    /// Count of OCR lines aligned to text spans.
    pub aligned_lines: usize,
    /// Count of OCR tokens aligned to text spans.
    pub aligned_tokens: usize,
    /// Count of OCR blocks that could not be aligned.
    pub unaligned_blocks: usize,
    /// Count of OCR lines that could not be aligned.
    pub unaligned_lines: usize,
    /// Count of OCR tokens that could not be aligned.
    pub unaligned_tokens: usize,
}

pub(crate) fn convert_ocr_document_to_text_contract(
    ocr: &OcrDocument,
    options: OcrTextContractOptions,
) -> OcrTextDocumentConversion {
    let block_count = ocr.blocks.len();
    let line_count = ocr
        .blocks
        .iter()
        .map(|block| block.lines.len())
        .sum::<usize>();
    let token_count = ocr
        .blocks
        .iter()
        .flat_map(|block| &block.lines)
        .map(|line| line.tokens.len())
        .sum::<usize>();

    let mut document = TextDocumentContract::new(options.id, ocr.text.clone());
    document.language = ocr.language.clone();
    document.source = Some(TextSourceRef {
        source_id: options.source_id,
        source_kind: Some("ocr_image".to_string()),
        uri: options.source_uri,
        media_timestamp: None,
        duration_seconds: None,
    });
    document.provenance.push(TextProvenance {
        crate_name: Some(env!("CARGO_PKG_NAME").to_string()),
        operation: Some(options.operation.clone()),
        model_id: options.model_id,
        runtime: Some(options.runtime.clone()),
        confidence: ocr
            .confidence
            .map(|confidence| confidence.value() as f32 / 100.0),
    });
    document.attributes = ocr.attributes.clone();
    document
        .attributes
        .insert("ocr.width".to_string(), ocr.width.to_string());
    document
        .attributes
        .insert("ocr.height".to_string(), ocr.height.to_string());
    document
        .attributes
        .insert("ocr.blockCount".to_string(), block_count.to_string());
    document
        .attributes
        .insert("ocr.lineCount".to_string(), line_count.to_string());
    document
        .attributes
        .insert("ocr.tokenCount".to_string(), token_count.to_string());
    document
        .attributes
        .insert("ocr.layoutMode".to_string(), options.layout_mode.clone());
    if let Some(confidence) = ocr.confidence {
        document
            .attributes
            .insert("ocr.confidence".to_string(), confidence.value().to_string());
    }
    document.attributes.extend(options.attributes);

    let mut block_alignment = SpanAlignment::new(&ocr.text);
    let mut line_alignment = SpanAlignment::new(&ocr.text);
    let mut token_alignment = SpanAlignment::new(&ocr.text);
    let mut conversion = OcrTextDocumentConversion {
        document,
        aligned_blocks: 0,
        aligned_lines: 0,
        aligned_tokens: 0,
        unaligned_blocks: 0,
        unaligned_lines: 0,
        unaligned_tokens: 0,
    };

    for (block_index, block) in ocr.blocks.iter().enumerate() {
        if options.include_block_spans {
            if let Some(span) = block_alignment.find_span(&block.text) {
                conversion.document.annotations.push(TextAnnotationSpan {
                    span,
                    token_start: None,
                    token_end: None,
                    source_segment_id: Some(format!("ocr:block:{block_index}")),
                });
                conversion.aligned_blocks += 1;
            } else {
                conversion.unaligned_blocks += 1;
            }
        }

        for (line_index, line) in block.lines.iter().enumerate() {
            if options.include_line_spans {
                if let Some(span) = line_alignment.find_span(&line.text) {
                    conversion.document.annotations.push(TextAnnotationSpan {
                        span,
                        token_start: None,
                        token_end: None,
                        source_segment_id: Some(format!(
                            "ocr:block:{block_index}:line:{line_index}"
                        )),
                    });
                    conversion.aligned_lines += 1;
                } else {
                    conversion.unaligned_lines += 1;
                }
            }

            for (token_index, token) in line.tokens.iter().enumerate() {
                if options.include_token_spans {
                    if let Some(span) = token_alignment.find_span(&token.text) {
                        conversion.document.annotations.push(TextAnnotationSpan {
                            span,
                            token_start: Some(token_index),
                            token_end: Some(token_index + 1),
                            source_segment_id: Some(format!(
                                "ocr:block:{block_index}:line:{line_index}:token:{token_index}"
                            )),
                        });
                        conversion.aligned_tokens += 1;
                    } else {
                        conversion.unaligned_tokens += 1;
                    }
                }
            }
        }
    }

    conversion
}

struct SpanAlignment<'a> {
    text: &'a str,
    cursor: usize,
}

impl<'a> SpanAlignment<'a> {
    fn new(text: &'a str) -> Self {
        Self { text, cursor: 0 }
    }

    fn find_span(&mut self, needle: &str) -> Option<TextSpan> {
        let needle = needle.trim();
        if needle.is_empty() {
            return None;
        }
        let relative = self.text.get(self.cursor..)?.find(needle);
        let byte_start = relative
            .map(|offset| self.cursor + offset)
            .or_else(|| self.text.find(needle))?;
        let byte_end = byte_start + needle.len();
        self.cursor = byte_end;
        Some(text_span(self.text, byte_start, byte_end))
    }
}

fn text_span(text: &str, byte_start: usize, byte_end: usize) -> TextSpan {
    // The registry text-core contract also requires scalar offsets, while its canonical
    // source contract stores byte offsets only. Construct through their shared serialized
    // boundary instead of depending on either version's Rust struct layout. Unknown legacy
    // fields are ignored by the byte-only contract; no coordinates are discarded by the old one.
    let coordinates = [
        ("byte_start", byte_start),
        ("byte_end", byte_end),
        ("char_start", text[..byte_start].chars().count()),
        ("char_end", text[..byte_end].chars().count()),
    ];
    TextSpan::deserialize(serde::de::value::MapDeserializer::<
        _,
        serde::de::value::Error,
    >::new(coordinates.into_iter()))
    .expect("both text-core span contracts accept these unsigned coordinate fields")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::document::{OcrTextBlock, OcrTextLine, OcrToken};

    #[test]
    fn ocr_document_converts_to_text_document_contract_with_spans() {
        let document = OcrDocument::new("Hello OCR", 640, 480)
            .unwrap()
            .language("en")
            .confidence(95)
            .block(
                OcrTextBlock::paragraph("Hello OCR").unwrap().line(
                    OcrTextLine::new("Hello OCR")
                        .unwrap()
                        .token(OcrToken::new("Hello").unwrap())
                        .token(OcrToken::new("OCR").unwrap()),
                ),
            );
        let conversion = document.to_text_document_contract(OcrTextContractOptions {
            id: "doc-1".to_string(),
            source_id: Some("image-1".to_string()),
            model_id: Some("trocr-base-printed-onnx".to_string()),
            runtime: "onnx".to_string(),
            ..OcrTextContractOptions::default()
        });
        assert_eq!(conversion.document.id, "doc-1");
        assert_eq!(conversion.document.text, "Hello OCR");
        assert_eq!(conversion.document.language.as_deref(), Some("en"));
        assert_eq!(
            conversion
                .document
                .source
                .as_ref()
                .and_then(|source| source.source_kind.as_deref()),
            Some("ocr_image")
        );
        assert_eq!(
            conversion
                .document
                .attributes
                .get("ocr.width")
                .map(String::as_str),
            Some("640")
        );
        assert_eq!(
            conversion.document.provenance[0].model_id.as_deref(),
            Some("trocr-base-printed-onnx")
        );
        assert_eq!(conversion.aligned_blocks, 1);
        assert_eq!(conversion.aligned_lines, 1);
        assert_eq!(conversion.aligned_tokens, 2);
        assert_eq!(conversion.document.annotations.len(), 4);
    }

    #[test]
    fn ocr_document_conversion_counts_unaligned_structure_without_panics() {
        let document = OcrDocument::new("Only visible text", 10, 10)
            .unwrap()
            .block(
                OcrTextBlock::paragraph("Missing block").unwrap().line(
                    OcrTextLine::new("Only visible text")
                        .unwrap()
                        .token(OcrToken::new("Only").unwrap())
                        .token(OcrToken::new("Missing").unwrap()),
                ),
            );
        let conversion = document.to_text_document_contract(OcrTextContractOptions::default());
        assert_eq!(conversion.unaligned_blocks, 1);
        assert_eq!(conversion.aligned_lines, 1);
        assert_eq!(conversion.aligned_tokens, 1);
        assert_eq!(conversion.unaligned_tokens, 1);
    }
}
