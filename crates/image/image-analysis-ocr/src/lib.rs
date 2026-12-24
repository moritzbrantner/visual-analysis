#![doc = include_str!("../README.md")]

mod backend;
mod catalog;
mod document;
mod json_command;
mod pipeline;
pub mod surface;
mod text_contract;
mod trocr;

pub use backend::{ModelBackedOcrBackend, OcrBackend, OcrRequest};
pub use catalog::{
    default_ocr_model_spec, ocr_catalog, ExternalOcrCommandSpec, OcrCatalogEntry, OcrPreset,
    OcrTechnique,
};
pub use document::{OcrBlockKind, OcrConfidence, OcrDocument, OcrTextBlock, OcrTextLine, OcrToken};
pub use json_command::JsonCommandOcrBackend;
pub use pipeline::{FrameOcrDocument, OcrPipeline, VideoOcrDocument};
pub use text_contract::{OcrTextContractOptions, OcrTextDocumentConversion};
pub use trocr::{
    onnx_trocr_options_from_bundle, OcrLocalModelOptions, OnnxTrOcrBackend, OnnxTrOcrOptions,
};
