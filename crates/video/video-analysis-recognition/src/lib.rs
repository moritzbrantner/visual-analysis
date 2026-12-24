#![doc = include_str!("../README.md")]

mod embedding;
mod external_command;
mod model_analyzers;
mod model_predictions;
#[cfg(feature = "ocr")]
mod ocr_analyzers;
#[cfg(feature = "onnx")]
mod onnx_object_detector;
mod recognition_analyzer;
mod reference_library;
pub mod surface;
mod temporal;
#[cfg(test)]
mod test_support;
mod video_text_semantics;

pub use external_command::*;
pub use model_analyzers::*;
pub use model_predictions::*;
pub use video_text_semantics::*;

pub use embedding::Embedding;
#[cfg(feature = "ocr")]
pub use ocr_analyzers::{
    ocr_document_observations, representative_scene_frames, OcrVideoAnalyzer,
    SceneAwareOcrVideoAnalyzer,
};
#[cfg(feature = "onnx")]
pub use onnx_object_detector::{OnnxObjectDetector, OnnxObjectDetectorBackend};
pub use recognition_analyzer::{
    RecognitionBackend, RecognitionCandidate, RecognitionVideoAnalyzer,
};
pub use reference_library::{MatchOptions, RecognitionMatch, ReferenceIdentity, ReferenceLibrary};
pub use temporal::{TemporalRecognitionAggregator, TemporalRecognitionOptions};
