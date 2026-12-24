#![doc = include_str!("../README.md")]

mod catalog;
mod classification;
mod onnx;
pub mod surface;

pub use catalog::{
    image_classification_catalog, model_catalog, parse_task,
    registered_image_classification_presets, schema_summary, ImageClassificationCatalogEntry,
    ImageClassificationPreset, ImageClassificationRuntime, ImageClassificationTask,
};
pub use classification::{ImageClassification, ImageClassifierBackend};
pub use onnx::{
    classification_options_from_bundle, OnnxImageClassificationOptions,
    OnnxImageClassificationOutput, OnnxImageClassificationRunner, OnnxImageClassifier,
    UnavailableOnnxImageClassificationRunner,
};
