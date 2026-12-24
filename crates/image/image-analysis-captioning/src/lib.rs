#![doc = include_str!("../README.md")]

mod caption;
mod catalog;
mod onnx;
pub mod surface;

pub use caption::{ImageCaption, ImageCaptionerBackend};
pub use catalog::{
    image_captioning_catalog, model_catalog, parse_task, schema_summary, ImageCaptionPreset,
    ImageCaptioningCatalogEntry, ImageCaptioningRuntime, ImageCaptioningTask,
};
pub use onnx::{captioning_options_from_bundle, OnnxImageCaptioner, OnnxImageCaptioningOptions};
