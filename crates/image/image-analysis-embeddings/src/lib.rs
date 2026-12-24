#![doc = include_str!("../README.md")]

mod catalog;
mod embedding;
mod face_alignment;
mod onnx;
pub mod surface;
#[cfg(test)]
mod test_support;

pub use catalog::{
    image_embedding_catalog, model_catalog, parse_task, registered_image_embedding_presets,
    schema_summary, FaceEmbeddingPreset, ImageEmbeddingCatalogEntry, ImageEmbeddingPreset,
    ImageEmbeddingRuntime, ImageEmbeddingTask,
};
pub use embedding::{FaceEmbedderBackend, FaceEmbedding, ImageEmbedderBackend, ImageEmbedding};
pub use face_alignment::align_face_for_sface;
pub use onnx::{
    face_embedding_options_from_bundle, image_embedding_options_from_bundle, OnnxFaceEmbedder,
    OnnxFaceEmbeddingOptions, OnnxFaceEmbeddingRunner, OnnxImageEmbedder,
    OnnxImageEmbeddingOptions, OnnxImageEmbeddingRunner, UnavailableOnnxFaceEmbeddingRunner,
    UnavailableOnnxImageEmbeddingRunner,
};
