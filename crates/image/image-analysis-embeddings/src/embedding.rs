//! Embedding vectors for images and faces and the traits of their backends.

use std::collections::BTreeMap;

use image_analysis_core::ImageView;
use image_analysis_detection::FaceDetection;
use video_analysis_core::{BoundingBox, DetectError, Result};
use vision_core::{VisualDetectionKind, VisualEmbedding, VisualRegion};

/// Dense image embedding.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageEmbedding {
    /// Embedding values.
    pub vector: Vec<f32>,
    /// Adapter-specific attributes.
    pub attributes: BTreeMap<String, String>,
}

impl ImageEmbedding {
    /// Creates a new image embedding.
    pub fn new(vector: Vec<f32>) -> Result<Self> {
        validate_vector(&vector)?;
        Ok(Self {
            vector,
            attributes: BTreeMap::new(),
        })
    }

    /// Adds an adapter-specific attribute.
    pub fn attribute(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.attributes.insert(key.into(), value.into());
        self
    }

    /// Converts this image embedding into a shared visual embedding.
    pub fn to_visual_embedding(&self) -> Result<VisualEmbedding> {
        let mut visual = VisualEmbedding::new(self.vector.clone()).map_err(vision_error)?;
        visual.attributes = self.attributes.clone();
        Ok(visual)
    }
}

/// Dense face embedding.
#[derive(Debug, Clone, PartialEq)]
pub struct FaceEmbedding {
    /// Optional source face region.
    pub region: Option<BoundingBox>,
    /// Embedding values.
    pub vector: Vec<f32>,
    /// Adapter-specific attributes.
    pub attributes: BTreeMap<String, String>,
}

impl FaceEmbedding {
    /// Creates a new face embedding.
    pub fn new(vector: Vec<f32>) -> Result<Self> {
        validate_vector(&vector)?;
        Ok(Self {
            region: None,
            vector,
            attributes: BTreeMap::new(),
        })
    }

    /// Sets the source face region.
    pub fn region(mut self, value: BoundingBox) -> Self {
        self.region = Some(value);
        self
    }

    /// Adds an adapter-specific attribute.
    pub fn attribute(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.attributes.insert(key.into(), value.into());
        self
    }

    /// Converts this face embedding into a shared visual embedding.
    pub fn to_visual_embedding(&self) -> Result<VisualEmbedding> {
        let mut visual = VisualEmbedding::new(self.vector.clone())
            .map_err(vision_error)?
            .kind(VisualDetectionKind::Face)
            .map_err(vision_error)?;
        if let Some(region) = self.region {
            visual = visual
                .region(VisualRegion::from(region))
                .map_err(vision_error)?;
        }
        visual.attributes = self.attributes.clone();
        Ok(visual)
    }
}

impl TryFrom<ImageEmbedding> for VisualEmbedding {
    type Error = DetectError;

    fn try_from(value: ImageEmbedding) -> std::result::Result<Self, Self::Error> {
        value.to_visual_embedding()
    }
}

impl TryFrom<&ImageEmbedding> for VisualEmbedding {
    type Error = DetectError;

    fn try_from(value: &ImageEmbedding) -> std::result::Result<Self, Self::Error> {
        value.to_visual_embedding()
    }
}

impl TryFrom<FaceEmbedding> for VisualEmbedding {
    type Error = DetectError;

    fn try_from(value: FaceEmbedding) -> std::result::Result<Self, Self::Error> {
        value.to_visual_embedding()
    }
}

impl TryFrom<&FaceEmbedding> for VisualEmbedding {
    type Error = DetectError;

    fn try_from(value: &FaceEmbedding) -> std::result::Result<Self, Self::Error> {
        value.to_visual_embedding()
    }
}

/// Backend trait for dense image embedding.
pub trait ImageEmbedderBackend {
    /// Embeds one image.
    fn embed_image(&mut self, image: &ImageView<'_>) -> Result<ImageEmbedding>;
}

/// Backend trait for dense face embedding.
pub trait FaceEmbedderBackend {
    /// Embeds a face region from one image.
    fn embed_face(
        &mut self,
        image: &ImageView<'_>,
        detection: Option<&FaceDetection>,
    ) -> Result<FaceEmbedding>;
}

fn validate_vector(vector: &[f32]) -> Result<()> {
    if vector.is_empty() {
        return Err(DetectError::InvalidArgument(
            "embedding vector must not be empty".to_string(),
        ));
    }
    if vector.iter().any(|value| !value.is_finite()) {
        return Err(DetectError::InvalidArgument(
            "embedding vector values must be finite".to_string(),
        ));
    }
    Ok(())
}

fn vision_error(error: vision_core::VisionError) -> DetectError {
    DetectError::InvalidArgument(error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedding_vectors_must_be_finite() {
        assert!(ImageEmbedding::new(vec![0.0, 1.0]).is_ok());
        assert!(ImageEmbedding::new(vec![f32::NAN]).is_err());
        assert!(FaceEmbedding::new(vec![f32::INFINITY]).is_err());
    }
}
