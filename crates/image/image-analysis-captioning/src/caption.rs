//! The caption result and the trait every captioning backend implements.

use std::collections::BTreeMap;

use image_analysis_core::ImageView;
use video_analysis_core::Result;

/// One generated image caption.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageCaption {
    /// Caption text.
    pub text: String,
    /// Optional score.
    pub score: Option<f32>,
    /// Adapter-specific attributes.
    pub attributes: BTreeMap<String, String>,
}

impl ImageCaption {
    /// Creates a new caption.
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            score: None,
            attributes: BTreeMap::new(),
        }
    }

    /// Sets the score.
    pub fn score(mut self, value: f32) -> Self {
        self.score = Some(value);
        self
    }

    /// Adds an adapter-specific attribute.
    pub fn attribute(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.attributes.insert(key.into(), value.into());
        self
    }
}

/// Backend trait for image captioning.
pub trait ImageCaptionerBackend {
    /// Captions one image.
    fn caption_image(&mut self, image: &ImageView<'_>) -> Result<Vec<ImageCaption>>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn caption_can_carry_score_and_attributes() {
        let caption = ImageCaption::new("a cube")
            .score(0.8)
            .attribute("source", "fixture");
        assert_eq!(caption.score, Some(0.8));
        assert_eq!(
            caption.attributes.get("source").map(String::as_str),
            Some("fixture")
        );
    }
}
