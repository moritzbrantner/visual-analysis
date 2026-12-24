//! SAM 2 presets and the default model.

use model_runtime::{HuggingFaceModelSpec, ModelTask};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
/// Variants describing SAM video preset.
pub enum SamVideoPreset {
    #[default]
    /// The sam2 1 hiera large variant.
    Sam2_1HieraLarge,
}

impl SamVideoPreset {
    /// Constant for all.
    pub const ALL: &'static [Self] = &[Self::Sam2_1HieraLarge];

    /// Borrows this value as a str.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Sam2_1HieraLarge => "sam2.1-hiera-large",
        }
    }

    /// Returns repo identifier.
    pub fn repo_id(self) -> &'static str {
        match self {
            Self::Sam2_1HieraLarge => "facebook/sam2.1-hiera-large",
        }
    }

    /// Returns model spec.
    pub fn model_spec(self) -> HuggingFaceModelSpec {
        HuggingFaceModelSpec::new(
            self.repo_id(),
            ModelTask::Custom("video_segmentation".to_string()),
        )
        .name(self.as_str())
        .file("config.json")
        .file("preprocessor_config.json")
        .file("processor_config.json")
        .file("video_preprocessor_config.json")
        .file("sam2.1_hiera_l.yaml")
        .first_available_file(["model.safetensors", "sam2.1_hiera_large.pt"])
    }
}

/// Returns default sam2 model spec.
pub fn default_sam2_model_spec() -> HuggingFaceModelSpec {
    SamVideoPreset::default().model_spec()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_video_spec_uses_sam2_1() {
        assert_eq!(
            default_sam2_model_spec().repo_id_value(),
            Some("facebook/sam2.1-hiera-large")
        );
    }
}
