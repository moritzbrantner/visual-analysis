//! Image operations as data, and the `ImageProcessor` that applies them in order.

use image_analysis_core::{ImageView, OwnedImage};
use math_geometry_2d::RectU32;
use math_linear::Kernel2d;
use video_analysis_core::Result;

use crate::color::{
    brightness_contrast_image, grayscale_image, invert_image, saturation_image, threshold_image,
};
use crate::filter::{box_blur_image, convolve_3x3};
use crate::geometry::{
    crop_image, flip_horizontal_image, flip_vertical_image, resize_nearest, rotate_image_90,
    ImageRegion,
};
use crate::noise::{add_blue_noise, add_poisson_noise};

#[derive(Debug, Clone, PartialEq)]
/// Variants describing image operation.
pub enum ImageOperation {
    /// The crop variant.
    Crop(ImageRegion),
    /// The resize nearest variant.
    ResizeNearest {
        /// Width in pixels.
        width: u32,
        /// Height in pixels.
        height: u32,
    },
    /// The box blur variant.
    BoxBlur {
        /// Blur radius in pixels.
        radius: u32,
    },
    /// The grayscale variant.
    Grayscale,
    /// The invert variant.
    Invert,
    /// The brightness contrast variant.
    BrightnessContrast {
        /// Brightness offset in channel values.
        brightness: i16,
        /// Contrast multiplier around channel midpoint.
        contrast: f32,
    },
    /// The saturation variant.
    Saturation {
        /// Saturation multiplier.
        saturation: f32,
    },
    /// The threshold variant.
    Threshold {
        /// The level value for this variant.
        level: u8,
    },
    /// The flip horizontal variant.
    FlipHorizontal,
    /// The flip vertical variant.
    FlipVertical,
    /// The rotate 90 variant.
    Rotate90 {
        /// Number of clockwise quarter turns.
        clockwise_turns: u8,
    },
    /// Adds deterministic high-frequency blue-noise-like channel variation.
    BlueNoise {
        /// Maximum absolute channel delta.
        amount: u8,
        /// Seed for deterministic noise generation.
        seed: u64,
    },
    /// Adds deterministic shot-noise-like Poisson variation.
    PoissonNoise {
        /// Expected photon count represented by a full-intensity channel.
        scale: f32,
        /// Seed for deterministic noise generation.
        seed: u64,
    },
    /// The convolve3x3 variant.
    Convolve3x3 {
        /// The kernel value for this variant.
        kernel: [f32; 9],
        /// The divisor value for this variant.
        divisor: f32,
        /// The bias value for this variant.
        bias: f32,
    },
}

impl ImageOperation {
    /// Returns crop rect.
    pub fn crop_rect(region: RectU32) -> Self {
        Self::Crop(ImageRegion::from_rect(region))
    }

    /// Returns convolve kernel2d.
    pub fn convolve_kernel2d(kernel: Kernel2d, divisor: f32, bias: f32) -> Result<Self> {
        Ok(Self::Convolve3x3 {
            kernel: kernel.as_array_3x3()?,
            divisor,
            bias,
        })
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
/// Data type for image processor.
pub struct ImageProcessor {
    operations: Vec<ImageOperation>,
}

impl ImageProcessor {
    /// Creates a new value.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns operation.
    pub fn operation(mut self, operation: ImageOperation) -> Self {
        self.operations.push(operation);
        self
    }

    /// Returns operations.
    pub fn operations(&self) -> &[ImageOperation] {
        &self.operations
    }

    /// Returns process.
    pub fn process(&self, image: &ImageView<'_>) -> Result<OwnedImage> {
        let mut current = image_analysis_core::compact_image(image)?;
        for operation in &self.operations {
            current = apply_operation(&current.as_view(), operation)?;
        }
        Ok(current)
    }
}

/// Returns apply operation.
pub fn apply_operation(image: &ImageView<'_>, operation: &ImageOperation) -> Result<OwnedImage> {
    match operation {
        ImageOperation::Crop(region) => crop_image(image, *region),
        ImageOperation::ResizeNearest { width, height } => resize_nearest(image, *width, *height),
        ImageOperation::BoxBlur { radius } => box_blur_image(image, *radius),
        ImageOperation::Grayscale => grayscale_image(image),
        ImageOperation::Invert => invert_image(image),
        ImageOperation::BrightnessContrast {
            brightness,
            contrast,
        } => brightness_contrast_image(image, *brightness, *contrast),
        ImageOperation::Saturation { saturation } => saturation_image(image, *saturation),
        ImageOperation::Threshold { level } => threshold_image(image, *level),
        ImageOperation::FlipHorizontal => flip_horizontal_image(image),
        ImageOperation::FlipVertical => flip_vertical_image(image),
        ImageOperation::Rotate90 { clockwise_turns } => rotate_image_90(image, *clockwise_turns),
        ImageOperation::BlueNoise { amount, seed } => add_blue_noise(image, *amount, *seed),
        ImageOperation::PoissonNoise { scale, seed } => add_poisson_noise(image, *scale, *seed),
        ImageOperation::Convolve3x3 {
            kernel,
            divisor,
            bias,
        } => convolve_3x3(image, *kernel, *divisor, *bias),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::image;

    #[test]
    fn processor_chains_operations() {
        let processed = ImageProcessor::new()
            .operation(ImageOperation::Crop(ImageRegion {
                x: 0,
                y: 0,
                width: 1,
                height: 2,
            }))
            .operation(ImageOperation::ResizeNearest {
                width: 2,
                height: 2,
            })
            .process(&image().as_view())
            .unwrap();
        assert_eq!((processed.width, processed.height), (2, 2));
    }

    #[test]
    fn editor_style_operations_transform_pixels() {
        let flipped = flip_horizontal_image(&image().as_view()).unwrap();
        assert_eq!(&flipped.data[0..3], &[255, 0, 0]);

        let rotated = rotate_image_90(&image().as_view(), 1).unwrap();
        assert_eq!((rotated.width, rotated.height), (2, 2));
        assert_eq!(&rotated.data[0..3], &[0, 255, 0]);

        let bright = brightness_contrast_image(&image().as_view(), 10, 1.0).unwrap();
        assert_eq!(&bright.data[0..3], &[10, 10, 10]);

        let saturated = saturation_image(&image().as_view(), 0.0).unwrap();
        assert_eq!(&saturated.data[6..9], &[150, 150, 150]);

        let blurred = box_blur_image(&image().as_view(), 1).unwrap();
        assert_eq!(&blurred.data[0..3], &[63, 63, 63]);
    }
}
