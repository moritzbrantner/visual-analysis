//! Per-pixel color operations.

use image_analysis_core::{ImagePixelFormat, ImageView, OwnedImage};
use video_analysis_core::{DetectError, Result};

use crate::pixels::{clamp_u8, map_pixels};

/// Returns grayscale image.
pub fn grayscale_image(image: &ImageView<'_>) -> Result<OwnedImage> {
    map_pixels(image, ImagePixelFormat::Gray8, |source, x, y| {
        [source.luma(x, y); 3]
    })
}

/// Returns invert image.
pub fn invert_image(image: &ImageView<'_>) -> Result<OwnedImage> {
    map_pixels(image, image.pixel_format, |source, x, y| {
        let [red, green, blue] = source.pixel_rgb(x, y);
        [255 - red, 255 - green, 255 - blue]
    })
}

/// Returns brightness contrast image.
pub fn brightness_contrast_image(
    image: &ImageView<'_>,
    brightness: i16,
    contrast: f32,
) -> Result<OwnedImage> {
    if !contrast.is_finite() {
        return Err(DetectError::InvalidArgument(
            "contrast must be finite".to_string(),
        ));
    }
    map_pixels(image, image.pixel_format, |source, x, y| {
        let [red, green, blue] = source.pixel_rgb(x, y);
        [
            adjust_channel(red, brightness, contrast),
            adjust_channel(green, brightness, contrast),
            adjust_channel(blue, brightness, contrast),
        ]
    })
}

/// Returns saturation adjusted image.
pub fn saturation_image(image: &ImageView<'_>, saturation: f32) -> Result<OwnedImage> {
    if !saturation.is_finite() {
        return Err(DetectError::InvalidArgument(
            "saturation must be finite".to_string(),
        ));
    }
    map_pixels(image, image.pixel_format, |source, x, y| {
        let [red, green, blue] = source.pixel_rgb(x, y);
        let luma = source.luma(x, y) as f32;
        [
            clamp_u8(luma + (red as f32 - luma) * saturation),
            clamp_u8(luma + (green as f32 - luma) * saturation),
            clamp_u8(luma + (blue as f32 - luma) * saturation),
        ]
    })
}

/// Returns threshold image.
pub fn threshold_image(image: &ImageView<'_>, level: u8) -> Result<OwnedImage> {
    map_pixels(image, ImagePixelFormat::Gray8, |source, x, y| {
        let value = if source.luma(x, y) >= level { 255 } else { 0 };
        [value, value, value]
    })
}

fn adjust_channel(value: u8, brightness: i16, contrast: f32) -> u8 {
    clamp_u8((value as f32 - 128.0) * contrast + 128.0 + brightness as f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::image;

    #[test]
    fn grayscales_to_single_channel() {
        let gray = grayscale_image(&image().as_view()).unwrap();
        assert_eq!(gray.pixel_format, ImagePixelFormat::Gray8);
        assert_eq!(gray.data.len(), 4);
    }
}
