//! Crop, resize, flip and rotate.

use image_analysis_core::{compact_image, ImageView, OwnedImage};
use math_geometry_2d::RectU32;
use video_analysis_core::{DetectError, Result};

use crate::pixels::{map_pixels, write_pixel};

/// Compatibility-only image region type.
///
/// Prefer [`RectU32`] for new shared 2D APIs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageRegion {
    /// The x value.
    pub x: u32,
    /// The y value.
    pub y: u32,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
}

impl ImageRegion {
    /// Creates a new value.
    pub fn new(x: u32, y: u32, width: u32, height: u32) -> Result<Self> {
        let region = Self {
            x,
            y,
            width,
            height,
        };
        let _: RectU32 = region.into();
        region.to_rect().validate()?;
        Ok(region)
    }

    /// Converts this value to rect.
    pub fn to_rect(self) -> RectU32 {
        RectU32 {
            x: self.x,
            y: self.y,
            width: self.width,
            height: self.height,
        }
    }

    /// Builds this value from rect.
    pub fn from_rect(rect: RectU32) -> Self {
        Self {
            x: rect.x,
            y: rect.y,
            width: rect.width,
            height: rect.height,
        }
    }
}

impl From<ImageRegion> for RectU32 {
    fn from(value: ImageRegion) -> Self {
        value.to_rect()
    }
}

impl TryFrom<RectU32> for ImageRegion {
    type Error = DetectError;

    fn try_from(value: RectU32) -> Result<Self> {
        value.validate()?;
        Ok(Self::from_rect(value))
    }
}

/// Returns crop image.
pub fn crop_image(image: &ImageView<'_>, region: ImageRegion) -> Result<OwnedImage> {
    crop_image_rect(image, region.into())
}

/// Returns crop image rect.
pub fn crop_image_rect(image: &ImageView<'_>, region: RectU32) -> Result<OwnedImage> {
    image.validate()?;
    validate_region(image, region)?;
    let bpp = image.pixel_format.bytes_per_pixel();
    let stride = region.width as usize * bpp;
    let mut data = vec![0_u8; stride * region.height as usize];
    for y in 0..region.height {
        let src_start = (region.y + y) as usize * image.stride + region.x as usize * bpp;
        let dst_start = y as usize * stride;
        data[dst_start..dst_start + stride]
            .copy_from_slice(&image.data[src_start..src_start + stride]);
    }
    OwnedImage::new(
        region.width,
        region.height,
        image.pixel_format,
        data,
        stride,
    )
}

/// Returns resize nearest.
pub fn resize_nearest(image: &ImageView<'_>, width: u32, height: u32) -> Result<OwnedImage> {
    image.validate()?;
    if width == 0 || height == 0 {
        return Err(DetectError::InvalidDimensions { width, height });
    }
    let bpp = image.pixel_format.bytes_per_pixel();
    let stride = width as usize * bpp;
    let mut data = vec![0_u8; stride * height as usize];
    for y in 0..height {
        let src_y = (y as u64 * image.height as u64 / height as u64) as u32;
        for x in 0..width {
            let src_x = (x as u64 * image.width as u64 / width as u64) as u32;
            write_pixel(
                &mut data,
                stride,
                image.pixel_format,
                x,
                y,
                image.pixel_rgb(src_x, src_y),
            );
        }
    }
    OwnedImage::new(width, height, image.pixel_format, data, stride)
}

/// Returns horizontally flipped image.
pub fn flip_horizontal_image(image: &ImageView<'_>) -> Result<OwnedImage> {
    map_pixels(image, image.pixel_format, |source, x, y| {
        source.pixel_rgb(source.width - 1 - x, y)
    })
}

/// Returns vertically flipped image.
pub fn flip_vertical_image(image: &ImageView<'_>) -> Result<OwnedImage> {
    map_pixels(image, image.pixel_format, |source, x, y| {
        source.pixel_rgb(x, source.height - 1 - y)
    })
}

/// Returns image rotated by clockwise quarter turns.
pub fn rotate_image_90(image: &ImageView<'_>, clockwise_turns: u8) -> Result<OwnedImage> {
    image.validate()?;
    let turns = clockwise_turns % 4;
    if turns == 0 {
        return compact_image(image);
    }
    let (width, height) = if turns == 2 {
        (image.width, image.height)
    } else {
        (image.height, image.width)
    };
    let bpp = image.pixel_format.bytes_per_pixel();
    let stride = width as usize * bpp;
    let mut data = vec![0_u8; stride * height as usize];
    for y in 0..height {
        for x in 0..width {
            let (source_x, source_y) = match turns {
                1 => (y, image.height - 1 - x),
                2 => (image.width - 1 - x, image.height - 1 - y),
                3 => (image.width - 1 - y, x),
                _ => unreachable!(),
            };
            write_pixel(
                &mut data,
                stride,
                image.pixel_format,
                x,
                y,
                image.pixel_rgb(source_x, source_y),
            );
        }
    }
    OwnedImage::new(width, height, image.pixel_format, data, stride)
}

fn validate_region(image: &ImageView<'_>, region: RectU32) -> Result<()> {
    region.validate()?;
    let max_x = region.max_x()?;
    let max_y = region.max_y()?;
    if max_x > image.width || max_y > image.height {
        return Err(DetectError::InvalidArgument(
            "crop region must be contained by the image".to_string(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use math_linear::Kernel2d;

    use crate::processor::ImageOperation;
    use crate::test_support::image;

    #[test]
    fn shared_rect_and_kernel_helpers_round_trip() {
        let cropped =
            crop_image_rect(&image().as_view(), RectU32::new(0, 0, 2, 2).unwrap()).unwrap();
        assert_eq!(cropped.width, 2);
        let operation =
            ImageOperation::convolve_kernel2d(Kernel2d::identity_3x3(), 1.0, 0.0).unwrap();
        match operation {
            ImageOperation::Convolve3x3 { kernel, .. } => assert_eq!(kernel[4], 1.0),
            _ => panic!("expected convolve operation"),
        }
    }
}
