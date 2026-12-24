//! Pixel access shared by the operations.

use image_analysis_core::{ImagePixelFormat, ImageView, OwnedImage};
use video_analysis_core::Result;

pub(crate) fn map_pixels(
    image: &ImageView<'_>,
    output_format: ImagePixelFormat,
    mut map: impl FnMut(ImageView<'_>, u32, u32) -> [u8; 3],
) -> Result<OwnedImage> {
    image.validate()?;
    let bpp = output_format.bytes_per_pixel();
    let stride = image.width as usize * bpp;
    let mut data = vec![0_u8; stride * image.height as usize];
    for y in 0..image.height {
        for x in 0..image.width {
            write_pixel(&mut data, stride, output_format, x, y, map(*image, x, y));
        }
    }
    OwnedImage::new(image.width, image.height, output_format, data, stride)
}

pub(crate) fn write_pixel(
    data: &mut [u8],
    stride: usize,
    format: ImagePixelFormat,
    x: u32,
    y: u32,
    rgb: [u8; 3],
) {
    let offset = y as usize * stride + x as usize * format.bytes_per_pixel();
    match format {
        ImagePixelFormat::Rgb24 => data[offset..offset + 3].copy_from_slice(&rgb),
        ImagePixelFormat::Bgr24 => {
            data[offset..offset + 3].copy_from_slice(&[rgb[2], rgb[1], rgb[0]])
        }
        ImagePixelFormat::Gray8 => data[offset] = rgb[0],
    }
}

pub(crate) fn clamp_u8(value: f32) -> u8 {
    value.round().clamp(0.0, 255.0) as u8
}
