//! Crop, resize, flip and rotate.

use math_geometry_2d::RectU32;
use video_analysis_core::{BoundingBox, DetectError, OwnedVideoFrame, Result, VideoFrame};

use crate::pixels::{compact_frame, map_pixels, write_native_pixel};

/// Returns crop frame.
pub fn crop_frame(frame: &VideoFrame<'_>, region: BoundingBox) -> Result<OwnedVideoFrame> {
    crop_frame_rect(frame, region.into())
}

/// Returns crop frame rect.
pub fn crop_frame_rect(frame: &VideoFrame<'_>, region: RectU32) -> Result<OwnedVideoFrame> {
    validate_region(frame, region)?;
    let pixel_format = frame.pixel_format;
    let stride = region.width as usize * 3;
    let mut data = vec![0; stride * region.height as usize];
    for y in 0..region.height {
        let src_start = (region.y + y) as usize * frame.stride + region.x as usize * 3;
        let dst_start = y as usize * stride;
        data[dst_start..dst_start + stride]
            .copy_from_slice(&frame.data[src_start..src_start + stride]);
    }
    Ok(OwnedVideoFrame {
        position: frame.position,
        width: region.width,
        height: region.height,
        pixel_format,
        data,
        stride,
    })
}

/// Returns resize nearest frame.
pub fn resize_nearest_frame(
    frame: &VideoFrame<'_>,
    width: u32,
    height: u32,
) -> Result<OwnedVideoFrame> {
    if width == 0 || height == 0 {
        return Err(DetectError::InvalidDimensions { width, height });
    }
    let stride = width as usize * 3;
    let mut data = vec![0; stride * height as usize];
    for y in 0..height {
        let src_y = (y as u64 * frame.height as u64 / height as u64) as u32;
        for x in 0..width {
            let src_x = (x as u64 * frame.width as u64 / width as u64) as u32;
            write_native_pixel(
                &mut data,
                stride,
                frame.pixel_format,
                x,
                y,
                frame.pixel_rgb(src_x, src_y),
            );
        }
    }
    Ok(OwnedVideoFrame {
        position: frame.position,
        width,
        height,
        pixel_format: frame.pixel_format,
        data,
        stride,
    })
}

/// Returns horizontally flipped frame.
pub fn flip_horizontal_frame(frame: &VideoFrame<'_>) -> Result<OwnedVideoFrame> {
    map_pixels(frame, |x, y| frame.pixel_rgb(frame.width - 1 - x, y))
}

/// Returns vertically flipped frame.
pub fn flip_vertical_frame(frame: &VideoFrame<'_>) -> Result<OwnedVideoFrame> {
    map_pixels(frame, |x, y| frame.pixel_rgb(x, frame.height - 1 - y))
}

/// Returns frame rotated by clockwise quarter turns.
pub fn rotate_frame_90(frame: &VideoFrame<'_>, clockwise_turns: u8) -> Result<OwnedVideoFrame> {
    let turns = clockwise_turns % 4;
    if turns == 0 {
        return Ok(compact_frame(frame));
    }
    let (width, height) = if turns == 2 {
        (frame.width, frame.height)
    } else {
        (frame.height, frame.width)
    };
    let stride = width as usize * 3;
    let mut data = vec![0; stride * height as usize];
    for y in 0..height {
        for x in 0..width {
            let (source_x, source_y) = match turns {
                1 => (y, frame.height - 1 - x),
                2 => (frame.width - 1 - x, frame.height - 1 - y),
                3 => (frame.width - 1 - y, x),
                _ => unreachable!(),
            };
            write_native_pixel(
                &mut data,
                stride,
                frame.pixel_format,
                x,
                y,
                frame.pixel_rgb(source_x, source_y),
            );
        }
    }
    Ok(OwnedVideoFrame {
        position: frame.position,
        width,
        height,
        pixel_format: frame.pixel_format,
        data,
        stride,
    })
}

fn validate_region(frame: &VideoFrame<'_>, region: RectU32) -> Result<()> {
    region.validate()?;
    let x1 = region.x.checked_add(region.width).ok_or_else(|| {
        DetectError::InvalidArgument("crop region exceeds frame boundary".to_string())
    })?;
    let y1 = region.y.checked_add(region.height).ok_or_else(|| {
        DetectError::InvalidArgument("crop region exceeds frame boundary".to_string())
    })?;
    if x1 > frame.width || y1 > frame.height {
        return Err(DetectError::InvalidArgument(
            "crop region exceeds frame boundary".to_string(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::fade_frame_to_color;
    use crate::test_support::frame;

    #[test]
    fn crop_extracts_region() {
        let cropped =
            crop_frame_rect(&frame().as_frame(), RectU32::new(1, 0, 2, 1).unwrap()).unwrap();

        assert_eq!(cropped.width, 2);
        assert_eq!(cropped.height, 1);
        assert_eq!(cropped.data, vec![0, 255, 0, 0, 0, 255]);
    }

    #[test]
    fn frame_parity_operations_transform_pixels() {
        let resized = resize_nearest_frame(&frame().as_frame(), 2, 1).unwrap();
        assert_eq!((resized.width, resized.height), (2, 1));

        let flipped = flip_horizontal_frame(&frame().as_frame()).unwrap();
        assert_eq!(&flipped.data[0..3], &[0, 0, 255]);

        let vertical = flip_vertical_frame(&frame().as_frame()).unwrap();
        assert_eq!(&vertical.data[0..3], &[10, 20, 30]);

        let rotated = rotate_frame_90(&frame().as_frame(), 1).unwrap();
        assert_eq!((rotated.width, rotated.height), (2, 3));
        assert_eq!(&rotated.data[0..3], &[10, 20, 30]);

        let faded = fade_frame_to_color(&frame().as_frame(), [0, 0, 0], 0.5).unwrap();
        assert_eq!(&faded.data[0..3], &[128, 0, 0]);
    }
}
