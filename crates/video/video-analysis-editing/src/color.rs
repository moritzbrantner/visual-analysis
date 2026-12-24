//! Per-pixel color edits.

use video_analysis_core::{DetectError, OwnedVideoFrame, Result, VideoFrame};

use crate::pixels::{clamp_u8, map_pixels};

/// Returns grayscale frame.
pub fn grayscale_frame(frame: &VideoFrame<'_>) -> Result<OwnedVideoFrame> {
    map_pixels(frame, |x, y| {
        let [red, green, blue] = frame.pixel_rgb(x, y);
        let luma = (0.299 * red as f32 + 0.587 * green as f32 + 0.114 * blue as f32).round() as u8;
        [luma, luma, luma]
    })
}

/// Returns invert frame.
pub fn invert_frame(frame: &VideoFrame<'_>) -> Result<OwnedVideoFrame> {
    map_pixels(frame, |x, y| {
        let [red, green, blue] = frame.pixel_rgb(x, y);
        [255 - red, 255 - green, 255 - blue]
    })
}

/// Returns frame faded toward a color.
pub fn fade_frame_to_color(
    frame: &VideoFrame<'_>,
    color: [u8; 3],
    amount: f32,
) -> Result<OwnedVideoFrame> {
    if !amount.is_finite() || !(0.0..=1.0).contains(&amount) {
        return Err(DetectError::InvalidArgument(
            "fade amount must be finite and in [0, 1]".to_string(),
        ));
    }
    map_pixels(frame, |x, y| {
        let [red, green, blue] = frame.pixel_rgb(x, y);
        [
            clamp_u8(red as f32 * (1.0 - amount) + color[0] as f32 * amount),
            clamp_u8(green as f32 * (1.0 - amount) + color[1] as f32 * amount),
            clamp_u8(blue as f32 * (1.0 - amount) + color[2] as f32 * amount),
        ]
    })
}

/// Returns brightness contrast frame.
pub fn brightness_contrast_frame(
    frame: &VideoFrame<'_>,
    brightness: i16,
    contrast: f32,
) -> Result<OwnedVideoFrame> {
    if !contrast.is_finite() {
        return Err(DetectError::InvalidArgument(
            "contrast must be finite".to_string(),
        ));
    }
    map_pixels(frame, |x, y| {
        let [red, green, blue] = frame.pixel_rgb(x, y);
        [
            adjust_channel(red, brightness, contrast),
            adjust_channel(green, brightness, contrast),
            adjust_channel(blue, brightness, contrast),
        ]
    })
}

fn adjust_channel(value: u8, brightness: i16, contrast: f32) -> u8 {
    clamp_u8((value as f32 - 128.0) * contrast + 128.0 + brightness as f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::frame;

    #[test]
    fn grayscale_converts_pixels() {
        let gray = grayscale_frame(&frame().as_frame()).unwrap();

        assert_eq!(&gray.data[0..3], &[76, 76, 76]);
    }
}
