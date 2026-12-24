//! Blending one image over another.

use image_analysis_core::{compact_image, ImageView, OwnedImage};
use video_analysis_core::{DetectError, Result};

use crate::pixels::{clamp_u8, write_pixel};

/// Blend modes for compositing images without requiring alpha pixel formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlendMode {
    /// Source-over normal blend.
    Normal,
    /// Multiply blend.
    Multiply,
    /// Screen blend.
    Screen,
    /// Additive blend with clamping.
    Add,
    /// Absolute channel difference blend.
    Difference,
}

/// Placement and opacity settings for compositing an overlay image onto a base image.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompositeSpec {
    /// Overlay x offset in base-image pixels.
    pub x: i32,
    /// Overlay y offset in base-image pixels.
    pub y: i32,
    /// Overall opacity in [0, 1].
    pub opacity: f32,
    /// Blend mode.
    pub blend_mode: BlendMode,
}

impl CompositeSpec {
    /// Creates a validated composite spec.
    pub fn new(x: i32, y: i32, opacity: f32, blend_mode: BlendMode) -> Result<Self> {
        let spec = Self {
            x,
            y,
            opacity,
            blend_mode,
        };
        spec.validate()?;
        Ok(spec)
    }

    fn validate(self) -> Result<()> {
        if self.opacity.is_finite() && (0.0..=1.0).contains(&self.opacity) {
            Ok(())
        } else {
            Err(DetectError::InvalidArgument(
                "composite opacity must be finite and in [0, 1]".to_string(),
            ))
        }
    }
}

/// Composites an overlay image onto a base image using opacity, optional mask, and blend mode.
pub fn composite_image(
    base: &ImageView<'_>,
    overlay: &ImageView<'_>,
    mask: Option<ImageView<'_>>,
    spec: CompositeSpec,
) -> Result<OwnedImage> {
    base.validate()?;
    overlay.validate()?;
    spec.validate()?;
    if let Some(mask) = mask {
        mask.validate()?;
        if mask.width != overlay.width || mask.height != overlay.height {
            return Err(DetectError::InvalidArgument(
                "composite mask dimensions must match overlay dimensions".to_string(),
            ));
        }
    }

    let mut output = compact_image(base)?;
    let x0 = spec.x.max(0) as u32;
    let y0 = spec.y.max(0) as u32;
    let x1 = (spec.x as i64 + overlay.width as i64)
        .min(base.width as i64)
        .max(0) as u32;
    let y1 = (spec.y as i64 + overlay.height as i64)
        .min(base.height as i64)
        .max(0) as u32;
    if x0 >= x1 || y0 >= y1 || spec.opacity == 0.0 {
        return Ok(output);
    }

    for y in y0..y1 {
        for x in x0..x1 {
            let overlay_x = (x as i64 - spec.x as i64) as u32;
            let overlay_y = (y as i64 - spec.y as i64) as u32;
            let mask_alpha = mask
                .map(|mask| mask.luma(overlay_x, overlay_y) as f32 / 255.0)
                .unwrap_or(1.0);
            let alpha = spec.opacity * mask_alpha;
            if alpha <= 0.0 {
                continue;
            }
            let base_rgb = base.pixel_rgb(x, y);
            let overlay_rgb = overlay.pixel_rgb(overlay_x, overlay_y);
            let blended = blend_rgb(base_rgb, overlay_rgb, spec.blend_mode);
            let rgb = [
                clamp_u8(base_rgb[0] as f32 * (1.0 - alpha) + blended[0] as f32 * alpha),
                clamp_u8(base_rgb[1] as f32 * (1.0 - alpha) + blended[1] as f32 * alpha),
                clamp_u8(base_rgb[2] as f32 * (1.0 - alpha) + blended[2] as f32 * alpha),
            ];
            write_pixel(
                &mut output.data,
                output.stride,
                output.pixel_format,
                x,
                y,
                rgb,
            );
        }
    }
    Ok(output)
}

fn blend_rgb(base: [u8; 3], overlay: [u8; 3], mode: BlendMode) -> [u8; 3] {
    let mut output = [0_u8; 3];
    for channel in 0..3 {
        let base = base[channel] as u16;
        let overlay = overlay[channel] as u16;
        output[channel] = match mode {
            BlendMode::Normal => overlay as u8,
            BlendMode::Multiply => ((base * overlay) / 255) as u8,
            BlendMode::Screen => (255 - ((255 - base) * (255 - overlay)) / 255) as u8,
            BlendMode::Add => (base + overlay).min(255) as u8,
            BlendMode::Difference => base.abs_diff(overlay) as u8,
        };
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn composite_supports_mask_opacity_and_negative_offsets() {
        let base = OwnedImage::new_rgb(2, 2, vec![10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10])
            .unwrap();
        let overlay = OwnedImage::new_rgb(
            2,
            2,
            vec![110, 10, 10, 110, 10, 10, 110, 10, 10, 110, 10, 10],
        )
        .unwrap();
        let mask = OwnedImage::new_gray(2, 2, vec![0, 255, 255, 255]).unwrap();
        let output = composite_image(
            &base.as_view(),
            &overlay.as_view(),
            Some(mask.as_view()),
            CompositeSpec::new(-1, 0, 0.5, BlendMode::Normal).unwrap(),
        )
        .unwrap();

        assert_eq!(&output.data[0..3], &[60, 10, 10]);
        assert_eq!(&output.data[3..6], &[10, 10, 10]);

        let bad_mask = OwnedImage::new_gray(1, 1, vec![255]).unwrap();
        assert!(composite_image(
            &base.as_view(),
            &overlay.as_view(),
            Some(bad_mask.as_view()),
            CompositeSpec::new(0, 0, 1.0, BlendMode::Normal).unwrap(),
        )
        .is_err());
    }
}
