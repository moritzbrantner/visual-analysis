//! The edit list a `FrameEditor` applies to a frame.

use math_geometry_2d::RectU32;
use math_linear::Kernel2d;
use video_analysis_core::{BoundingBox, OwnedVideoFrame, Result, VideoFrame};

use crate::color::{brightness_contrast_frame, fade_frame_to_color, grayscale_frame, invert_frame};
use crate::filter::{box_blur_frame, filter_3x3_frame};
use crate::geometry::{
    crop_frame, flip_horizontal_frame, flip_vertical_frame, resize_nearest_frame, rotate_frame_90,
};
use crate::pixels::compact_frame;

#[derive(Debug, Clone, PartialEq)]
/// Variants describing frame edit.
pub enum FrameEdit {
    /// The crop variant.
    Crop(BoundingBox),
    /// The resize nearest variant.
    ResizeNearest {
        /// Width in pixels.
        width: u32,
        /// Height in pixels.
        height: u32,
    },
    /// The box blur variant.
    BoxBlur {
        /// The radius value for this variant.
        radius: u32,
    },
    /// The grayscale variant.
    Grayscale,
    /// The invert variant.
    Invert,
    /// The flip horizontal variant.
    FlipHorizontal,
    /// The flip vertical variant.
    FlipVertical,
    /// The rotate 90 variant.
    Rotate90 {
        /// Number of clockwise quarter turns.
        clockwise_turns: u8,
    },
    /// The fade to color variant.
    FadeToColor {
        /// Target RGB color.
        color: [u8; 3],
        /// Blend amount in [0, 1].
        amount: f32,
    },
    /// The brightness contrast variant.
    BrightnessContrast {
        /// The brightness value for this variant.
        brightness: i16,
        /// The contrast value for this variant.
        contrast: f32,
    },
    /// The filter3x3 variant.
    Filter3x3 {
        /// The kernel value for this variant.
        kernel: [f32; 9],
        /// The divisor value for this variant.
        divisor: f32,
        /// The bias value for this variant.
        bias: f32,
    },
}

#[derive(Debug, Clone, Default, PartialEq)]
/// Data type for frame editor.
pub struct FrameEditor {
    edits: Vec<FrameEdit>,
}

impl FrameEditor {
    /// Creates a new value.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns edit.
    pub fn edit(mut self, edit: FrameEdit) -> Self {
        self.edits.push(edit);
        self
    }

    /// Returns crop.
    pub fn crop(self, region: BoundingBox) -> Self {
        self.edit(FrameEdit::Crop(region))
    }

    /// Returns crop rect.
    pub fn crop_rect(self, region: RectU32) -> Result<Self> {
        Ok(self.crop(region.try_into()?))
    }

    /// Returns resize nearest.
    pub fn resize_nearest(self, width: u32, height: u32) -> Self {
        self.edit(FrameEdit::ResizeNearest { width, height })
    }

    /// Returns box blur.
    pub fn box_blur(self, radius: u32) -> Self {
        self.edit(FrameEdit::BoxBlur { radius })
    }

    /// Returns grayscale.
    pub fn grayscale(self) -> Self {
        self.edit(FrameEdit::Grayscale)
    }

    /// Returns invert.
    pub fn invert(self) -> Self {
        self.edit(FrameEdit::Invert)
    }

    /// Returns flip horizontal.
    pub fn flip_horizontal(self) -> Self {
        self.edit(FrameEdit::FlipHorizontal)
    }

    /// Returns flip vertical.
    pub fn flip_vertical(self) -> Self {
        self.edit(FrameEdit::FlipVertical)
    }

    /// Returns rotate 90.
    pub fn rotate_90(self, clockwise_turns: u8) -> Self {
        self.edit(FrameEdit::Rotate90 { clockwise_turns })
    }

    /// Returns fade to color.
    pub fn fade_to_color(self, color: [u8; 3], amount: f32) -> Self {
        self.edit(FrameEdit::FadeToColor { color, amount })
    }

    /// Returns brightness contrast.
    pub fn brightness_contrast(self, brightness: i16, contrast: f32) -> Self {
        self.edit(FrameEdit::BrightnessContrast {
            brightness,
            contrast,
        })
    }

    /// Returns filter 3x3.
    pub fn filter_3x3(self, kernel: [f32; 9], divisor: f32, bias: f32) -> Self {
        self.edit(FrameEdit::Filter3x3 {
            kernel,
            divisor,
            bias,
        })
    }

    /// Returns filter 3x3 kernel.
    pub fn filter_3x3_kernel(self, kernel: Kernel2d, divisor: f32, bias: f32) -> Result<Self> {
        Ok(self.filter_3x3(kernel.as_array_3x3()?, divisor, bias))
    }

    /// Returns edits.
    pub fn edits(&self) -> &[FrameEdit] {
        &self.edits
    }

    /// Returns apply.
    pub fn apply(&self, frame: &VideoFrame<'_>) -> Result<OwnedVideoFrame> {
        let mut current = compact_frame(frame);
        for edit in &self.edits {
            current = apply_edit(&current.as_frame(), edit)?;
        }
        Ok(current)
    }
}

fn apply_edit(frame: &VideoFrame<'_>, edit: &FrameEdit) -> Result<OwnedVideoFrame> {
    match edit {
        FrameEdit::Crop(region) => crop_frame(frame, *region),
        FrameEdit::ResizeNearest { width, height } => resize_nearest_frame(frame, *width, *height),
        FrameEdit::BoxBlur { radius } => box_blur_frame(frame, *radius),
        FrameEdit::Grayscale => grayscale_frame(frame),
        FrameEdit::Invert => invert_frame(frame),
        FrameEdit::FlipHorizontal => flip_horizontal_frame(frame),
        FrameEdit::FlipVertical => flip_vertical_frame(frame),
        FrameEdit::Rotate90 { clockwise_turns } => rotate_frame_90(frame, *clockwise_turns),
        FrameEdit::FadeToColor { color, amount } => fade_frame_to_color(frame, *color, *amount),
        FrameEdit::BrightnessContrast {
            brightness,
            contrast,
        } => brightness_contrast_frame(frame, *brightness, *contrast),
        FrameEdit::Filter3x3 {
            kernel,
            divisor,
            bias,
        } => filter_3x3_frame(frame, *kernel, *divisor, *bias),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::frame;

    #[test]
    fn editor_chains_operations() {
        let edited = FrameEditor::new()
            .crop_rect(RectU32::new(0, 0, 2, 1).unwrap())
            .unwrap()
            .invert()
            .apply(&frame().as_frame())
            .unwrap();

        assert_eq!(edited.width, 2);
        assert_eq!(edited.data, vec![0, 255, 255, 255, 0, 255]);
    }
}
