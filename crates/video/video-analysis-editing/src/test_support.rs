//! Fixtures shared by the unit tests of several modules.

use num_rational::Rational64;
use video_analysis_core::{FramePosition, OwnedVideoFrame, PixelFormat};

pub(crate) fn frame() -> OwnedVideoFrame {
    OwnedVideoFrame {
        position: FramePosition::from_frame_index(0, Rational64::new(30, 1)),
        width: 3,
        height: 2,
        pixel_format: PixelFormat::Rgb24,
        data: vec![
            255, 0, 0, 0, 255, 0, 0, 0, 255, 10, 20, 30, 40, 50, 60, 70, 80, 90,
        ],
        stride: 9,
    }
}
