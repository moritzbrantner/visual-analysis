//! Fixtures shared by the unit tests of several modules.

use media_core::PixelFormat;
use num_rational::Rational64;

use crate::frame::OwnedVideoFrame;
use crate::timecode::FramePosition;

pub(crate) fn fps() -> Rational64 {
    Rational64::new(30, 1)
}

pub(crate) fn pos(frame: u64) -> FramePosition {
    FramePosition::from_frame_index(frame, fps())
}

pub(crate) fn owned_frame(frame_index: u64) -> OwnedVideoFrame {
    OwnedVideoFrame {
        position: pos(frame_index),
        width: 1,
        height: 1,
        pixel_format: PixelFormat::Rgb24,
        data: vec![0, 0, 0],
        stride: 3,
    }
}
