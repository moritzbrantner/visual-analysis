//! Fixtures shared by the unit tests of several modules.

use num_rational::Rational64;
use video_analysis_core::FramePosition;

pub(crate) fn position(frame_index: u64) -> FramePosition {
    FramePosition::from_frame_index(frame_index, Rational64::new(30, 1))
}
