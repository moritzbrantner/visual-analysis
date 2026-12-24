//! Fixtures shared by the unit tests of several modules.

use video_analysis_core::{FramePosition, PixelFormat, Timebase, Timestamp, VideoFrame};

pub(crate) fn frame<'a>(data: &'a [u8]) -> VideoFrame<'a> {
    VideoFrame::packed(
        FramePosition {
            frame_index: 7,
            timestamp: Timestamp::new(7, Timebase::new(1, 1)),
        },
        4,
        4,
        PixelFormat::Rgb24,
        data,
        4 * 3,
    )
    .unwrap()
}
