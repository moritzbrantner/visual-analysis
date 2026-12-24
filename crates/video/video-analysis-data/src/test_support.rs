//! Fixtures shared by the unit tests of several modules.

use video_analysis_core::{Timebase, Timestamp};

pub(crate) fn ts(seconds: i64) -> Timestamp {
    Timestamp::new(seconds, Timebase::new(1, 1))
}
