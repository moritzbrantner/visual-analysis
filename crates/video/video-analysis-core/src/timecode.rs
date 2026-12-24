//! Frame positions and frame timecodes.

use std::fmt;
use std::ops::{Add, Sub};

use media_core::{DetectError, Result, Timebase, Timestamp};
use num_rational::Rational64;
use num_traits::ToPrimitive;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
/// Data type for frame position.
pub struct FramePosition {
    /// The frame index value.
    pub frame_index: u64,
    /// Timestamp associated with this value.
    pub timestamp: Timestamp,
}

impl FramePosition {
    /// Builds this value from frame index.
    pub fn from_frame_index(frame_index: u64, fps: Rational64) -> Self {
        let den = *fps.numer() as i32;
        let num = *fps.denom() as i32;
        Self {
            frame_index,
            timestamp: Timestamp::new(frame_index as i64, Timebase::new(num, den)),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
/// Data type for frame timecode.
pub struct FrameTimecode {
    /// The frame index value.
    pub frame_index: u64,
    /// The FPS value.
    pub fps: Rational64,
}

impl FrameTimecode {
    /// Builds this value from frames.
    pub fn from_frames(frame_index: u64, fps: Rational64) -> Self {
        Self { frame_index, fps }
    }

    /// Builds a PTS-backed frame timecode without changing the legacy
    /// `FrameTimecode` layout.
    pub fn from_pts(
        frame_index: u64,
        fps: Rational64,
        pts: i64,
        timebase: Timebase,
    ) -> TimestampedFrameTimecode {
        TimestampedFrameTimecode {
            timecode: Self::from_frames(frame_index, fps),
            timestamp: Timestamp::new(pts, timebase),
        }
    }

    /// Builds this value from seconds.
    pub fn from_seconds(seconds: f64, fps: Rational64) -> Result<Self> {
        if seconds < 0.0 {
            return Err(DetectError::InvalidArgument(
                "seconds must be greater than or equal to zero".to_string(),
            ));
        }
        let fps_float = fps.to_f64().ok_or_else(|| {
            DetectError::InvalidArgument("frame rate cannot be represented".to_string())
        })?;
        Ok(Self {
            frame_index: (seconds * fps_float).round() as u64,
            fps,
        })
    }

    /// Parses parse.
    pub fn parse(input: &str, fps: Rational64) -> Result<Self> {
        if input.chars().all(|c| c.is_ascii_digit()) {
            let frame_index = input.parse::<u64>().map_err(|err| {
                DetectError::InvalidArgument(format!("invalid frame number `{input}`: {err}"))
            })?;
            return Ok(Self { frame_index, fps });
        }
        if !input.contains(':') {
            let seconds = input.parse::<f64>().map_err(|err| {
                DetectError::InvalidArgument(format!("invalid seconds `{input}`: {err}"))
            })?;
            return Self::from_seconds(seconds, fps);
        }

        let parts: Vec<&str> = input.split(':').collect();
        if parts.len() != 3 {
            return Err(DetectError::InvalidArgument(format!(
                "invalid timecode `{input}`"
            )));
        }
        let hours = parts[0].parse::<f64>().map_err(|err| {
            DetectError::InvalidArgument(format!("invalid hours in `{input}`: {err}"))
        })?;
        let minutes = parts[1].parse::<f64>().map_err(|err| {
            DetectError::InvalidArgument(format!("invalid minutes in `{input}`: {err}"))
        })?;
        let seconds = parts[2].parse::<f64>().map_err(|err| {
            DetectError::InvalidArgument(format!("invalid seconds in `{input}`: {err}"))
        })?;
        Self::from_seconds((hours * 3600.0) + (minutes * 60.0) + seconds, fps)
    }

    /// Returns seconds.
    pub fn seconds(self) -> f64 {
        self.frame_index as f64 / self.fps.to_f64().unwrap_or(1.0)
    }

    /// Returns timecode.
    pub fn timecode(self, precision: usize) -> String {
        let factor = 10_f64.powi(precision as i32);
        let total = (self.seconds() * factor).round() / factor;
        let hours = (total / 3600.0).floor() as u64;
        let minutes = ((total - hours as f64 * 3600.0) / 60.0).floor() as u64;
        let seconds = total - hours as f64 * 3600.0 - minutes as f64 * 60.0;
        if precision == 0 {
            format!("{hours:02}:{minutes:02}:{:02}", seconds.round() as u64)
        } else {
            let whole = seconds.floor() as u64;
            let frac = ((seconds - whole as f64) * factor).round() as u64;
            format!("{hours:02}:{minutes:02}:{whole:02}.{frac:0precision$}")
        }
    }

    /// Returns position.
    pub fn position(self) -> FramePosition {
        FramePosition::from_frame_index(self.frame_index, self.fps)
    }

    /// Returns PTS metadata when this value came from a timestamped wrapper.
    ///
    /// Plain `FrameTimecode` values remain frame-rate-derived and therefore do
    /// not carry source PTS metadata.
    pub const fn pts(self) -> Option<i64> {
        None
    }

    /// Returns source timebase metadata when this value came from a timestamped
    /// wrapper.
    ///
    /// Plain `FrameTimecode` values remain frame-rate-derived and therefore do
    /// not carry source timebase metadata.
    pub const fn time_base(self) -> Option<Timebase> {
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
/// Frame timecode paired with source PTS/timebase metadata for VFR-aware
/// workflows.
pub struct TimestampedFrameTimecode {
    /// The legacy frame/fps timecode view.
    pub timecode: FrameTimecode,
    /// The source timestamp attached to this frame.
    pub timestamp: Timestamp,
}

impl TimestampedFrameTimecode {
    /// Returns the frame index.
    pub const fn frame_index(self) -> u64 {
        self.timecode.frame_index
    }

    /// Returns the display frame rate.
    pub const fn fps(self) -> Rational64 {
        self.timecode.fps
    }

    /// Returns source PTS metadata.
    pub const fn pts(self) -> Option<i64> {
        Some(self.timestamp.pts)
    }

    /// Returns source timebase metadata.
    pub const fn time_base(self) -> Option<Timebase> {
        Some(self.timestamp.timebase)
    }

    /// Returns source timestamp seconds.
    pub fn seconds(self) -> f64 {
        self.timestamp.seconds()
    }

    /// Returns display timecode using the legacy frame/fps conversion.
    pub fn timecode(self, precision: usize) -> String {
        self.timecode.timecode(precision)
    }

    /// Returns a frame position preserving the source timestamp.
    pub const fn position(self) -> FramePosition {
        FramePosition {
            frame_index: self.timecode.frame_index,
            timestamp: self.timestamp,
        }
    }
}

impl Add<u64> for FrameTimecode {
    type Output = FrameTimecode;

    fn add(self, rhs: u64) -> Self::Output {
        Self {
            frame_index: self.frame_index + rhs,
            fps: self.fps,
        }
    }
}

impl Sub<u64> for FrameTimecode {
    type Output = FrameTimecode;

    fn sub(self, rhs: u64) -> Self::Output {
        Self {
            frame_index: self.frame_index.saturating_sub(rhs),
            fps: self.fps,
        }
    }
}

impl fmt::Display for FrameTimecode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.timecode(3))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::fps;

    #[test]
    fn timecode_formats_and_clamps_subtraction() {
        let tc = FrameTimecode::from_seconds(10.0, fps()).unwrap();
        assert_eq!(tc.frame_index, 300);
        assert_eq!(tc.timecode(3), "00:00:10.000");
        assert_eq!((FrameTimecode::from_frames(5, fps()) - 10).frame_index, 0);
    }

    #[test]
    fn timecode_parse_accepts_frames_seconds_and_hms() {
        assert_eq!(FrameTimecode::parse("42", fps()).unwrap().frame_index, 42);
        assert_eq!(FrameTimecode::parse("2.0", fps()).unwrap().frame_index, 60);
        assert_eq!(
            FrameTimecode::parse("00:01:00.000", fps())
                .unwrap()
                .frame_index,
            1800
        );
    }
}
