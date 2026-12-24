//! Integer presentation timestamps of the frames FFmpeg decodes.

use std::path::Path;
use std::process::Command;

use video_analysis_core::{FramePosition, Timebase, Timestamp};

use crate::error::FfmpegError;

/// Source PTS and an exclusive last-frame end, both measured in FFprobe's
/// original stream timebase. Exact mode requires frame-count parity at EOF.
pub(crate) struct ExactFrameTimes {
    pub(crate) positions: Vec<FramePosition>,
    pub(crate) end_exclusive: FramePosition,
}

/// Collect *integer* presentation timestamps from the same selected video
/// stream that `-map 0:v:0 -vsync 0` decodes. In exact mode we fail closed if
/// FFprobe cannot supply a PTS, last-frame duration, or matching frame count.
/// This mode intentionally does not apply to streams, seeks, or FPS filters.
pub(crate) fn probe_exact_frame_times(
    path: &Path,
) -> std::result::Result<ExactFrameTimes, FfmpegError> {
    let output = Command::new("ffprobe")
        .arg("-v")
        .arg("error")
        .arg("-select_streams")
        .arg("v:0")
        .arg("-show_frames")
        .arg("-show_entries")
        .arg("stream=time_base:frame=pts,duration,pkt_duration")
        .arg("-of")
        .arg("json")
        .arg(path)
        .output()
        .map_err(|error| FfmpegError::ProbeFailed {
            input: path.display().to_string(),
            message: error.to_string(),
        })?;
    if !output.status.success() {
        return Err(FfmpegError::ProbeFailed {
            input: path.display().to_string(),
            message: String::from_utf8_lossy(&output.stderr).trim().to_string(),
        });
    }
    parse_exact_frame_times(&output.stdout)
}

fn exact_pts(value: &serde_json::Value, field: &str) -> std::result::Result<i64, FfmpegError> {
    value
        .as_i64()
        .or_else(|| value.as_str().and_then(|value| value.parse::<i64>().ok()))
        .ok_or_else(|| {
            FfmpegError::InvalidMetadata(format!(
                "exact FFprobe field {field} must be an integer PTS"
            ))
        })
}

fn parse_exact_frame_times(json: &[u8]) -> std::result::Result<ExactFrameTimes, FfmpegError> {
    let value: serde_json::Value = serde_json::from_slice(json).map_err(|error| {
        FfmpegError::InvalidMetadata(format!("invalid exact FFprobe JSON: {error}"))
    })?;
    let timebase = value["streams"][0]["time_base"]
        .as_str()
        .and_then(|fraction| fraction.split_once('/'))
        .and_then(|(num, den)| Some((num.parse::<i32>().ok()?, den.parse::<i32>().ok()?)))
        .ok_or_else(|| FfmpegError::InvalidMetadata("missing stream timebase".into()))?;
    if timebase.0 <= 0 || timebase.1 <= 0 {
        return Err(FfmpegError::InvalidMetadata(
            "exact stream timebase must be positive".into(),
        ));
    }
    // The exact Foundation version pinned by this repo uses `new` rather
    // than the later checked constructor; validate before constructing.
    let timebase = Timebase::new(timebase.0, timebase.1);
    let frames = value["frames"]
        .as_array()
        .filter(|frames| !frames.is_empty())
        .ok_or_else(|| FfmpegError::InvalidMetadata("missing exact video frames".into()))?;
    let mut positions = Vec::with_capacity(frames.len());
    for (index, frame) in frames.iter().enumerate() {
        let pts = exact_pts(&frame["pts"], "frame.pts")?;
        if pts < 0
            || positions
                .last()
                .is_some_and(|position: &FramePosition| position.timestamp.pts >= pts)
        {
            return Err(FfmpegError::InvalidMetadata(
                "exact video PTS must be non-negative and strictly increasing".into(),
            ));
        }
        positions.push(FramePosition {
            frame_index: index as u64,
            timestamp: Timestamp::new(pts, timebase),
        });
    }
    let last_frame = frames.last().unwrap();
    // FFprobe 7+ reports `duration` and may omit the deprecated
    // `pkt_duration` (older FFprobe versions still report the latter).
    // Never infer the final duration from average FPS or neighboring frames.
    let last_duration = ["duration", "pkt_duration"]
        .into_iter()
        .filter_map(|field| exact_pts(&last_frame[field], field).ok())
        .find(|duration| *duration > 0)
        .ok_or_else(|| {
            FfmpegError::InvalidMetadata(
                "last frame needs a positive integer duration for an exact exclusive end".into(),
            )
        })?;
    let last = *positions.last().unwrap();
    let end_pts = last
        .timestamp
        .pts
        .checked_add(last_duration)
        .ok_or_else(|| {
            FfmpegError::InvalidMetadata("last frame exclusive PTS overflows i64".into())
        })?;
    let end_exclusive = FramePosition {
        frame_index: positions.len() as u64,
        timestamp: Timestamp::new(end_pts, timebase),
    };
    Ok(ExactFrameTimes {
        positions,
        end_exclusive,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_ffprobe_positions_retain_irregular_pts_and_last_duration() {
        let json = br#"{
            "frames": [
                {"pts": 9000, "pkt_duration": 9000},
                {"pts": "18000", "pkt_duration": 9000},
                {"pts": 36000, "pkt_duration": 9000}
            ],
            "streams": [{"time_base": "1/90000"}]
        }"#;
        let times = parse_exact_frame_times(json).unwrap();
        assert_eq!(times.positions.len(), 3);
        assert_eq!(times.positions[1].timestamp.pts, 18_000);
        assert_eq!(
            times.positions[1].timestamp.timebase,
            Timebase::new(1, 90_000)
        );
        assert_eq!(times.end_exclusive.frame_index, 3);
        assert_eq!(times.end_exclusive.timestamp.pts, 45_000);

        let duration_only = br#"{
            "frames": [{"pts": 18000}, {"pts": 36000, "duration": 9000}],
            "streams": [{"time_base": "1/90000"}]
        }"#;
        assert_eq!(
            parse_exact_frame_times(duration_only)
                .unwrap()
                .end_exclusive
                .timestamp
                .pts,
            45_000
        );
        let both = br#"{
            "frames": [{"pts": 36000, "duration": 9000, "pkt_duration": 12000}],
            "streams": [{"time_base": "1/90000"}]
        }"#;
        assert_eq!(
            parse_exact_frame_times(both)
                .unwrap()
                .end_exclusive
                .timestamp
                .pts,
            45_000,
            "FFprobe's current duration field takes precedence"
        );

        for malformed in [
        br#"{"frames":[{"pts":9000}],"streams":[{"time_base":"1/90000"}]}"#.as_slice(),
        br#"{"frames":[{"pts":9000},{"pts":9000,"pkt_duration":20}],"streams":[{"time_base":"1/90000"}]}"#
            .as_slice(),
        br#"{"frames":[{"pts":9000,"pkt_duration":20}],"streams":[{"time_base":"0/90000"}]}"#
            .as_slice(),
    ] {
        assert!(parse_exact_frame_times(malformed).is_err());
    }
    }
}
