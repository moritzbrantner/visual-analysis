//! Records of timestamps, frames, audio blocks and transcript segments.

use std::mem;

use serde::{Deserialize, Serialize};
use video_analysis_core::{
    AudioBuffer, AudioFrame, AudioSampleFormat, FramePosition, PixelFormat, TextSegment, Timestamp,
    VideoFrame,
};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
/// Data type for timestamp record.
pub struct TimestampRecord {
    /// The PTS value.
    pub pts: i64,
    /// The timebase num value.
    pub timebase_num: i32,
    /// The timebase den value.
    pub timebase_den: i32,
    /// The seconds value.
    pub seconds: f64,
}

impl From<Timestamp> for TimestampRecord {
    fn from(timestamp: Timestamp) -> Self {
        Self {
            pts: timestamp.pts,
            timebase_num: timestamp.timebase.num,
            timebase_den: timestamp.timebase.den,
            seconds: timestamp.seconds(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
/// Data type for frame position record.
pub struct FramePositionRecord {
    /// The frame index value.
    pub frame_index: u64,
    /// Timestamp associated with this value.
    pub timestamp: TimestampRecord,
}

impl From<FramePosition> for FramePositionRecord {
    fn from(position: FramePosition) -> Self {
        Self {
            frame_index: position.frame_index,
            timestamp: position.timestamp.into(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
/// Variants describing pixel format record.
pub enum PixelFormatRecord {
    /// The rgb24 variant.
    Rgb24,
    /// The bgr24 variant.
    Bgr24,
}

impl From<PixelFormat> for PixelFormatRecord {
    fn from(format: PixelFormat) -> Self {
        match format {
            PixelFormat::Rgb24 => Self::Rgb24,
            PixelFormat::Bgr24 => Self::Bgr24,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
/// Variants describing audio sample format record.
pub enum AudioSampleFormatRecord {
    /// The u8 variant.
    U8,
    /// The i16 variant.
    I16,
    /// The i32 variant.
    I32,
    /// The f32 variant.
    F32,
}

impl From<AudioSampleFormat> for AudioSampleFormatRecord {
    fn from(format: AudioSampleFormat) -> Self {
        match format {
            AudioSampleFormat::U8 => Self::U8,
            AudioSampleFormat::I16 => Self::I16,
            AudioSampleFormat::I32 => Self::I32,
            AudioSampleFormat::F32 => Self::F32,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
/// Data type for video frame record.
pub struct VideoFrameRecord {
    /// The stream identifier value.
    pub stream_id: String,
    /// The sequence value.
    pub sequence: u64,
    /// The position value.
    pub position: FramePositionRecord,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// The pixel format value.
    pub pixel_format: PixelFormatRecord,
    /// The stride value.
    pub stride: usize,
    /// The bytes value.
    pub bytes: usize,
}

impl VideoFrameRecord {
    /// Builds this value from frame.
    pub fn from_frame(stream_id: impl Into<String>, sequence: u64, frame: &VideoFrame<'_>) -> Self {
        Self {
            stream_id: stream_id.into(),
            sequence,
            position: frame.position.into(),
            width: frame.width,
            height: frame.height,
            pixel_format: frame.pixel_format.into(),
            stride: frame.stride,
            bytes: frame.stride * frame.height as usize,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
/// Data type for audio frame record.
pub struct AudioFrameRecord {
    /// The stream identifier value.
    pub stream_id: String,
    /// The sequence value.
    pub sequence: u64,
    /// Timestamp associated with this value.
    pub timestamp: TimestampRecord,
    /// Sample rate in hertz.
    pub sample_rate: u32,
    /// Number of audio channels.
    pub channels: u16,
    /// The sample format value.
    pub sample_format: AudioSampleFormatRecord,
    /// The samples per channel value.
    pub samples_per_channel: usize,
    /// The samples value.
    pub samples: usize,
    /// The bytes value.
    pub bytes: usize,
    /// Duration in seconds.
    pub duration_seconds: f64,
}

impl AudioFrameRecord {
    /// Builds this value from frame.
    pub fn from_frame(stream_id: impl Into<String>, sequence: u64, frame: &AudioFrame<'_>) -> Self {
        Self {
            stream_id: stream_id.into(),
            sequence,
            timestamp: frame.timestamp.into(),
            sample_rate: frame.sample_rate,
            channels: frame.channels,
            sample_format: frame.sample_format().into(),
            samples_per_channel: frame.samples_per_channel(),
            samples: frame.sample_count(),
            bytes: audio_buffer_bytes(frame.data),
            duration_seconds: frame.duration_seconds(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
/// Data type for text segment record.
pub struct TextSegmentRecord {
    /// The stream identifier value.
    pub stream_id: String,
    /// The segment index value.
    pub segment_index: u64,
    /// Timestamp associated with this value.
    pub timestamp: Option<TimestampRecord>,
    /// Text content for this value.
    pub text: String,
    /// Language tag for this value.
    pub language: Option<String>,
    /// The is final value.
    pub is_final: bool,
}

impl TextSegmentRecord {
    /// Builds this value from segment.
    pub fn from_segment(stream_id: impl Into<String>, segment: &TextSegment<'_>) -> Self {
        Self {
            stream_id: stream_id.into(),
            segment_index: segment.segment_index,
            // text-core 0.1.x retains media-core 0.1 timestamps. Convert the
            // exact integer coordinates into our media-core 0.2 representation.
            timestamp: segment.timestamp.map(|timestamp| {
                Timestamp::new(
                    timestamp.pts,
                    video_analysis_core::Timebase::new(
                        timestamp.timebase.num,
                        timestamp.timebase.den,
                    ),
                )
                .into()
            }),
            text: segment.text.to_string(),
            language: segment.language.map(str::to_string),
            is_final: segment.is_final,
        }
    }
}

fn audio_buffer_bytes(data: &AudioBuffer) -> usize {
    match data {
        AudioBuffer::U8(values) => mem::size_of_val(values.as_slice()),
        AudioBuffer::I16(values) => mem::size_of_val(values.as_slice()),
        AudioBuffer::I32(values) => mem::size_of_val(values.as_slice()),
        AudioBuffer::F32(values) => mem::size_of_val(values.as_slice()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use video_analysis_core::{BoundingBox, Observation, ObservationKind, Timebase};

    use crate::analysis_records::{BoundingBoxRecord, ObservationKindRecord};
    use crate::test_support::position;

    #[test]
    fn converts_core_mirror_types() {
        let timestamp = Timestamp::new(3, Timebase::new(1, 2));
        let timestamp_record = TimestampRecord::from(timestamp);
        assert_eq!(timestamp_record.pts, 3);
        assert_eq!(timestamp_record.seconds, 1.5);

        let observation = Observation::new("ocr", ObservationKind::Text)
            .at_timestamp(Timestamp::new(
                9_007_199_254_740_993,
                Timebase::new(1, 90_000),
            ))
            .text("caption");
        let owned_segment = observation.to_text_segment(0).unwrap();
        let record = TextSegmentRecord::from_segment("stream", &owned_segment.as_segment());
        let recorded_timestamp = record.timestamp.unwrap();
        assert_eq!(recorded_timestamp.pts, 9_007_199_254_740_993);
        assert_eq!(recorded_timestamp.timebase_num, 1);
        assert_eq!(recorded_timestamp.timebase_den, 90_000);

        let frame = FramePositionRecord::from(position(9));
        assert_eq!(frame.frame_index, 9);
        assert_eq!(
            PixelFormatRecord::from(PixelFormat::Rgb24),
            PixelFormatRecord::Rgb24
        );
        assert_eq!(
            AudioSampleFormatRecord::from(AudioSampleFormat::F32),
            AudioSampleFormatRecord::F32
        );
        assert_eq!(
            BoundingBoxRecord::from(BoundingBox::new(1, 2, 3, 4).unwrap()).width,
            3
        );
        assert_eq!(
            ObservationKindRecord::from(ObservationKind::Custom("pose".to_string())),
            ObservationKindRecord::Custom("pose".to_string())
        );
    }

    #[test]
    fn records_media_without_payload_bytes() {
        let pixels = [1_u8; 12];
        let frame = VideoFrame::packed(position(1), 2, 2, PixelFormat::Rgb24, &pixels, 6).unwrap();
        let record = VideoFrameRecord::from_frame("video:0", 1, &frame);
        assert_eq!(record.bytes, 12);
        assert_eq!(record.width, 2);

        let audio_buffer = AudioBuffer::F32(vec![0.0, 1.0, 0.5, -0.5]);
        let audio = AudioFrame::new(
            Timestamp::new(0, Timebase::new(1, 48_000)),
            48_000,
            2,
            &audio_buffer,
        )
        .unwrap();
        let record = AudioFrameRecord::from_frame("audio:0", 0, &audio);
        assert_eq!(record.samples_per_channel, 2);
        assert_eq!(record.bytes, 16);
    }
}
