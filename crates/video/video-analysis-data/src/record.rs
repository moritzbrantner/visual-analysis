//! Records of every media kind, borrowed from their source.

use std::mem;

use video_analysis_core::{AudioBuffer, AudioFrame, TextSegment, Timestamp, VideoFrame};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
/// Variants describing data stream kind.
pub enum DataStreamKind {
    /// The video variant.
    Video,
    /// The audio variant.
    Audio,
    /// The text variant.
    Text,
    /// The number variant.
    Number,
    /// The vector variant.
    Vector,
    /// The custom variant.
    Custom,
}

#[derive(Debug, Clone, Copy, PartialEq)]
/// Variants describing data payload.
pub enum DataPayload<'a> {
    /// The video variant.
    Video {
        /// Width in pixels.
        width: u32,
        /// Height in pixels.
        height: u32,
        /// Byte count associated with this variant.
        bytes: usize,
    },
    /// The audio variant.
    Audio {
        /// Sample rate in hertz.
        sample_rate: u32,
        /// Number of audio channels.
        channels: u16,
        /// The samples per channel value for this variant.
        samples_per_channel: usize,
        /// Byte count associated with this variant.
        bytes: usize,
    },
    /// The text variant.
    Text {
        /// Text associated with this variant.
        text: &'a str,
    },
    /// The number variant.
    Number(f64),
    /// The vector variant.
    Vector(&'a [f32]),
    /// The custom variant.
    Custom {
        /// Label associated with this variant.
        label: &'a str,
        /// Byte count associated with this variant.
        bytes: usize,
    },
}

impl DataPayload<'_> {
    /// Returns estimated bytes.
    pub fn estimated_bytes(&self) -> usize {
        match self {
            Self::Video { bytes, .. } => *bytes,
            Self::Audio { bytes, .. } => *bytes,
            Self::Text { text } => text.len(),
            Self::Number(_) => mem::size_of::<f64>(),
            Self::Vector(values) => mem::size_of_val(*values),
            Self::Custom { bytes, .. } => *bytes,
        }
    }

    /// Returns kind.
    pub fn kind(&self) -> DataStreamKind {
        match self {
            Self::Video { .. } => DataStreamKind::Video,
            Self::Audio { .. } => DataStreamKind::Audio,
            Self::Text { .. } => DataStreamKind::Text,
            Self::Number(_) => DataStreamKind::Number,
            Self::Vector(_) => DataStreamKind::Vector,
            Self::Custom { .. } => DataStreamKind::Custom,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
/// Data type for data record.
pub struct DataRecord<'a> {
    /// The stream identifier value.
    pub stream_id: &'a str,
    /// The sequence value.
    pub sequence: u64,
    /// Timestamp associated with this value.
    pub timestamp: Option<Timestamp>,
    /// The payload value.
    pub payload: DataPayload<'a>,
}

impl<'a> DataRecord<'a> {
    /// Returns video frame.
    pub fn video_frame(stream_id: &'a str, sequence: u64, frame: &VideoFrame<'_>) -> Self {
        Self {
            stream_id,
            sequence,
            timestamp: Some(frame.position.timestamp),
            payload: DataPayload::Video {
                width: frame.width,
                height: frame.height,
                bytes: frame.stride * frame.height as usize,
            },
        }
    }

    /// Returns audio frame.
    pub fn audio_frame(stream_id: &'a str, sequence: u64, frame: &AudioFrame<'_>) -> Self {
        Self {
            stream_id,
            sequence,
            timestamp: Some(frame.timestamp),
            payload: DataPayload::Audio {
                sample_rate: frame.sample_rate,
                channels: frame.channels,
                samples_per_channel: frame.samples_per_channel(),
                bytes: audio_buffer_bytes(frame.data),
            },
        }
    }

    /// Returns text segment.
    pub fn text_segment(stream_id: &'a str, segment: &TextSegment<'a>) -> Self {
        Self {
            stream_id,
            sequence: segment.segment_index,
            // text-core 0.1.x uses media-core 0.1 timestamp types.
            // Preserve integer PTS/timebase when entering our 0.2 data model.
            timestamp: segment.timestamp.map(|timestamp| {
                Timestamp::new(
                    timestamp.pts,
                    video_analysis_core::Timebase::new(
                        timestamp.timebase.num,
                        timestamp.timebase.den,
                    ),
                )
            }),
            payload: DataPayload::Text { text: segment.text },
        }
    }

    /// Returns number.
    pub fn number(
        stream_id: &'a str,
        sequence: u64,
        timestamp: Option<Timestamp>,
        value: f64,
    ) -> Self {
        Self {
            stream_id,
            sequence,
            timestamp,
            payload: DataPayload::Number(value),
        }
    }

    /// Returns vector.
    pub fn vector(
        stream_id: &'a str,
        sequence: u64,
        timestamp: Option<Timestamp>,
        values: &'a [f32],
    ) -> Self {
        Self {
            stream_id,
            sequence,
            timestamp,
            payload: DataPayload::Vector(values),
        }
    }

    /// Returns custom.
    pub fn custom(
        stream_id: &'a str,
        sequence: u64,
        timestamp: Option<Timestamp>,
        label: &'a str,
        bytes: usize,
    ) -> Self {
        Self {
            stream_id,
            sequence,
            timestamp,
            payload: DataPayload::Custom { label, bytes },
        }
    }

    /// Returns kind.
    pub fn kind(&self) -> DataStreamKind {
        self.payload.kind()
    }

    /// Returns estimated bytes.
    pub fn estimated_bytes(&self) -> usize {
        self.payload.estimated_bytes()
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
    use video_analysis_core::{FramePosition, OwnedTextSegment, PixelFormat, Timebase};

    use crate::aggregator::BucketAggregator;
    use crate::bucket::BucketConfig;
    use crate::test_support::ts;

    #[test]
    fn core_sample_adapters_track_payload_summaries_without_copying_data() {
        let position = FramePosition {
            frame_index: 4,
            timestamp: ts(4),
        };
        let pixels = [0_u8; 12];
        let frame = VideoFrame::packed(position, 2, 2, PixelFormat::Rgb24, &pixels, 6).unwrap();
        let audio_buffer = AudioBuffer::F32(vec![0.0, 1.0, 0.5, -0.5]);
        let audio = AudioFrame::new(ts(5), 48_000, 2, &audio_buffer).unwrap();
        let text = OwnedTextSegment::new(7, "hello large world");

        let mut aggregator = BucketAggregator::new(BucketConfig::record_count(3).unwrap()).unwrap();
        assert!(aggregator
            .push(DataRecord::video_frame("video:0", 4, &frame))
            .unwrap()
            .is_empty());
        assert!(aggregator
            .push(DataRecord::audio_frame("audio:0", 0, &audio))
            .unwrap()
            .is_empty());
        let completed = aggregator
            .push(DataRecord::text_segment("text:0", &text.as_segment()))
            .unwrap();

        let bucket = &completed[0];
        assert_eq!(bucket.streams["video:0"].video.pixels, 4);
        assert_eq!(bucket.streams["audio:0"].audio.samples_per_channel, 2);
        assert_eq!(bucket.streams["text:0"].text.words, 3);
        assert_eq!(
            bucket.estimated_bytes,
            12 + 16 + "hello large world".len() as u64
        );
    }

    #[test]
    fn text_record_preserves_exact_timestamp_across_media_versions() {
        let source_timestamp = Timestamp::new(9_007_199_254_740_993, Timebase::new(1, 90_000));
        let segment = video_analysis_core::Observation::new(
            "ocr",
            video_analysis_core::ObservationKind::Text,
        )
        .at_timestamp(source_timestamp)
        .text("subtitle")
        .to_text_segment(7)
        .unwrap();
        let record = DataRecord::text_segment("text", &segment.as_segment());
        assert_eq!(record.timestamp, Some(source_timestamp));
    }
}
