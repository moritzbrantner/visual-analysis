//! What a probed input contains, and the choice of one of its audio streams.

use std::path::PathBuf;

use num_rational::Rational64;
use video_analysis_ingest::SourceMode;

use crate::error::FfmpegError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// A typed way to identify an audio stream.
pub enum AudioStreamSelection {
    /// Zero-based ordinal among audio streams (`0:a:N` in FFmpeg syntax).
    AudioOrdinal(usize),
    /// Global container stream index, useful for validating inventory-driven choices.
    GlobalStreamIndex(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Reason an audio stream selection could not be resolved.
pub enum AudioStreamSelectionErrorReason {
    /// The input contains no audio streams.
    NoAudioStreams,
    /// The requested ordinal or global index is not present.
    OutOfRange,
    /// The requested global stream exists but is not audio.
    NotAudio,
}

#[derive(Debug, Clone, PartialEq, Eq)]
/// Media type reported for an FFprobe stream.
pub enum MediaType {
    /// Video stream.
    Video,
    /// Audio stream.
    Audio,
    /// Subtitle stream.
    Subtitle,
    /// Data stream.
    Data,
    /// Attachment stream.
    Attachment,
    /// A stream type not recognized by this crate version.
    Unknown(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
/// Typed FFprobe metadata for one media stream.
pub struct MediaStream {
    /// Global stream index within the input container.
    pub index: u32,
    /// Media type reported by FFprobe.
    pub media_type: MediaType,
    /// Zero-based ordinal among audio streams, when this is an audio stream.
    pub audio_stream_ordinal: Option<usize>,
    /// Codec name, when reported.
    pub codec: Option<String>,
    /// Channel count for audio streams, when reported.
    pub channels: Option<u16>,
    /// Sample rate in hertz for audio streams, when reported.
    pub sample_rate: Option<u32>,
    /// Language tag, when reported.
    pub language: Option<String>,
    /// Whether FFmpeg marks this stream as the default, when reported.
    pub default_disposition: Option<bool>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
/// Typed inventory of every stream reported by FFprobe.
pub struct MediaStreamInventory {
    /// Streams in FFprobe order.
    pub streams: Vec<MediaStream>,
}

/// Resolves and validates an audio stream selection against a probed inventory.
pub fn validate_audio_stream_selection(
    inventory: &MediaStreamInventory,
    selection: AudioStreamSelection,
) -> std::result::Result<&MediaStream, FfmpegError> {
    let selected = match selection {
        AudioStreamSelection::AudioOrdinal(ordinal) => {
            if !inventory
                .streams
                .iter()
                .any(|stream| stream.media_type == MediaType::Audio)
            {
                return Err(invalid_audio_stream_selection(
                    inventory,
                    selection,
                    AudioStreamSelectionErrorReason::NoAudioStreams,
                ));
            }
            inventory
                .streams
                .iter()
                .find(|stream| stream.audio_stream_ordinal == Some(ordinal))
        }
        AudioStreamSelection::GlobalStreamIndex(index) => {
            let stream = inventory
                .streams
                .iter()
                .find(|stream| stream.index == index);
            if stream.is_some_and(|stream| stream.media_type != MediaType::Audio) {
                return Err(invalid_audio_stream_selection(
                    inventory,
                    selection,
                    AudioStreamSelectionErrorReason::NotAudio,
                ));
            }
            stream
        }
    };
    selected.ok_or_else(|| {
        invalid_audio_stream_selection(
            inventory,
            selection,
            AudioStreamSelectionErrorReason::OutOfRange,
        )
    })
}

fn invalid_audio_stream_selection(
    inventory: &MediaStreamInventory,
    selection: AudioStreamSelection,
    reason: AudioStreamSelectionErrorReason,
) -> FfmpegError {
    FfmpegError::InvalidAudioStreamSelection {
        selection,
        reason,
        available_streams: inventory.clone(),
    }
}

#[derive(Debug, Clone)]
/// Data type for video metadata.
pub struct VideoMetadata {
    /// The input value.
    pub input: String,
    /// Filesystem path for this value.
    pub path: Option<PathBuf>,
    /// The mode value.
    pub mode: SourceMode,
    /// Display width in pixels, after the stream's rotation metadata is applied.
    pub width: u32,
    /// Display height in pixels, after the stream's rotation metadata is applied.
    pub height: u32,
    /// The frame rate value.
    pub frame_rate: Rational64,
    /// Duration in seconds.
    pub duration_seconds: Option<f64>,
}

#[derive(Debug, Clone)]
/// Data type for audio metadata.
pub struct AudioMetadata {
    /// The input value.
    pub input: String,
    /// Filesystem path for this value.
    pub path: Option<PathBuf>,
    /// The mode value.
    pub mode: SourceMode,
    /// Sample rate in hertz.
    pub sample_rate: u32,
    /// Number of audio channels.
    pub channels: u16,
    /// Duration in seconds.
    pub duration_seconds: Option<f64>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::probe::parse_stream_inventory;

    #[test]
    fn stream_inventory_parses_all_media_and_assigns_audio_ordinals() {
        let inventory = parse_stream_inventory(
        r#"{"streams":[
                {"index":0,"codec_name":"h264","codec_type":"video","disposition":{"default":1}},
                {"index":1,"codec_name":"aac","codec_type":"audio","sample_rate":"48000","channels":2,"tags":{"language":"eng"},"disposition":{"default":1}},
                {"index":2,"codec_name":"subrip","codec_type":"subtitle"},
                {"index":3,"codec_name":"opus","codec_type":"audio","sample_rate":"24000","channels":1,"tags":{"language":"deu"},"disposition":{"default":0}}
            ]}"#,
    )
    .unwrap();

        assert_eq!(inventory.streams.len(), 4);
        assert_eq!(inventory.streams[0].media_type, MediaType::Video);
        assert_eq!(inventory.streams[0].audio_stream_ordinal, None);
        assert_eq!(inventory.streams[1].audio_stream_ordinal, Some(0));
        assert_eq!(inventory.streams[1].sample_rate, Some(48_000));
        assert_eq!(inventory.streams[1].channels, Some(2));
        assert_eq!(inventory.streams[1].language.as_deref(), Some("eng"));
        assert_eq!(inventory.streams[1].default_disposition, Some(true));
        assert_eq!(inventory.streams[2].media_type, MediaType::Subtitle);
        assert_eq!(inventory.streams[3].audio_stream_ordinal, Some(1));
        assert_eq!(inventory.streams[3].default_disposition, Some(false));
    }

    #[test]
    fn audio_stream_selection_resolves_audio_ordinals() {
        let inventory = parse_stream_inventory(
            r#"{"streams":[
                {"index":0,"codec_type":"video"},
                {"index":1,"codec_type":"audio","sample_rate":"48000","channels":1},
                {"index":2,"codec_type":"audio","sample_rate":"24000","channels":2}
            ]}"#,
        )
        .unwrap();

        let selected =
            validate_audio_stream_selection(&inventory, AudioStreamSelection::AudioOrdinal(1))
                .unwrap();

        assert_eq!(selected.index, 2);
        assert_eq!(selected.audio_stream_ordinal, Some(1));
    }

    #[test]
    fn invalid_audio_stream_selections_are_typed_and_retain_inventory() {
        let inventory = parse_stream_inventory(
            r#"{"streams":[
                {"index":0,"codec_type":"video"},
                {"index":1,"codec_type":"audio","sample_rate":"48000","channels":1}
            ]}"#,
        )
        .unwrap();

        for (selection, expected_reason) in [
            (
                AudioStreamSelection::AudioOrdinal(2),
                AudioStreamSelectionErrorReason::OutOfRange,
            ),
            (
                AudioStreamSelection::GlobalStreamIndex(0),
                AudioStreamSelectionErrorReason::NotAudio,
            ),
        ] {
            let error = validate_audio_stream_selection(&inventory, selection).unwrap_err();
            let FfmpegError::InvalidAudioStreamSelection {
                reason,
                available_streams,
                ..
            } = error
            else {
                panic!("expected typed selection error");
            };
            assert_eq!(reason, expected_reason);
            assert_eq!(available_streams, inventory);
        }

        let no_audio =
            parse_stream_inventory(r#"{"streams":[{"index":0,"codec_type":"video"}]}"#).unwrap();
        let error =
            validate_audio_stream_selection(&no_audio, AudioStreamSelection::AudioOrdinal(0))
                .unwrap_err();
        assert!(matches!(
            error,
            FfmpegError::InvalidAudioStreamSelection {
                reason: AudioStreamSelectionErrorReason::NoAudioStreams,
                ..
            }
        ));
    }
}
