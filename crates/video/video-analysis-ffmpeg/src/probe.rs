//! FFprobe calls and the parsing of their output.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::Command;

use num_rational::Rational64;
use video_analysis_ingest::SourceMode;

use crate::error::FfmpegError;
use crate::media::{
    validate_audio_stream_selection, AudioMetadata, AudioStreamSelection, MediaStream,
    MediaStreamInventory, MediaType, VideoMetadata,
};
use crate::runtime::{FfmpegRuntimeBackend, FfmpegRuntimeOptions};

/// Returns probe.
pub fn probe(path: impl AsRef<Path>) -> std::result::Result<VideoMetadata, FfmpegError> {
    probe_with_runtime(path, &FfmpegRuntimeOptions::command())
}

/// Returns probe using explicit runtime options.
pub fn probe_with_runtime(
    path: impl AsRef<Path>,
    runtime: &FfmpegRuntimeOptions,
) -> std::result::Result<VideoMetadata, FfmpegError> {
    probe_path_with_runtime(path, SourceMode::Recorded, runtime)
}

/// Returns probe input.
pub fn probe_input(input: impl AsRef<str>) -> std::result::Result<VideoMetadata, FfmpegError> {
    probe_input_with_ffprobe(input.as_ref(), None, SourceMode::Recorded)
}

/// Returns probe audio.
pub fn probe_audio(path: impl AsRef<Path>) -> std::result::Result<AudioMetadata, FfmpegError> {
    probe_audio_with_runtime(path, &FfmpegRuntimeOptions::command())
}

/// Returns audio probe using explicit runtime options.
pub fn probe_audio_with_runtime(
    path: impl AsRef<Path>,
    runtime: &FfmpegRuntimeOptions,
) -> std::result::Result<AudioMetadata, FfmpegError> {
    let path = path.as_ref().to_path_buf();
    let input = path.to_string_lossy().into_owned();
    probe_audio_input_with_runtime(&input, Some(path), SourceMode::Recorded, runtime)
}

/// Returns probe audio input.
pub fn probe_audio_input(
    input: impl AsRef<str>,
) -> std::result::Result<AudioMetadata, FfmpegError> {
    probe_audio_input_with_ffprobe(input.as_ref(), None, SourceMode::Recorded, 0)
}

/// Probes and returns a typed inventory of every stream in a media file.
pub fn probe_streams(
    path: impl AsRef<Path>,
) -> std::result::Result<MediaStreamInventory, FfmpegError> {
    let path = path.as_ref();
    probe_streams_input(path.to_string_lossy())
}

/// Probes and returns a typed inventory of every stream in a media input.
pub fn probe_streams_input(
    input: impl AsRef<str>,
) -> std::result::Result<MediaStreamInventory, FfmpegError> {
    let input = input.as_ref();
    let output = run_ffprobe(
        input,
        &[
            "-show_entries",
            "stream=index,codec_type,codec_name,channels,sample_rate:stream_tags=language:stream_disposition=default",
            "-of",
            "json",
        ],
    )?;
    parse_stream_inventory(&String::from_utf8_lossy(&output))
}

pub(crate) fn probe_path_with_runtime(
    path: impl AsRef<Path>,
    mode: SourceMode,
    runtime: &FfmpegRuntimeOptions,
) -> std::result::Result<VideoMetadata, FfmpegError> {
    let path = path.as_ref().to_path_buf();
    let input = path.to_string_lossy().into_owned();
    probe_input_with_runtime(&input, Some(path), mode, runtime)
}

fn probe_audio_input_with_runtime(
    input: &str,
    path: Option<PathBuf>,
    mode: SourceMode,
    runtime: &FfmpegRuntimeOptions,
) -> std::result::Result<AudioMetadata, FfmpegError> {
    probe_audio_input_with_runtime_and_ordinal(input, path, mode, runtime, 0)
}

fn probe_audio_input_with_runtime_and_ordinal(
    input: &str,
    path: Option<PathBuf>,
    mode: SourceMode,
    runtime: &FfmpegRuntimeOptions,
    audio_stream_ordinal: usize,
) -> std::result::Result<AudioMetadata, FfmpegError> {
    match runtime.backend {
        FfmpegRuntimeBackend::Command => {
            probe_audio_input_with_ffprobe(input, path, mode, audio_stream_ordinal)
        }
        FfmpegRuntimeBackend::Native => Err(native_runtime_unavailable(input)),
    }
}

pub(crate) fn probe_selected_audio_input(
    input: &str,
    path: Option<PathBuf>,
    mode: SourceMode,
    runtime: &FfmpegRuntimeOptions,
    audio_stream_index: Option<usize>,
) -> std::result::Result<AudioMetadata, FfmpegError> {
    let Some(audio_stream_index) = audio_stream_index else {
        return probe_audio_input_with_runtime(input, path, mode, runtime);
    };
    if matches!(runtime.backend, FfmpegRuntimeBackend::Native) {
        return Err(native_runtime_unavailable(input));
    }
    let inventory = probe_streams_input(input)?;
    validate_audio_stream_selection(
        &inventory,
        AudioStreamSelection::AudioOrdinal(audio_stream_index),
    )?;
    probe_audio_input_with_runtime_and_ordinal(input, path, mode, runtime, audio_stream_index)
}

pub(crate) fn probe_input_with_runtime(
    input: &str,
    path: Option<PathBuf>,
    mode: SourceMode,
    runtime: &FfmpegRuntimeOptions,
) -> std::result::Result<VideoMetadata, FfmpegError> {
    match runtime.backend {
        FfmpegRuntimeBackend::Command => probe_input_with_ffprobe(input, path, mode),
        FfmpegRuntimeBackend::Native => Err(native_runtime_unavailable(input)),
    }
}

fn probe_audio_input_with_ffprobe(
    input: &str,
    path: Option<PathBuf>,
    mode: SourceMode,
    audio_stream_ordinal: usize,
) -> std::result::Result<AudioMetadata, FfmpegError> {
    let output = run_ffprobe(
        input,
        &[
            "-select_streams",
            &format!("a:{audio_stream_ordinal}"),
            "-show_entries",
            "stream=sample_rate,channels,duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
        ],
    )?;
    let text = String::from_utf8_lossy(&output);
    let mut lines = text.lines();
    let sample_rate = parse_u32(lines.next(), "sample_rate")?;
    let channels = parse_u16(lines.next(), "channels")?;
    if sample_rate == 0 || channels == 0 {
        return Err(FfmpegError::InvalidMetadata(
            "audio sample_rate and channels must be positive".to_string(),
        ));
    }
    let duration_seconds = lines.next().and_then(|value| value.parse::<f64>().ok());
    Ok(AudioMetadata {
        input: input.to_string(),
        path,
        mode,
        sample_rate,
        channels,
        duration_seconds,
    })
}

fn probe_input_with_ffprobe(
    input: &str,
    path: Option<PathBuf>,
    mode: SourceMode,
) -> std::result::Result<VideoMetadata, FfmpegError> {
    let output = run_ffprobe(
        input,
        &[
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,avg_frame_rate,duration:stream_side_data=rotation",
            "-of",
            "default=noprint_wrappers=1",
        ],
    )?;
    let text = String::from_utf8_lossy(&output);
    let field = |name: &str| {
        text.lines()
            .filter_map(|line| line.split_once('='))
            .find_map(|(key, value)| (key == name).then_some(value))
    };
    let mut width = parse_u32(field("width"), "width")?;
    let mut height = parse_u32(field("height"), "height")?;
    let frame_rate = parse_rate(field("avg_frame_rate").unwrap_or_default())?;
    let duration_seconds = field("duration").and_then(|value| value.parse::<f64>().ok());
    // FFmpeg rotates decoded frames upright, so a quarter-turn display matrix swaps the
    // stored dimensions that FFprobe reports.
    let quarter_turn = field("rotation")
        .and_then(|value| value.parse::<f64>().ok())
        .is_some_and(|degrees| (degrees.rem_euclid(180.0) - 90.0).abs() < 1.0);
    if quarter_turn {
        std::mem::swap(&mut width, &mut height);
    }
    Ok(VideoMetadata {
        input: input.to_string(),
        path,
        mode,
        width,
        height,
        frame_rate,
        duration_seconds,
    })
}

fn native_runtime_unavailable(input: &str) -> FfmpegError {
    FfmpegError::ProbeFailed {
        input: input.to_string(),
        message: "ffmpeg-native feature is not enabled".to_string(),
    }
}

/// Runs `ffprobe -v error <args> <input>` and returns what it printed.
pub(crate) fn run_ffprobe(
    input: impl AsRef<OsStr>,
    args: &[&str],
) -> std::result::Result<Vec<u8>, FfmpegError> {
    let input = input.as_ref();
    let failed = |message: String| FfmpegError::ProbeFailed {
        input: input.to_string_lossy().into_owned(),
        message,
    };
    let output = Command::new("ffprobe")
        .args(["-v", "error"])
        .args(args)
        .arg(input)
        .output()
        .map_err(|error| failed(error.to_string()))?;
    if !output.status.success() {
        return Err(failed(
            String::from_utf8_lossy(&output.stderr).trim().to_string(),
        ));
    }
    Ok(output.stdout)
}

fn parse_u32(value: Option<&str>, name: &str) -> std::result::Result<u32, FfmpegError> {
    value
        .ok_or_else(|| FfmpegError::InvalidMetadata(format!("missing {name}")))?
        .parse::<u32>()
        .map_err(|err| FfmpegError::InvalidMetadata(format!("invalid {name}: {err}")))
}

fn parse_u16(value: Option<&str>, name: &str) -> std::result::Result<u16, FfmpegError> {
    value
        .ok_or_else(|| FfmpegError::InvalidMetadata(format!("missing {name}")))?
        .parse::<u16>()
        .map_err(|err| FfmpegError::InvalidMetadata(format!("invalid {name}: {err}")))
}

fn parse_rate(value: &str) -> std::result::Result<Rational64, FfmpegError> {
    let Some((num, den)) = value.split_once('/') else {
        return Err(FfmpegError::InvalidMetadata(format!(
            "invalid frame rate `{value}`"
        )));
    };
    let num = num
        .parse::<i64>()
        .map_err(|err| FfmpegError::InvalidMetadata(format!("invalid frame rate: {err}")))?;
    let den = den
        .parse::<i64>()
        .map_err(|err| FfmpegError::InvalidMetadata(format!("invalid frame rate: {err}")))?;
    if num <= 0 || den <= 0 {
        return Err(FfmpegError::InvalidMetadata(
            "frame rate must be positive".to_string(),
        ));
    }
    Ok(Rational64::new(num, den))
}

pub(crate) fn parse_stream_inventory(
    json: &str,
) -> std::result::Result<MediaStreamInventory, FfmpegError> {
    let value: serde_json::Value = serde_json::from_str(json)
        .map_err(|err| FfmpegError::InvalidMetadata(format!("invalid ffprobe JSON: {err}")))?;
    let streams = value
        .get("streams")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| FfmpegError::InvalidMetadata("missing streams array".to_string()))?;
    let mut audio_stream_ordinal = 0_usize;
    let streams = streams
        .iter()
        .map(|stream| {
            let index = stream
                .get("index")
                .and_then(serde_json::Value::as_u64)
                .and_then(|value| u32::try_from(value).ok())
                .ok_or_else(|| {
                    FfmpegError::InvalidMetadata("missing or invalid stream index".to_string())
                })?;
            let media_type = match stream
                .get("codec_type")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("unknown")
            {
                "video" => MediaType::Video,
                "audio" => MediaType::Audio,
                "subtitle" => MediaType::Subtitle,
                "data" => MediaType::Data,
                "attachment" => MediaType::Attachment,
                other => MediaType::Unknown(other.to_string()),
            };
            let ordinal = if media_type == MediaType::Audio {
                let ordinal = audio_stream_ordinal;
                audio_stream_ordinal += 1;
                Some(ordinal)
            } else {
                None
            };
            let sample_rate = stream
                .get("sample_rate")
                .and_then(serde_json::Value::as_str)
                .and_then(|value| value.parse::<u32>().ok());
            let channels = stream
                .get("channels")
                .and_then(serde_json::Value::as_u64)
                .and_then(|value| u16::try_from(value).ok());
            let language = stream
                .get("tags")
                .and_then(|tags| tags.get("language"))
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned);
            let default_disposition = stream
                .get("disposition")
                .and_then(|disposition| disposition.get("default"))
                .and_then(serde_json::Value::as_u64)
                .map(|value| value != 0);
            Ok(MediaStream {
                index,
                media_type,
                audio_stream_ordinal: ordinal,
                codec: stream
                    .get("codec_name")
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_owned),
                channels,
                sample_rate,
                language,
                default_disposition,
            })
        })
        .collect::<std::result::Result<Vec<_>, FfmpegError>>()?;
    Ok(MediaStreamInventory { streams })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "ffmpeg-tests")]
    use crate::runtime::{is_ffmpeg_available, is_ffprobe_available};
    #[cfg(feature = "ffmpeg-tests")]
    use crate::test_media::write_two_audio_stream_test_media;

    #[test]
    fn native_probe_runtime_reports_unavailable_backend_without_ffprobe() {
        let video = probe_with_runtime("missing-input.mp4", &FfmpegRuntimeOptions::native())
            .unwrap_err()
            .to_string();
        assert!(video.contains("ffmpeg-native feature is not enabled"));

        let audio = probe_audio_with_runtime("missing-input.wav", &FfmpegRuntimeOptions::native())
            .unwrap_err()
            .to_string();
        assert!(audio.contains("ffmpeg-native feature is not enabled"));
    }

    #[test]
    #[cfg(feature = "ffmpeg-tests")]
    fn probes_generated_two_audio_stream_inventory() {
        if !(is_ffmpeg_available() && is_ffprobe_available()) {
            eprintln!("skipping FFmpeg test because ffmpeg/ffprobe is unavailable");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("two-audio-streams.mkv");
        write_two_audio_stream_test_media(&path).unwrap();

        let inventory = probe_streams(&path).unwrap();
        assert_eq!(inventory.streams.len(), 3);
        assert_eq!(inventory.streams[0].media_type, MediaType::Video);
        assert_eq!(inventory.streams[1].audio_stream_ordinal, Some(0));
        assert_eq!(inventory.streams[1].sample_rate, Some(48_000));
        assert_eq!(inventory.streams[1].language.as_deref(), Some("eng"));
        assert_eq!(inventory.streams[1].default_disposition, Some(true));
        assert_eq!(inventory.streams[2].audio_stream_ordinal, Some(1));
        assert_eq!(inventory.streams[2].sample_rate, Some(24_000));
        assert_eq!(inventory.streams[2].language.as_deref(), Some("deu"));
        assert_eq!(inventory.streams[2].default_disposition, Some(false));
    }
}
