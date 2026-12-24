//! Decodes audio frames from an FFmpeg process.

use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};

use video_analysis_core::{
    AudioBuffer, AudioSampleFormat, DetectError, OwnedAudioFrame, Result, Timebase, Timestamp,
};
use video_analysis_ingest::{
    AudioFrameSource, AudioStreamInfo, MediaSample, MediaSource, MediaSourceInfo, SourceMode,
};

use crate::decoder_process::DecoderProcess;
use crate::error::{into_detect_error, FfmpegError};
use crate::media::AudioMetadata;
use crate::probe::probe_selected_audio_input;
use crate::runtime::{FfmpegRuntimeBackend, FfmpegRuntimeOptions};

#[derive(Debug, Clone)]
/// Data type for FFmpeg audio source options.
pub struct FfmpegAudioSourceOptions {
    /// The mode value.
    pub mode: SourceMode,
    /// The realtime value.
    pub realtime: bool,
    /// The samples per chunk value.
    pub samples_per_chunk: usize,
    /// The extra input args value.
    pub extra_input_args: Vec<String>,
    /// Zero-based ordinal of the audio stream to decode.
    ///
    /// When omitted, FFmpeg's existing first-audio-stream behavior is retained.
    pub audio_stream_index: Option<usize>,
    /// Runtime options.
    pub runtime: FfmpegRuntimeOptions,
}

impl FfmpegAudioSourceOptions {
    /// Returns recorded.
    pub fn recorded() -> Self {
        Self {
            mode: SourceMode::Recorded,
            realtime: false,
            samples_per_chunk: 1024,
            extra_input_args: Vec::new(),
            audio_stream_index: None,
            runtime: FfmpegRuntimeOptions::command(),
        }
    }

    /// Returns live.
    pub fn live() -> Self {
        Self {
            mode: SourceMode::Live,
            realtime: true,
            samples_per_chunk: 1024,
            extra_input_args: Vec::new(),
            audio_stream_index: None,
            runtime: FfmpegRuntimeOptions::command(),
        }
    }

    /// Returns samples per chunk.
    pub fn samples_per_chunk(mut self, samples: usize) -> Self {
        self.samples_per_chunk = samples.max(1);
        self
    }

    /// Returns extra input arg.
    pub fn extra_input_arg(mut self, arg: impl Into<String>) -> Self {
        self.extra_input_args.push(arg.into());
        self
    }

    /// Selects a zero-based audio-stream ordinal for decoding.
    pub fn audio_stream_index(mut self, index: usize) -> Self {
        self.audio_stream_index = Some(index);
        self
    }

    /// Returns runtime.
    pub fn runtime(mut self, runtime: FfmpegRuntimeOptions) -> Self {
        self.runtime = runtime;
        self
    }
}

/// Data type for FFmpeg audio source.
pub struct FfmpegAudioSource {
    metadata: AudioMetadata,
    source_info: MediaSourceInfo,
    process: DecoderProcess,
    next_sample_index: u64,
    samples_per_chunk: usize,
}

impl FfmpegAudioSource {
    /// Returns open.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_path_with_options(path, FfmpegAudioSourceOptions::recorded())
    }

    /// Returns open path with options.
    pub fn open_path_with_options(
        path: impl AsRef<Path>,
        options: FfmpegAudioSourceOptions,
    ) -> Result<Self> {
        Self::open_path_with_options_checked(path, options).map_err(into_detect_error)
    }

    /// Opens a path while preserving typed FFprobe and stream-selection errors.
    pub fn open_path_with_options_checked(
        path: impl AsRef<Path>,
        options: FfmpegAudioSourceOptions,
    ) -> std::result::Result<Self, FfmpegError> {
        let path = path.as_ref().to_path_buf();
        let input = path.to_string_lossy().into_owned();
        let metadata = probe_selected_audio_input(
            &input,
            Some(path),
            options.mode,
            &options.runtime,
            options.audio_stream_index,
        )?;
        Self::spawn(input, metadata, options)
    }

    /// Returns open input.
    pub fn open_input(input: impl Into<String>) -> Result<Self> {
        Self::open_input_with_options(input, FfmpegAudioSourceOptions::recorded())
    }

    /// Returns open live.
    pub fn open_live(input: impl Into<String>) -> Result<Self> {
        Self::open_input_with_options(input, FfmpegAudioSourceOptions::live())
    }

    /// Returns open input with options.
    pub fn open_input_with_options(
        input: impl Into<String>,
        options: FfmpegAudioSourceOptions,
    ) -> Result<Self> {
        Self::open_input_with_options_checked(input, options).map_err(into_detect_error)
    }

    /// Opens an input while preserving typed FFprobe and stream-selection errors.
    pub fn open_input_with_options_checked(
        input: impl Into<String>,
        options: FfmpegAudioSourceOptions,
    ) -> std::result::Result<Self, FfmpegError> {
        let input = input.into();
        let metadata = probe_selected_audio_input(
            &input,
            None,
            options.mode,
            &options.runtime,
            options.audio_stream_index,
        )?;
        Self::spawn(input, metadata, options)
    }

    fn spawn(
        input: String,
        metadata: AudioMetadata,
        options: FfmpegAudioSourceOptions,
    ) -> std::result::Result<Self, FfmpegError> {
        if matches!(options.runtime.backend, FfmpegRuntimeBackend::Native) {
            return Err(FfmpegError::UnsupportedRuntime {
                message: "ffmpeg-native runtime is available for probing in this build; decode/extract still uses the command backend".to_string(),
            });
        }
        let source_info = MediaSourceInfo {
            input: metadata.input.clone(),
            mode: metadata.mode,
            video: None,
            audio: vec![AudioStreamInfo {
                sample_rate: metadata.sample_rate,
                channels: metadata.channels,
                sample_format: AudioSampleFormat::F32,
            }],
            text: Vec::new(),
        };
        let selected_audio_stream = options.audio_stream_index.unwrap_or(0);
        let mut command = Command::new("ffmpeg");
        command
            .args(build_audio_ffmpeg_args(
                &input,
                &options,
                selected_audio_stream,
            ))
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let child = command.spawn().map_err(|err| FfmpegError::StartFailed {
            input: input.clone(),
            message: err.to_string(),
        })?;
        let process = DecoderProcess::new(child).map_err(|err| FfmpegError::StartFailed {
            input: input.clone(),
            message: err.to_string(),
        })?;
        Ok(Self {
            metadata,
            source_info,
            process,
            next_sample_index: 0,
            samples_per_chunk: options.samples_per_chunk.max(1),
        })
    }

    /// Returns metadata.
    pub fn metadata(&self) -> &AudioMetadata {
        &self.metadata
    }

    /// Returns source info.
    pub fn source_info(&self) -> &MediaSourceInfo {
        &self.source_info
    }

    fn read_next_audio_frame(&mut self) -> Result<Option<OwnedAudioFrame>> {
        let bytes_per_sample = std::mem::size_of::<f32>();
        let bytes_per_sample_frame = self.metadata.channels as usize * bytes_per_sample;
        let target_bytes = self.samples_per_chunk * bytes_per_sample_frame;
        let mut bytes = vec![0_u8; target_bytes];
        let mut offset = 0;
        while offset < target_bytes {
            match self.process.read(&mut bytes[offset..]) {
                Ok(0) if offset == 0 => return Ok(None),
                Ok(0) => break,
                Ok(read) => offset += read,
                Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
                Err(err) => return Err(DetectError::Io(err)),
            }
        }
        if offset % bytes_per_sample_frame != 0 {
            return Err(DetectError::Source(
                "ffmpeg ended in the middle of an audio sample frame".into(),
            ));
        }
        bytes.truncate(offset);
        if bytes.is_empty() {
            return Ok(None);
        }
        let samples = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect::<Vec<_>>();
        let timestamp = Timestamp::new(
            self.next_sample_index as i64,
            Timebase::new(1, self.metadata.sample_rate as i32),
        );
        let samples_per_channel = samples.len() / self.metadata.channels as usize;
        self.next_sample_index += samples_per_channel as u64;
        OwnedAudioFrame::new(
            timestamp,
            self.metadata.sample_rate,
            self.metadata.channels,
            AudioBuffer::F32(samples),
        )
        .map(Some)
    }
}

fn build_audio_ffmpeg_args(
    input: &str,
    options: &FfmpegAudioSourceOptions,
    selected_audio_stream: usize,
) -> Vec<String> {
    let mut args = vec!["-v".to_string(), "error".to_string()];
    if options.realtime {
        args.extend(
            ["-fflags", "nobuffer", "-flags", "low_delay"]
                .into_iter()
                .map(str::to_owned),
        );
    }
    args.extend(options.extra_input_args.iter().cloned());
    args.extend([
        "-i".to_string(),
        input.to_string(),
        "-map".to_string(),
        format!("0:a:{selected_audio_stream}"),
        "-vn".to_string(),
        "-f".to_string(),
        "f32le".to_string(),
        "-acodec".to_string(),
        "pcm_f32le".to_string(),
        "pipe:1".to_string(),
    ]);
    args
}

impl AudioFrameSource for FfmpegAudioSource {
    fn source_info(&self) -> &MediaSourceInfo {
        &self.source_info
    }

    fn next_audio_frame(&mut self) -> Result<Option<OwnedAudioFrame>> {
        self.read_next_audio_frame()
    }
}

impl MediaSource for FfmpegAudioSource {
    fn source_info(&self) -> &MediaSourceInfo {
        &self.source_info
    }

    fn next_sample(&mut self) -> Result<Option<MediaSample>> {
        self.read_next_audio_frame()
            .map(|frame| frame.map(MediaSample::Audio))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "ffmpeg-tests")]
    use crate::media::{AudioStreamSelection, AudioStreamSelectionErrorReason};
    #[cfg(feature = "ffmpeg-tests")]
    use crate::runtime::{is_ffmpeg_available, is_ffprobe_available};
    #[cfg(feature = "ffmpeg-tests")]
    use crate::test_media::{
        write_test_audio, write_two_audio_stream_test_media, write_two_scene_test_video,
    };

    #[test]
    fn audio_decode_map_is_an_output_option_after_the_input() {
        let options = FfmpegAudioSourceOptions::recorded()
            .extra_input_arg("-nostdin")
            .audio_stream_index(2);
        let args = build_audio_ffmpeg_args("input.mkv", &options, 2);

        let input_position = args.iter().position(|arg| arg == "-i").unwrap();
        let input_path_position = args.iter().position(|arg| arg == "input.mkv").unwrap();
        let map_position = args.iter().position(|arg| arg == "-map").unwrap();
        assert!(args.iter().position(|arg| arg == "-nostdin").unwrap() < input_position);
        assert_eq!(input_path_position, input_position + 1);
        assert!(map_position > input_path_position);
        assert_eq!(args[map_position + 1], "0:a:2");
    }

    #[test]
    #[cfg(feature = "ffmpeg-tests")]
    fn decodes_default_and_each_explicit_audio_stream() {
        use video_analysis_ingest::AudioFrameSource;

        if !(is_ffmpeg_available() && is_ffprobe_available()) {
            eprintln!("skipping FFmpeg test because ffmpeg/ffprobe is unavailable");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("two-audio-streams.mkv");
        write_two_audio_stream_test_media(&path).unwrap();

        for (selection, expected_sample_rate) in
            [(None, 48_000), (Some(0), 48_000), (Some(1), 24_000)]
        {
            let mut options = FfmpegAudioSourceOptions::recorded().samples_per_chunk(256);
            if let Some(selection) = selection {
                options = options.audio_stream_index(selection);
            }
            let mut source =
                FfmpegAudioSource::open_path_with_options_checked(&path, options).unwrap();
            assert_eq!(source.metadata().sample_rate, expected_sample_rate);
            let frame = source.next_audio_frame().unwrap().unwrap();
            assert_eq!(frame.sample_rate, expected_sample_rate);
            assert!(frame.samples_per_channel() > 0);
        }
    }

    #[test]
    #[cfg(feature = "ffmpeg-tests")]
    fn explicit_invalid_audio_ordinal_fails_with_inventory_before_decode() {
        if !(is_ffmpeg_available() && is_ffprobe_available()) {
            eprintln!("skipping FFmpeg test because ffmpeg/ffprobe is unavailable");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("two-audio-streams.mkv");
        write_two_audio_stream_test_media(&path).unwrap();

        let error = FfmpegAudioSource::open_path_with_options_checked(
            &path,
            FfmpegAudioSourceOptions::recorded().audio_stream_index(2),
        )
        .err()
        .expect("selection should fail before a source is spawned");
        let FfmpegError::InvalidAudioStreamSelection {
            selection,
            reason,
            available_streams,
        } = error
        else {
            panic!("expected typed selection error");
        };
        assert_eq!(selection, AudioStreamSelection::AudioOrdinal(2));
        assert_eq!(reason, AudioStreamSelectionErrorReason::OutOfRange);
        assert_eq!(available_streams.streams.len(), 3);
    }

    #[test]
    #[cfg(feature = "ffmpeg-tests")]
    fn explicit_audio_selection_reports_when_audio_is_absent() {
        if !(is_ffmpeg_available() && is_ffprobe_available()) {
            eprintln!("skipping FFmpeg test because ffmpeg/ffprobe is unavailable");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("video-only.mp4");
        write_two_scene_test_video(&path).unwrap();

        let error = FfmpegAudioSource::open_path_with_options_checked(
            &path,
            FfmpegAudioSourceOptions::recorded().audio_stream_index(0),
        )
        .err()
        .expect("selection should fail before a source is spawned");
        assert!(matches!(
            error,
            FfmpegError::InvalidAudioStreamSelection {
                reason: AudioStreamSelectionErrorReason::NoAudioStreams,
                ..
            }
        ));
    }

    #[test]
    #[cfg(feature = "ffmpeg-tests")]
    fn decodes_generated_audio() {
        use video_analysis_ingest::AudioFrameSource;

        if !(is_ffmpeg_available() && is_ffprobe_available()) {
            eprintln!("skipping FFmpeg test because ffmpeg/ffprobe is unavailable");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tone.wav");
        write_test_audio(&path).unwrap();
        let mut source = FfmpegAudioSource::open_path_with_options(
            &path,
            FfmpegAudioSourceOptions::recorded().samples_per_chunk(512),
        )
        .unwrap();
        assert_eq!(source.metadata().sample_rate, 48_000);
        assert_eq!(source.metadata().channels, 1);
        let mut count = 0;
        while let Some(frame) = source.next_audio_frame().unwrap() {
            assert_eq!(frame.sample_rate, 48_000);
            count += 1;
        }
        assert!(count > 0, "expected decoded audio frames");
    }
}
