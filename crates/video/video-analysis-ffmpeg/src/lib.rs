#![doc = include_str!("../README.md")]

mod audio_source;
mod decoder_process;
mod error;
mod exact_frame_times;
mod extract;
mod files;
mod media;
mod probe;
mod runtime;
pub mod surface;
#[cfg(feature = "test-utils")]
mod test_media;
mod video_source;

pub use audio_source::{FfmpegAudioSource, FfmpegAudioSourceOptions};
pub use error::FfmpegError;
pub use extract::{extract_wav, extract_wav_with_runtime};
pub use files::{ensure_parent_dir, touch_text};
pub use media::{
    validate_audio_stream_selection, AudioMetadata, AudioStreamSelection,
    AudioStreamSelectionErrorReason, MediaStream, MediaStreamInventory, MediaType, VideoMetadata,
};
pub use probe::{
    probe, probe_audio, probe_audio_input, probe_audio_with_runtime, probe_input, probe_streams,
    probe_streams_input, probe_with_runtime,
};
pub use runtime::{
    is_ffmpeg_available, is_ffprobe_available, FfmpegRuntimeBackend, FfmpegRuntimeOptions,
};
#[cfg(feature = "test-utils")]
pub use test_media::{
    write_test_audio, write_two_audio_stream_test_media, write_two_scene_test_video,
    write_vertical_test_video,
};
pub use video_source::{FfmpegSourceOptions, FfmpegVideoSource};
