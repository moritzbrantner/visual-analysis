//! Which FFmpeg runtime to use and whether its tools are installed.

use std::process::{Command, Stdio};

use video_analysis_core::{DetectError, Result};

#[derive(Debug, Clone, Default)]
/// Runtime backend used by FFmpeg integration APIs.
pub enum FfmpegRuntimeBackend {
    /// Native `ffmpeg-next` backend.
    Native,
    /// External `ffmpeg`/`ffprobe` command backend.
    #[default]
    Command,
}

#[derive(Debug, Clone, Default)]
/// Runtime options for FFmpeg integration APIs.
pub struct FfmpegRuntimeOptions {
    /// Backend selection.
    pub backend: FfmpegRuntimeBackend,
}

impl FfmpegRuntimeOptions {
    /// Returns command runtime options.
    pub fn command() -> Self {
        Self {
            backend: FfmpegRuntimeBackend::Command,
        }
    }

    /// Returns native runtime options.
    pub fn native() -> Self {
        Self {
            backend: FfmpegRuntimeBackend::Native,
        }
    }
}

/// Returns whether is FFmpeg available.
pub fn is_ffmpeg_available() -> bool {
    Command::new("ffmpeg")
        .arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

/// Returns whether is ffprobe available.
pub fn is_ffprobe_available() -> bool {
    Command::new("ffprobe")
        .arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

pub(crate) fn reject_native_runtime(runtime: &FfmpegRuntimeOptions) -> Result<()> {
    if matches!(runtime.backend, FfmpegRuntimeBackend::Native) {
        return Err(DetectError::InvalidArgument(
            "ffmpeg-native runtime is available for probing in this build; decode/extract still uses the command backend"
                .to_string(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use video_analysis_core::PixelFormat;

    use crate::audio_source::FfmpegAudioSourceOptions;
    use crate::video_source::FfmpegSourceOptions;

    #[test]
    fn runtime_option_builders_select_expected_backends() {
        assert!(matches!(
            FfmpegRuntimeOptions::default().backend,
            FfmpegRuntimeBackend::Command
        ));
        assert!(matches!(
            FfmpegSourceOptions::live()
                .extra_input_arg("-nostdin")
                .extra_output_arg("-vf")
                .extra_output_arg("scale=320:-2")
                .resize_width(320)
                .output_dimensions(320, 180)
                .runtime(FfmpegRuntimeOptions::native())
                .runtime
                .backend,
            FfmpegRuntimeBackend::Native
        ));
        assert_eq!(
            FfmpegSourceOptions::recorded()
                .extra_output_arg("-vf")
                .extra_output_arg("scale=320:-2")
                .extra_output_args,
            vec!["-vf".to_string(), "scale=320:-2".to_string()]
        );
        assert_eq!(
            FfmpegSourceOptions::recorded()
                .resize_width(320)
                .resize_width,
            Some(320)
        );
        assert_eq!(
            FfmpegSourceOptions::recorded()
                .pixel_format(PixelFormat::Bgr24)
                .pixel_format,
            PixelFormat::Bgr24
        );
        assert!(matches!(
            FfmpegAudioSourceOptions::recorded()
                .samples_per_chunk(0)
                .runtime(FfmpegRuntimeOptions::native())
                .runtime
                .backend,
            FfmpegRuntimeBackend::Native
        ));
        assert_eq!(
            FfmpegAudioSourceOptions::recorded()
                .samples_per_chunk(0)
                .samples_per_chunk,
            1
        );
        assert_eq!(
            FfmpegAudioSourceOptions::recorded()
                .audio_stream_index(1)
                .audio_stream_index,
            Some(1)
        );
    }
}
