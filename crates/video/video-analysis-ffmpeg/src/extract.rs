//! Extracts a WAV file from a media file.

use std::path::{Path, PathBuf};
use std::process::Command;

use video_analysis_core::{DetectError, Result};

use crate::runtime::{reject_native_runtime, FfmpegRuntimeOptions};

/// Returns extract wav.
pub fn extract_wav(
    media_path: impl AsRef<Path>,
    output_path: impl AsRef<Path>,
    sample_rate: u32,
) -> Result<PathBuf> {
    extract_wav_with_runtime(
        media_path,
        output_path,
        sample_rate,
        &FfmpegRuntimeOptions::command(),
    )
}

/// Returns extract wav using explicit runtime options.
pub fn extract_wav_with_runtime(
    media_path: impl AsRef<Path>,
    output_path: impl AsRef<Path>,
    sample_rate: u32,
    runtime: &FfmpegRuntimeOptions,
) -> Result<PathBuf> {
    reject_native_runtime(runtime)?;
    if sample_rate == 0 {
        return Err(DetectError::InvalidArgument(
            "sample_rate must be positive".to_string(),
        ));
    }
    let media_path = media_path.as_ref();
    let output_path = output_path.as_ref();
    if let Some(parent) = output_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let status = Command::new("ffmpeg")
        .arg("-y")
        .arg("-v")
        .arg("error")
        .arg("-i")
        .arg(media_path)
        .arg("-vn")
        .arg("-ac")
        .arg("1")
        .arg("-ar")
        .arg(sample_rate.to_string())
        .arg("-f")
        .arg("wav")
        .arg(output_path)
        .status()?;
    if !status.success() {
        return Err(DetectError::Source(format!(
            "ffmpeg failed to extract {sample_rate} Hz WAV audio"
        )));
    }
    Ok(output_path.to_path_buf())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_only_operations_reject_native_runtime_before_spawning() {
        let native_extract = extract_wav_with_runtime(
            "missing-input.mp4",
            "missing-output.wav",
            16_000,
            &FfmpegRuntimeOptions::native(),
        )
        .unwrap_err();
        assert!(matches!(native_extract, DetectError::InvalidArgument(_)));

        let zero_sample_rate = extract_wav_with_runtime(
            "missing-input.mp4",
            "missing-output.wav",
            0,
            &FfmpegRuntimeOptions::command(),
        )
        .unwrap_err();
        assert!(matches!(zero_sample_rate, DetectError::InvalidArgument(_)));
    }
}
