//! Generated media files for tests.

use std::path::Path;
use std::process::Command;

use video_analysis_core::{DetectError, Result};

/// Writes two scene test video.
pub fn write_two_scene_test_video(path: impl AsRef<Path>) -> Result<()> {
    let path = path.as_ref();
    let status = Command::new("ffmpeg")
        .arg("-y")
        .arg("-v")
        .arg("error")
        .arg("-f")
        .arg("lavfi")
        .arg("-i")
        .arg("color=c=black:s=64x64:d=0.5:r=10")
        .arg("-f")
        .arg("lavfi")
        .arg("-i")
        .arg("color=c=white:s=64x64:d=0.5:r=10")
        .arg("-filter_complex")
        .arg("[0:v][1:v]concat=n=2:v=1:a=0")
        .arg("-pix_fmt")
        .arg("yuv420p")
        .arg(path)
        .status()?;
    if status.success() {
        Ok(())
    } else {
        Err(DetectError::Source(
            "ffmpeg failed to generate test video".to_string(),
        ))
    }
}

/// Writes vertical test video.
pub fn write_vertical_test_video(path: impl AsRef<Path>) -> Result<()> {
    let path = path.as_ref();
    let status = Command::new("ffmpeg")
        .arg("-y")
        .arg("-v")
        .arg("error")
        .arg("-f")
        .arg("lavfi")
        .arg("-i")
        .arg("testsrc=size=72x128:duration=0.4:rate=10")
        .arg("-pix_fmt")
        .arg("yuv420p")
        .arg(path)
        .status()?;
    if status.success() {
        Ok(())
    } else {
        Err(DetectError::Source(
            "ffmpeg failed to generate vertical test video".to_string(),
        ))
    }
}

/// Writes test audio.
pub fn write_test_audio(path: impl AsRef<Path>) -> Result<()> {
    let path = path.as_ref();
    let status = Command::new("ffmpeg")
        .arg("-y")
        .arg("-v")
        .arg("error")
        .arg("-f")
        .arg("lavfi")
        .arg("-i")
        .arg("sine=frequency=1000:duration=0.1:sample_rate=48000")
        .arg("-ac")
        .arg("1")
        .arg(path)
        .status()?;
    if status.success() {
        Ok(())
    } else {
        Err(DetectError::Source(
            "ffmpeg failed to generate test audio".to_string(),
        ))
    }
}

/// Writes a small Matroska file with video and two distinguishable audio streams.
pub fn write_two_audio_stream_test_media(path: impl AsRef<Path>) -> Result<()> {
    let path = path.as_ref();
    let status = Command::new("ffmpeg")
        .arg("-y")
        .arg("-v")
        .arg("error")
        .arg("-f")
        .arg("lavfi")
        .arg("-i")
        .arg("color=c=black:s=16x16:d=0.2:r=10")
        .arg("-f")
        .arg("lavfi")
        .arg("-i")
        .arg("sine=frequency=440:duration=0.2:sample_rate=48000")
        .arg("-f")
        .arg("lavfi")
        .arg("-i")
        .arg("sine=frequency=880:duration=0.2:sample_rate=24000")
        .arg("-map")
        .arg("0:v:0")
        .arg("-map")
        .arg("1:a:0")
        .arg("-map")
        .arg("2:a:0")
        .arg("-c:v")
        .arg("ffv1")
        .arg("-c:a")
        .arg("pcm_s16le")
        .arg("-metadata:s:a:0")
        .arg("language=eng")
        .arg("-metadata:s:a:1")
        .arg("language=deu")
        .arg("-disposition:a:0")
        .arg("default")
        .arg("-disposition:a:1")
        .arg("0")
        .arg(path)
        .status()?;
    if status.success() {
        Ok(())
    } else {
        Err(DetectError::Source(
            "ffmpeg failed to generate two-audio-stream test media".to_string(),
        ))
    }
}
