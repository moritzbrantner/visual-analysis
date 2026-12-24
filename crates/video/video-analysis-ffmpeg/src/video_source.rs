//! Decodes video frames from an FFmpeg process.

use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};

use num_rational::Rational64;
use video_analysis_core::{
    DetectError, FramePosition, OwnedVideoFrame, PixelFormat, Result, VideoSource,
};
use video_analysis_ingest::{
    MediaSample, MediaSource, MediaSourceInfo, SourceMode, VideoFrameSource, VideoStreamInfo,
};

use crate::decoder_process::DecoderProcess;
use crate::error::{into_detect_error, FfmpegError};
use crate::exact_frame_times::{probe_exact_frame_times, ExactFrameTimes};
use crate::media::VideoMetadata;
use crate::probe::{probe_input_with_runtime, probe_path_with_runtime};
use crate::runtime::{reject_native_runtime, FfmpegRuntimeOptions};

#[derive(Debug, Clone)]
/// Data type for FFmpeg source options.
pub struct FfmpegSourceOptions {
    /// The mode value.
    pub mode: SourceMode,
    /// The realtime value.
    pub realtime: bool,
    /// The extra input args value.
    pub extra_input_args: Vec<String>,
    /// The extra output args value.
    pub extra_output_args: Vec<String>,
    /// Resize output to this width while preserving aspect ratio.
    pub resize_width: Option<u32>,
    /// Output width override after output-side filters.
    pub output_width: Option<u32>,
    /// Output height override after output-side filters.
    pub output_height: Option<u32>,
    /// Runtime options.
    pub runtime: FfmpegRuntimeOptions,
    /// Packed video pixel format emitted by the rawvideo pipe.
    pub pixel_format: PixelFormat,
}

impl FfmpegSourceOptions {
    /// Returns recorded.
    pub fn recorded() -> Self {
        Self {
            mode: SourceMode::Recorded,
            realtime: false,
            extra_input_args: Vec::new(),
            extra_output_args: Vec::new(),
            resize_width: None,
            output_width: None,
            output_height: None,
            runtime: FfmpegRuntimeOptions::command(),
            pixel_format: PixelFormat::Rgb24,
        }
    }

    /// Returns live.
    pub fn live() -> Self {
        Self {
            mode: SourceMode::Live,
            realtime: true,
            extra_input_args: Vec::new(),
            extra_output_args: Vec::new(),
            resize_width: None,
            output_width: None,
            output_height: None,
            runtime: FfmpegRuntimeOptions::command(),
            pixel_format: PixelFormat::Rgb24,
        }
    }

    /// Returns extra input arg.
    pub fn extra_input_arg(mut self, arg: impl Into<String>) -> Self {
        self.extra_input_args.push(arg.into());
        self
    }

    /// Returns extra output arg.
    pub fn extra_output_arg(mut self, arg: impl Into<String>) -> Self {
        self.extra_output_args.push(arg.into());
        self
    }

    /// Returns resize width.
    pub fn resize_width(mut self, width: u32) -> Self {
        self.resize_width = Some(width);
        self
    }

    /// Returns output dimensions.
    pub fn output_dimensions(mut self, width: u32, height: u32) -> Self {
        self.output_width = Some(width);
        self.output_height = Some(height);
        self
    }

    /// Returns pixel format.
    pub fn pixel_format(mut self, pixel_format: PixelFormat) -> Self {
        self.pixel_format = pixel_format;
        self
    }

    /// Returns runtime.
    pub fn runtime(mut self, runtime: FfmpegRuntimeOptions) -> Self {
        self.runtime = runtime;
        self
    }
}

/// Data type for FFmpeg video source.
pub struct FfmpegVideoSource {
    metadata: VideoMetadata,
    source_info: MediaSourceInfo,
    process: DecoderProcess,
    next_frame_index: u64,
    frame_size: usize,
    exact_frame_times: Option<ExactFrameTimes>,
}

impl FfmpegVideoSource {
    /// Returns open.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_path_with_options(path, FfmpegSourceOptions::recorded())
    }

    /// Returns open path with options.
    pub fn open_path_with_options(
        path: impl AsRef<Path>,
        options: FfmpegSourceOptions,
    ) -> Result<Self> {
        Self::open_path_with_pts_mode(path, options, false)
    }

    /// Opt-in source preserving original integer FFprobe frame PTS and the
    /// exclusive last-frame end. The existing options contract is unchanged.
    /// Recorded local files only; arbitrary frame-changing args are rejected.
    pub fn open_path_with_exact_frame_pts(
        path: impl AsRef<Path>,
        options: FfmpegSourceOptions,
    ) -> Result<Self> {
        Self::open_path_with_pts_mode(path, options, true)
    }

    fn open_path_with_pts_mode(
        path: impl AsRef<Path>,
        options: FfmpegSourceOptions,
        preserve_pts: bool,
    ) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let input = path.to_string_lossy().into_owned();
        let metadata = probe_path_with_runtime(&path, options.mode, &options.runtime)
            .map_err(|err| DetectError::Source(err.to_string()))?;
        Self::spawn(input, metadata, options, preserve_pts)
    }

    /// Returns open input.
    pub fn open_input(input: impl Into<String>) -> Result<Self> {
        Self::open_input_with_options(input, FfmpegSourceOptions::recorded())
    }

    /// Returns open live.
    pub fn open_live(input: impl Into<String>) -> Result<Self> {
        Self::open_input_with_options(input, FfmpegSourceOptions::live())
    }

    /// Returns open input with options.
    pub fn open_input_with_options(
        input: impl Into<String>,
        options: FfmpegSourceOptions,
    ) -> Result<Self> {
        let input = input.into();
        let metadata = probe_input_with_runtime(&input, None, options.mode, &options.runtime)
            .map_err(|err| DetectError::Source(err.to_string()))?;
        Self::spawn(input, metadata, options, false)
    }

    fn spawn(
        input: String,
        metadata: VideoMetadata,
        options: FfmpegSourceOptions,
        preserve_pts: bool,
    ) -> Result<Self> {
        reject_native_runtime(&options.runtime)?;
        let exact_frame_times = if preserve_pts {
            if options.mode != SourceMode::Recorded
                || options.realtime
                || !options.extra_input_args.is_empty()
                || !options.extra_output_args.is_empty()
            {
                return Err(DetectError::InvalidArgument(
                    "exact frame PTS requires a recorded file and unchanged frame selection".into(),
                ));
            }
            let path = metadata.path.as_deref().ok_or_else(|| {
                DetectError::InvalidArgument(
                    "exact frame PTS requires a local file path, not an input URL".into(),
                )
            })?;
            Some(probe_exact_frame_times(path).map_err(into_detect_error)?)
        } else {
            None
        };
        if metadata.width == 0 || metadata.height == 0 || options.resize_width == Some(0) {
            return Err(DetectError::InvalidArgument(
                "video dimensions must be non-zero".into(),
            ));
        }
        let resized = options
            .resize_width
            .map(|width| -> Result<(u32, u32)> {
                Ok((
                    width,
                    scaled_even_height(metadata.width, metadata.height, width)?,
                ))
            })
            .transpose()?;
        let output_width = options
            .output_width
            .or_else(|| resized.map(|(width, _)| width))
            .unwrap_or(metadata.width);
        let output_height = options
            .output_height
            .or_else(|| resized.map(|(_, height)| height))
            .unwrap_or(metadata.height);
        let frame_size = (output_width as usize)
            .checked_mul(output_height as usize)
            .and_then(|pixels| pixels.checked_mul(3))
            .filter(|bytes| *bytes > 0 && *bytes <= isize::MAX as usize)
            .ok_or_else(|| {
                DetectError::InvalidArgument("video dimensions overflow a frame buffer".into())
            })?;
        let source_info = MediaSourceInfo {
            input: metadata.input.clone(),
            mode: metadata.mode,
            video: Some(VideoStreamInfo {
                width: output_width,
                height: output_height,
                frame_rate: Some(metadata.frame_rate),
                pixel_format: options.pixel_format,
            }),
            audio: Vec::new(),
            text: Vec::new(),
        };
        let mut command = Command::new("ffmpeg");
        command.arg("-v").arg("error");
        if options.realtime {
            command
                .arg("-fflags")
                .arg("nobuffer")
                .arg("-flags")
                .arg("low_delay");
        }
        for arg in &options.extra_input_args {
            command.arg(arg);
        }
        command
            .arg("-i")
            .arg(&input)
            .arg("-map")
            .arg("0:v:0")
            .arg("-an");
        // The filter and reader share these exact dimensions. FFmpeg's -2
        // rounding is not interchangeable with integer aspect-ratio rounding.
        let resize_filter = resized.map(|(width, height)| format!("scale={width}:{height}"));
        if let Some(filter) = resize_filter {
            command.arg("-vf").arg(filter);
        }
        for arg in &options.extra_output_args {
            command.arg(arg);
        }
        command
            .arg("-f")
            .arg("rawvideo")
            .arg("-pix_fmt")
            .arg(ffmpeg_pixel_format(options.pixel_format))
            .arg("-vsync")
            .arg("0")
            .arg("pipe:1")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let child = command.spawn().map_err(|err| {
            DetectError::Source(
                FfmpegError::StartFailed {
                    input: input.clone(),
                    message: err.to_string(),
                }
                .to_string(),
            )
        })?;
        let process = DecoderProcess::new(child)?;
        Ok(Self {
            metadata,
            source_info,
            process,
            next_frame_index: 0,
            frame_size,
            exact_frame_times,
        })
    }

    /// Returns metadata.
    pub fn metadata(&self) -> &VideoMetadata {
        &self.metadata
    }

    /// Returns source info.
    pub fn source_info(&self) -> &MediaSourceInfo {
        &self.source_info
    }

    fn read_next_frame(&mut self) -> Result<Option<OwnedVideoFrame>> {
        let mut data = vec![0_u8; self.frame_size];
        let mut offset = 0;
        while offset < self.frame_size {
            match self.process.read(&mut data[offset..]) {
                Ok(0) if offset == 0 => {
                    if self.exact_frame_times.as_ref().is_some_and(|timings| {
                        self.next_frame_index != timings.positions.len() as u64
                    }) {
                        return Err(DetectError::Source(
                            "decoded frame count disagrees with exact FFprobe positions".into(),
                        ));
                    }
                    return Ok(None);
                }
                Ok(0) => {
                    return Err(DetectError::Source(
                        "ffmpeg ended in the middle of a raw frame".to_string(),
                    ))
                }
                Ok(bytes) => offset += bytes,
                Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
                Err(err) => return Err(DetectError::Io(err)),
            }
        }
        let position = if let Some(timings) = &self.exact_frame_times {
            *timings
                .positions
                .get(self.next_frame_index as usize)
                .ok_or_else(|| {
                    DetectError::Source(
                        "FFmpeg decoded more frames than the exact FFprobe record".into(),
                    )
                })?
        } else {
            FramePosition::from_frame_index(self.next_frame_index, self.metadata.frame_rate)
        };
        self.next_frame_index += 1;
        Ok(Some(OwnedVideoFrame {
            position,
            width: self.source_info.video.as_ref().unwrap().width,
            height: self.source_info.video.as_ref().unwrap().height,
            pixel_format: self.source_info.video.as_ref().unwrap().pixel_format,
            data,
            stride: self.source_info.video.as_ref().unwrap().width as usize * 3,
        }))
    }
}

fn ffmpeg_pixel_format(pixel_format: PixelFormat) -> &'static str {
    match pixel_format {
        PixelFormat::Rgb24 => "rgb24",
        PixelFormat::Bgr24 => "bgr24",
    }
}

fn scaled_even_height(input_width: u32, input_height: u32, output_width: u32) -> Result<u32> {
    if input_width == 0 || input_height == 0 || output_width == 0 {
        return Err(DetectError::InvalidArgument(
            "resize dimensions must be positive".into(),
        ));
    }
    let scaled = u64::from(input_height) * u64::from(output_width) / u64::from(input_width);
    let even = scaled - (scaled % 2);
    u32::try_from(even.max(2))
        .map_err(|_| DetectError::InvalidArgument("resized height exceeds u32".into()))
}

impl VideoSource for FfmpegVideoSource {
    fn next_frame(&mut self) -> Result<Option<OwnedVideoFrame>> {
        self.read_next_frame()
    }

    fn frame_rate(&self) -> Rational64 {
        self.metadata.frame_rate
    }
}

impl VideoFrameSource for FfmpegVideoSource {
    fn source_info(&self) -> &MediaSourceInfo {
        &self.source_info
    }

    fn next_video_frame(&mut self) -> Result<Option<OwnedVideoFrame>> {
        self.read_next_frame()
    }

    fn end_exclusive_position(&self) -> Option<FramePosition> {
        self.exact_frame_times
            .as_ref()
            .map(|times| times.end_exclusive)
    }
}

impl MediaSource for FfmpegVideoSource {
    fn source_info(&self) -> &MediaSourceInfo {
        &self.source_info
    }

    fn next_sample(&mut self) -> Result<Option<MediaSample>> {
        self.read_next_frame()
            .map(|frame| frame.map(MediaSample::Video))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "ffmpeg-tests")]
    use video_analysis_core::Timebase;

    #[cfg(feature = "ffmpeg-tests")]
    use crate::runtime::{is_ffmpeg_available, is_ffprobe_available};
    #[cfg(feature = "ffmpeg-tests")]
    use crate::test_media::{write_two_scene_test_video, write_vertical_test_video};

    #[test]
    fn explicit_resize_height_preserves_integer_aspect_policy() {
        assert_eq!(scaled_even_height(720, 1280, 320).unwrap(), 568);
        assert_eq!(scaled_even_height(1920, 1080, 320).unwrap(), 180);
        assert_eq!(scaled_even_height(9, 16, 4).unwrap(), 6);
    }

    #[test]
    #[cfg(feature = "ffmpeg-tests")]
    fn exact_ffprobe_vfr_decode_matches_source_pts_and_exclusive_end() {
        use video_analysis_core::VideoSource;

        if !(is_ffmpeg_available() && is_ffprobe_available()) {
            eprintln!("skipping FFmpeg VFR test because ffmpeg/ffprobe is unavailable");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("irregular-vfr.mkv");
        let status = Command::new("ffmpeg")
            .args(["-y", "-v", "error", "-f", "lavfi", "-i"])
            .arg("testsrc=size=64x64:rate=10:duration=1")
            .args(["-vf", "select=not(eq(mod(n\\,3)\\,0))", "-vsync", "vfr"])
            .args(["-c:v", "ffv1"])
            .arg(&path)
            .status()
            .unwrap();
        assert!(status.success(), "cannot create VFR test media");

        let mut source = FfmpegVideoSource::open_path_with_exact_frame_pts(
            &path,
            FfmpegSourceOptions::recorded(),
        )
        .unwrap();
        let mut pts = Vec::new();
        while let Some(frame) = source.next_frame().unwrap() {
            pts.push(frame.position.timestamp.pts);
            assert_eq!(frame.position.timestamp.timebase, Timebase::new(1, 1000));
        }
        assert_eq!(pts, [100, 200, 400, 500, 700, 800]);
        let end = source.end_exclusive_position().unwrap();
        assert_eq!((end.frame_index, end.timestamp.pts), (6, 900));

        let mut scenes_source = FfmpegVideoSource::open_path_with_exact_frame_pts(
            &path,
            FfmpegSourceOptions::recorded(),
        )
        .unwrap();
        let result =
            video_analysis_ingest::surface::detect_content_scenes(&mut scenes_source, 27.0, 1)
                .unwrap();
        assert_eq!(result.frames_processed, 6);
        assert_eq!(result.scenes.last().unwrap().end, end);
    }

    #[test]
    #[cfg(feature = "ffmpeg-tests")]
    fn decodes_generated_two_scene_video() {
        use video_analysis_core::VideoSource;

        if !(is_ffmpeg_available() && is_ffprobe_available()) {
            eprintln!("skipping FFmpeg test because ffmpeg/ffprobe is unavailable");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("two-scenes.mp4");
        write_two_scene_test_video(&path).unwrap();
        let mut source = FfmpegVideoSource::open(&path).unwrap();
        assert_eq!(source.metadata().width, 64);
        assert_eq!(source.metadata().height, 64);
        let mut count = 0;
        while source.next_frame().unwrap().is_some() {
            count += 1;
        }
        assert!(
            count >= 8,
            "expected at least 8 decoded frames, got {count}"
        );
    }

    #[test]
    #[cfg(feature = "ffmpeg-tests")]
    fn decodes_generated_vertical_video_with_resize() {
        use video_analysis_core::VideoSource;

        if !(is_ffmpeg_available() && is_ffprobe_available()) {
            eprintln!("skipping FFmpeg test because ffmpeg/ffprobe is unavailable");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("vertical.mp4");
        write_vertical_test_video(&path).unwrap();
        let mut source = FfmpegVideoSource::open_path_with_options(
            &path,
            FfmpegSourceOptions::recorded().resize_width(32),
        )
        .unwrap();
        let first = source.next_frame().unwrap().unwrap();
        assert_eq!(first.width, 32);
        assert_eq!(first.height, 56);
        assert_eq!(first.stride, 96);
        assert_eq!(first.data.len(), 32 * 56 * 3);
        let mut count = 1;
        while source.next_frame().unwrap().is_some() {
            count += 1;
        }
        assert!(
            count >= 4,
            "expected at least 4 decoded frames, got {count}"
        );
    }

    #[test]
    #[cfg(feature = "ffmpeg-tests")]
    fn rotated_video_decodes_upright_with_display_dimensions() {
        use video_analysis_core::VideoSource;

        if !(is_ffmpeg_available() && is_ffprobe_available()) {
            eprintln!("skipping FFmpeg test because ffmpeg/ffprobe is unavailable");
            return;
        }
        // Stored 64x32, left half black and right half white, then tagged the way phones
        // tag portrait recordings: the pixels stay landscape and players rotate them.
        let dir = tempfile::tempdir().unwrap();
        let stored = dir.path().join("stored.mp4");
        let rotated = dir.path().join("rotated.mp4");
        let status = Command::new("ffmpeg")
            .args(["-y", "-v", "error", "-f", "lavfi", "-i"])
            .arg("color=c=black:s=64x32:d=0.3:r=10")
            .args(["-vf", "drawbox=x=32:y=0:w=32:h=32:color=white:t=fill"])
            .args(["-pix_fmt", "yuv420p"])
            .arg(&stored)
            .status()
            .unwrap();
        assert!(status.success(), "cannot create test media");
        let status = Command::new("ffmpeg")
            .args(["-y", "-v", "error", "-display_rotation", "90", "-i"])
            .arg(&stored)
            .args(["-c", "copy"])
            .arg(&rotated)
            .status()
            .unwrap();
        assert!(status.success(), "cannot tag test media as rotated");

        for (resize, expected) in [(None, (32, 64)), (Some(16), (16, 32))] {
            let mut options = FfmpegSourceOptions::recorded();
            options.resize_width = resize;
            let mut source = FfmpegVideoSource::open_path_with_options(&rotated, options).unwrap();
            assert_eq!(
                (source.metadata().width, source.metadata().height),
                (32, 64)
            );
            let mut count = 0;
            while let Some(frame) = source.next_frame().unwrap() {
                assert_eq!((frame.width, frame.height), expected);
                let view = frame.as_frame();
                for x in [1, frame.width - 2] {
                    assert!(view.pixel_rgb(x, 2)[0] > 200, "white half on top");
                    assert!(
                        view.pixel_rgb(x, frame.height - 3)[0] < 50,
                        "black half below"
                    );
                }
                count += 1;
            }
            assert_eq!(count, 3);
        }
    }
}
