//! Borrowed and owned video frames and the source trait that yields them.

use media_core::{DetectError, PixelFormat, Result};
use num_rational::Rational64;

use crate::timecode::FramePosition;

#[derive(Debug, Clone, Copy)]
/// Data type for video frame.
pub struct VideoFrame<'a> {
    /// The position value.
    pub position: FramePosition,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// The pixel format value.
    pub pixel_format: PixelFormat,
    /// Underlying data buffer.
    pub data: &'a [u8],
    /// The stride value.
    pub stride: usize,
}

impl<'a> VideoFrame<'a> {
    /// Returns rgb24.
    pub fn rgb24(position: FramePosition, width: u32, height: u32, data: &'a [u8]) -> Result<Self> {
        Self::packed(
            position,
            width,
            height,
            PixelFormat::Rgb24,
            data,
            width as usize * 3,
        )
    }

    /// Returns bgr24.
    pub fn bgr24(position: FramePosition, width: u32, height: u32, data: &'a [u8]) -> Result<Self> {
        Self::packed(
            position,
            width,
            height,
            PixelFormat::Bgr24,
            data,
            width as usize * 3,
        )
    }

    /// Returns packed.
    pub fn packed(
        position: FramePosition,
        width: u32,
        height: u32,
        pixel_format: PixelFormat,
        data: &'a [u8],
        stride: usize,
    ) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(DetectError::InvalidDimensions { width, height });
        }
        let row_bytes = (width as usize).checked_mul(3).ok_or_else(|| {
            DetectError::InvalidArgument("frame row overflows address space".into())
        })?;
        if stride < row_bytes {
            return Err(DetectError::InvalidArgument(
                "frame stride is smaller than a pixel row".into(),
            ));
        }
        let expected = stride.checked_mul(height as usize).ok_or_else(|| {
            DetectError::InvalidArgument("frame buffer overflows address space".into())
        })?;
        if data.len() < expected {
            return Err(DetectError::InvalidFrameBuffer {
                expected,
                actual: data.len(),
            });
        }
        Ok(Self {
            position,
            width,
            height,
            pixel_format,
            data,
            stride,
        })
    }

    /// Returns pixel RGB.
    pub fn pixel_rgb(&self, x: u32, y: u32) -> [u8; 3] {
        let i = y as usize * self.stride + x as usize * 3;
        match self.pixel_format {
            PixelFormat::Rgb24 => [self.data[i], self.data[i + 1], self.data[i + 2]],
            PixelFormat::Bgr24 => [self.data[i + 2], self.data[i + 1], self.data[i]],
        }
    }

    /// Returns pixel count.
    pub fn pixel_count(&self) -> usize {
        self.width as usize * self.height as usize
    }
}

/// Trait for video source implementations.
pub trait VideoSource {
    /// Returns next frame.
    fn next_frame(&mut self) -> Result<Option<OwnedVideoFrame>>;
    /// Returns frame rate.
    fn frame_rate(&self) -> Rational64;
}

#[derive(Debug, Clone, PartialEq, Eq)]
/// Data type for owned video frame.
pub struct OwnedVideoFrame {
    /// The position value.
    pub position: FramePosition,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// The pixel format value.
    pub pixel_format: PixelFormat,
    /// Underlying data buffer.
    pub data: Vec<u8>,
    /// The stride value.
    pub stride: usize,
}

impl OwnedVideoFrame {
    /// Borrows this value as a frame.
    pub fn as_frame(&self) -> VideoFrame<'_> {
        VideoFrame {
            position: self.position,
            width: self.width,
            height: self.height,
            pixel_format: self.pixel_format,
            data: &self.data,
            stride: self.stride,
        }
    }
}
