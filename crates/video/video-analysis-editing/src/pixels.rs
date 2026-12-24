//! Pixel access shared by the edits.

use video_analysis_core::{OwnedVideoFrame, PixelFormat, Result, VideoFrame};

pub(crate) fn compact_frame(frame: &VideoFrame<'_>) -> OwnedVideoFrame {
    let stride = frame.width as usize * 3;
    let mut data = vec![0; stride * frame.height as usize];
    for y in 0..frame.height {
        let src_start = y as usize * frame.stride;
        let dst_start = y as usize * stride;
        data[dst_start..dst_start + stride]
            .copy_from_slice(&frame.data[src_start..src_start + stride]);
    }
    OwnedVideoFrame {
        position: frame.position,
        width: frame.width,
        height: frame.height,
        pixel_format: frame.pixel_format,
        data,
        stride,
    }
}

pub(crate) fn map_pixels(
    frame: &VideoFrame<'_>,
    mut f: impl FnMut(u32, u32) -> [u8; 3],
) -> Result<OwnedVideoFrame> {
    let stride = frame.width as usize * 3;
    let mut data = vec![0; stride * frame.height as usize];
    for y in 0..frame.height {
        for x in 0..frame.width {
            let rgb = f(x, y);
            write_native_pixel(&mut data, stride, frame.pixel_format, x, y, rgb);
        }
    }
    Ok(OwnedVideoFrame {
        position: frame.position,
        width: frame.width,
        height: frame.height,
        pixel_format: frame.pixel_format,
        data,
        stride,
    })
}

pub(crate) fn write_native_pixel(
    data: &mut [u8],
    stride: usize,
    pixel_format: PixelFormat,
    x: u32,
    y: u32,
    rgb: [u8; 3],
) {
    let i = y as usize * stride + x as usize * 3;
    match pixel_format {
        PixelFormat::Rgb24 => {
            data[i] = rgb[0];
            data[i + 1] = rgb[1];
            data[i + 2] = rgb[2];
        }
        PixelFormat::Bgr24 => {
            data[i] = rgb[2];
            data[i + 1] = rgb[1];
            data[i + 2] = rgb[0];
        }
    }
}

pub(crate) fn clamp_u8(value: f32) -> u8 {
    value.round().clamp(0.0, 255.0) as u8
}

pub(crate) fn clamp_i64(value: i64, min: i64, max: i64) -> i64 {
    value.max(min).min(max)
}
