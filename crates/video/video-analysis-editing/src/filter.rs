//! Box blur and 3x3 convolution.

use math_linear::Kernel2d;
use video_analysis_core::{DetectError, OwnedVideoFrame, Result, VideoFrame};

use crate::pixels::{clamp_i64, clamp_u8, compact_frame, map_pixels};

/// Returns box blur frame.
pub fn box_blur_frame(frame: &VideoFrame<'_>, radius: u32) -> Result<OwnedVideoFrame> {
    if radius == 0 {
        return Ok(compact_frame(frame));
    }
    // Running sums: `columns` holds each column's sum over the window rows and `window` the
    // sum over the window columns, so the cost per pixel does not depend on the radius.
    // `map_pixels` visits pixels row by row, left to right.
    let mut columns = vec![[0_u64; 3]; frame.width as usize];
    let mut window = [0_u64; 3];
    map_pixels(frame, |x, y| {
        let x0 = x.saturating_sub(radius);
        let y0 = y.saturating_sub(radius);
        let x1 = x.saturating_add(radius).min(frame.width - 1);
        let y1 = y.saturating_add(radius).min(frame.height - 1);
        if x == 0 {
            let first_entering = if y == 0 { 0 } else { y.saturating_add(radius) };
            let entering = first_entering..=y1;
            for (column, sums) in (0..frame.width).zip(&mut columns) {
                for row in entering.clone() {
                    add_rgb(sums, frame.pixel_rgb(column, row));
                }
                if y > radius {
                    subtract_rgb(sums, frame.pixel_rgb(column, y0 - 1));
                }
            }
            window = [0; 3];
            for sums in &columns[..=x1 as usize] {
                add_sums(&mut window, sums);
            }
        } else {
            if frame.width - x > radius {
                add_sums(&mut window, &columns[x1 as usize]);
            }
            if x > radius {
                let leaving = &columns[x0 as usize - 1];
                for channel in 0..3 {
                    window[channel] -= leaving[channel];
                }
            }
        }
        let count = u64::from(x1 - x0 + 1) * u64::from(y1 - y0 + 1);
        window.map(|sum| (sum / count) as u8)
    })
}

fn add_rgb(sums: &mut [u64; 3], rgb: [u8; 3]) {
    for channel in 0..3 {
        sums[channel] += u64::from(rgb[channel]);
    }
}

fn subtract_rgb(sums: &mut [u64; 3], rgb: [u8; 3]) {
    for channel in 0..3 {
        sums[channel] -= u64::from(rgb[channel]);
    }
}

fn add_sums(total: &mut [u64; 3], sums: &[u64; 3]) {
    for channel in 0..3 {
        total[channel] += sums[channel];
    }
}

/// Returns filter 3x3 frame.
pub fn filter_3x3_frame(
    frame: &VideoFrame<'_>,
    kernel: [f32; 9],
    divisor: f32,
    bias: f32,
) -> Result<OwnedVideoFrame> {
    filter_3x3_frame_kernel(frame, &Kernel2d::from(kernel), divisor, bias)
}

/// Returns filter 3x3 frame kernel.
pub fn filter_3x3_frame_kernel(
    frame: &VideoFrame<'_>,
    kernel: &Kernel2d,
    divisor: f32,
    bias: f32,
) -> Result<OwnedVideoFrame> {
    if !divisor.is_finite() || divisor == 0.0 || !bias.is_finite() {
        return Err(DetectError::InvalidArgument(
            "filter divisor must be finite and non-zero, and bias must be finite".to_string(),
        ));
    }
    let kernel = kernel.as_array_3x3()?;
    map_pixels(frame, |x, y| {
        let mut output = [0.0f32; 3];
        for ky in 0..3 {
            for kx in 0..3 {
                let sample_x =
                    clamp_i64(x as i64 + kx as i64 - 1, 0, frame.width as i64 - 1) as u32;
                let sample_y =
                    clamp_i64(y as i64 + ky as i64 - 1, 0, frame.height as i64 - 1) as u32;
                let pixel = frame.pixel_rgb(sample_x, sample_y);
                let weight = kernel[ky * 3 + kx];
                output[0] += pixel[0] as f32 * weight;
                output[1] += pixel[1] as f32 * weight;
                output[2] += pixel[2] as f32 * weight;
            }
        }
        [
            clamp_u8(output[0] / divisor + bias),
            clamp_u8(output[1] / divisor + bias),
            clamp_u8(output[2] / divisor + bias),
        ]
    })
}

/// Returns sharpen frame.
pub fn sharpen_frame(frame: &VideoFrame<'_>) -> Result<OwnedVideoFrame> {
    filter_3x3_frame_kernel(frame, &Kernel2d::sharpen_3x3(), 1.0, 0.0)
}

/// Returns edge detect frame.
pub fn edge_detect_frame(frame: &VideoFrame<'_>) -> Result<OwnedVideoFrame> {
    filter_3x3_frame_kernel(frame, &Kernel2d::edge_3x3(), 1.0, 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use video_analysis_core::PixelFormat;

    use crate::frame_editor::FrameEditor;
    use crate::test_support::frame;

    #[test]
    fn blur_averages_neighbors() {
        let blurred = box_blur_frame(&frame().as_frame(), 1).unwrap();

        assert_eq!(&blurred.data[0..3], &[76, 81, 22]);
    }

    #[test]
    fn blur_matches_the_plain_window_average() {
        let (width, height, stride) = (13_u32, 9_u32, 13 * 3 + 5);
        let data = (0..stride * height as usize)
            .map(|index| (index * 37 % 251) as u8)
            .collect::<Vec<_>>();
        let source = VideoFrame::packed(
            frame().position,
            width,
            height,
            PixelFormat::Bgr24,
            &data,
            stride,
        )
        .unwrap();
        for radius in [1, 2, 5, 12, 40, u32::MAX] {
            let blurred = box_blur_frame(&source, radius).unwrap();
            for y in 0..height {
                for x in 0..width {
                    let columns = x.saturating_sub(radius)..=x.saturating_add(radius);
                    let rows = y.saturating_sub(radius)..=y.saturating_add(radius);
                    let window = (0..height)
                        .flat_map(|y| (0..width).map(move |x| (x, y)))
                        .filter(|(x, y)| columns.contains(x) && rows.contains(y))
                        .map(|(x, y)| source.pixel_rgb(x, y))
                        .collect::<Vec<_>>();
                    let mean = [0, 1, 2].map(|channel| {
                        let sum: usize = window.iter().map(|rgb| rgb[channel] as usize).sum();
                        (sum / window.len()) as u8
                    });
                    assert_eq!(
                        blurred.as_frame().pixel_rgb(x, y),
                        mean,
                        "radius {radius} at {x},{y}"
                    );
                }
            }
        }
    }

    #[test]
    fn shared_kernel_helper_builds_filter_edit() {
        let edited = FrameEditor::new()
            .filter_3x3_kernel(Kernel2d::identity_3x3(), 1.0, 0.0)
            .unwrap()
            .apply(&frame().as_frame())
            .unwrap();
        assert_eq!(edited.width, frame().width);
    }
}
