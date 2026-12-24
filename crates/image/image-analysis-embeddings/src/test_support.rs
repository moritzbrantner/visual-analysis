//! Fixtures shared by the unit tests of several modules.

use image_analysis_core::{ImagePixelFormat, OwnedImage};
use image_analysis_detection::FaceLandmarks;

use crate::face_alignment::SFACE_REFERENCE_LANDMARKS;

pub(crate) fn tensor(values: Vec<f32>) -> runtime_onnx::OnnxF32Tensor {
    runtime_onnx::OnnxF32Tensor::new(vec![1, values.len()], values).unwrap()
}

pub(crate) fn image() -> OwnedImage {
    OwnedImage::new(4, 4, ImagePixelFormat::Rgb24, vec![128; 4 * 4 * 3], 4 * 3).unwrap()
}

pub(crate) fn coordinate_image(width: u32, height: u32) -> OwnedImage {
    let mut data = Vec::with_capacity(width as usize * height as usize * 3);
    for y in 0..height {
        for x in 0..width {
            data.extend_from_slice(&[
                x.min(255) as u8,
                y.min(255) as u8,
                ((x + y) / 2).min(255) as u8,
            ]);
        }
    }
    OwnedImage::new_rgb(width, height, data).unwrap()
}

pub(crate) fn sface_landmarks_for_transform(
    image_width: u32,
    image_height: u32,
    scale: f64,
    translate_x: f64,
    translate_y: f64,
) -> FaceLandmarks {
    FaceLandmarks::new(
        SFACE_REFERENCE_LANDMARKS
            .iter()
            .map(|point| {
                [
                    ((point[0] * scale + translate_x) / f64::from(image_width)) as f32,
                    ((point[1] * scale + translate_y) / f64::from(image_height)) as f32,
                ]
            })
            .collect(),
    )
    .unwrap()
}
