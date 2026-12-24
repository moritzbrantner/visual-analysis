//! Similarity alignment of five facial landmarks to the canonical SFace frame.

use image_analysis_core::{ImageView, OwnedImage};
use image_analysis_detection::FaceLandmarks;
use video_analysis_core::{DetectError, Result};

const SFACE_REFERENCE_SIZE: f64 = 112.0;

pub(crate) const SFACE_REFERENCE_LANDMARKS: [[f64; 2]; 5] = [
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
];

#[derive(Debug, Clone, Copy, PartialEq)]
struct SimilarityTransform {
    a: f64,
    b: f64,
    tx: f64,
    ty: f64,
}

/// Aligns a YuNet-style five-landmark face to the canonical OpenCV SFace frame.
///
/// OpenCV's SFace reference path aligns the five normalized facial landmarks
/// before feature extraction. This keeps the model input stable under modest
/// translation, scale, and in-plane rotation instead of stretching a raw
/// bounding-box crop into the 112x112 recognition input.
pub fn align_face_for_sface(
    image: &ImageView<'_>,
    landmarks: &FaceLandmarks,
    output_width: u32,
    output_height: u32,
) -> Result<OwnedImage> {
    image.validate()?;
    if output_width == 0 || output_height == 0 {
        return Err(DetectError::InvalidDimensions {
            width: output_width,
            height: output_height,
        });
    }
    let transform = sface_similarity_transform(
        landmarks,
        image.width,
        image.height,
        output_width,
        output_height,
    )?;
    warp_similarity_rgb(image, transform, output_width, output_height)
}

fn sface_similarity_transform(
    landmarks: &FaceLandmarks,
    image_width: u32,
    image_height: u32,
    output_width: u32,
    output_height: u32,
) -> Result<SimilarityTransform> {
    if landmarks.points.len() != 5 {
        return Err(DetectError::InvalidArgument(format!(
            "SFace alignment requires exactly five landmarks, got {}",
            landmarks.points.len()
        )));
    }
    let source = landmarks
        .points
        .iter()
        .map(|point| {
            [
                f64::from(point[0]) * f64::from(image_width),
                f64::from(point[1]) * f64::from(image_height),
            ]
        })
        .collect::<Vec<_>>();
    if source.iter().flatten().any(|value| !value.is_finite()) {
        return Err(DetectError::InvalidArgument(
            "SFace alignment landmarks must be finite".to_string(),
        ));
    }

    let scale_x = f64::from(output_width) / SFACE_REFERENCE_SIZE;
    let scale_y = f64::from(output_height) / SFACE_REFERENCE_SIZE;
    let destination =
        SFACE_REFERENCE_LANDMARKS.map(|point| [point[0] * scale_x, point[1] * scale_y]);
    let source_mean = [
        source.iter().map(|point| point[0]).sum::<f64>() / 5.0,
        source.iter().map(|point| point[1]).sum::<f64>() / 5.0,
    ];
    let destination_mean = [
        destination.iter().map(|point| point[0]).sum::<f64>() / 5.0,
        destination.iter().map(|point| point[1]).sum::<f64>() / 5.0,
    ];

    let mut denominator = 0.0;
    let mut a_numerator = 0.0;
    let mut b_numerator = 0.0;
    for (source, destination) in source.iter().zip(destination.iter()) {
        let sx = source[0] - source_mean[0];
        let sy = source[1] - source_mean[1];
        let dx = destination[0] - destination_mean[0];
        let dy = destination[1] - destination_mean[1];
        denominator += sx * sx + sy * sy;
        a_numerator += sx * dx + sy * dy;
        b_numerator += sx * dy - sy * dx;
    }
    if !denominator.is_finite() || denominator <= f64::EPSILON {
        return Err(DetectError::InvalidArgument(
            "SFace alignment landmarks are degenerate".to_string(),
        ));
    }
    let a = a_numerator / denominator;
    let b = b_numerator / denominator;
    let tx = destination_mean[0] - a * source_mean[0] + b * source_mean[1];
    let ty = destination_mean[1] - b * source_mean[0] - a * source_mean[1];
    if [a, b, tx, ty].iter().any(|value| !value.is_finite()) || a * a + b * b <= f64::EPSILON {
        return Err(DetectError::InvalidArgument(
            "SFace alignment transform is not invertible".to_string(),
        ));
    }
    Ok(SimilarityTransform { a, b, tx, ty })
}

fn warp_similarity_rgb(
    image: &ImageView<'_>,
    transform: SimilarityTransform,
    output_width: u32,
    output_height: u32,
) -> Result<OwnedImage> {
    let denominator = transform.a * transform.a + transform.b * transform.b;
    if !denominator.is_finite() || denominator <= f64::EPSILON {
        return Err(DetectError::InvalidArgument(
            "SFace alignment transform is not invertible".to_string(),
        ));
    }

    let mut data = vec![0_u8; output_width as usize * output_height as usize * 3];
    for y in 0..output_height {
        for x in 0..output_width {
            let dx = f64::from(x) - transform.tx;
            let dy = f64::from(y) - transform.ty;
            let source_x = (transform.a * dx + transform.b * dy) / denominator;
            let source_y = (-transform.b * dx + transform.a * dy) / denominator;
            let rgb = bilinear_rgb(image, source_x, source_y);
            let offset = (y as usize * output_width as usize + x as usize) * 3;
            data[offset..offset + 3].copy_from_slice(&rgb);
        }
    }
    OwnedImage::new_rgb(output_width, output_height, data)
}

fn bilinear_rgb(image: &ImageView<'_>, x: f64, y: f64) -> [u8; 3] {
    let x0 = x.floor() as i64;
    let y0 = y.floor() as i64;
    let x1 = x0 + 1;
    let y1 = y0 + 1;
    let wx = x - x0 as f64;
    let wy = y - y0 as f64;
    let samples = [
        (x0, y0, (1.0 - wx) * (1.0 - wy)),
        (x1, y0, wx * (1.0 - wy)),
        (x0, y1, (1.0 - wx) * wy),
        (x1, y1, wx * wy),
    ];
    let mut result = [0.0_f64; 3];
    for (sample_x, sample_y, weight) in samples {
        if sample_x < 0
            || sample_y < 0
            || sample_x >= i64::from(image.width)
            || sample_y >= i64::from(image.height)
        {
            continue;
        }
        let pixel = image.pixel_rgb(sample_x as u32, sample_y as u32);
        for channel in 0..3 {
            result[channel] += f64::from(pixel[channel]) * weight;
        }
    }
    result.map(|value| value.round().clamp(0.0, 255.0) as u8)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{coordinate_image, sface_landmarks_for_transform};

    #[test]
    fn sface_alignment_preserves_canonical_landmark_frame() {
        let image = coordinate_image(112, 112);
        let landmarks = sface_landmarks_for_transform(112, 112, 1.0, 0.0, 0.0);
        let aligned = align_face_for_sface(&image.as_view(), &landmarks, 112, 112).unwrap();
        assert_eq!(aligned, image);
    }

    #[test]
    fn sface_similarity_transform_recovers_rotation_scale_and_translation() {
        let angle = 17_f64.to_radians();
        let (sin, cos) = angle.sin_cos();
        let scale = 1.4;
        let translate_x = 50.0;
        let translate_y = 10.0;
        let source = SFACE_REFERENCE_LANDMARKS
            .iter()
            .map(|point| {
                [
                    scale * (cos * point[0] - sin * point[1]) + translate_x,
                    scale * (sin * point[0] + cos * point[1]) + translate_y,
                ]
            })
            .collect::<Vec<_>>();
        let landmarks = FaceLandmarks::new(
            source
                .iter()
                .map(|point| [(point[0] / 256.0) as f32, (point[1] / 256.0) as f32])
                .collect(),
        )
        .unwrap();
        let transform = sface_similarity_transform(&landmarks, 256, 256, 112, 112).unwrap();

        for (source, expected) in source.iter().zip(SFACE_REFERENCE_LANDMARKS.iter()) {
            let actual = [
                transform.a * source[0] - transform.b * source[1] + transform.tx,
                transform.b * source[0] + transform.a * source[1] + transform.ty,
            ];
            assert!((actual[0] - expected[0]).abs() < 1.0e-4);
            assert!((actual[1] - expected[1]).abs() < 1.0e-4);
        }
    }

    #[test]
    fn sface_alignment_inverts_scale_and_translation() {
        let image = coordinate_image(224, 224);
        let landmarks = sface_landmarks_for_transform(224, 224, 2.0, 10.0, 12.0);
        let aligned = align_face_for_sface(&image.as_view(), &landmarks, 112, 112).unwrap();
        assert_eq!(aligned.as_view().pixel_rgb(0, 0), [10, 12, 11]);
        assert_eq!(aligned.as_view().pixel_rgb(56, 72), [122, 156, 139]);
    }

    #[test]
    fn sface_alignment_requires_exactly_five_landmarks() {
        let image = coordinate_image(112, 112);
        let landmarks = FaceLandmarks::new(vec![[0.25, 0.25], [0.75, 0.25]]).unwrap();
        let error = align_face_for_sface(&image.as_view(), &landmarks, 112, 112).unwrap_err();
        assert!(error.to_string().contains("exactly five landmarks"));
    }
}
