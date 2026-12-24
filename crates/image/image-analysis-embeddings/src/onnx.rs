//! ONNX image and face embedders.

mod bundle;
mod output;

use image_analysis_core::ImageView;
use image_analysis_detection::FaceDetection;
use image_analysis_processing::{
    crop_image_rect, image_to_model_tensor, preprocess_image_for_model,
    validate_image_model_preprocessing, ChannelOrder, ImageModelPreprocessing, ImageModelTensor,
};
use math_geometry_2d::RectU32;
use video_analysis_core::{BoundingBox, DetectError, Result};

use crate::embedding::{FaceEmbedderBackend, FaceEmbedding, ImageEmbedderBackend, ImageEmbedding};
use crate::face_alignment::align_face_for_sface;
#[cfg(feature = "onnx")]
use bundle::{validate_onnx_embedding_bundle, EmbeddingBundleKind};
#[cfg(feature = "onnx")]
use output::run_session_f32_outputs;
use output::{normalize_vector, select_embedding_vector};

pub use bundle::{face_embedding_options_from_bundle, image_embedding_options_from_bundle};

#[derive(Debug, Clone, PartialEq)]
/// Data type for ONNX image embedding options.
pub struct OnnxImageEmbeddingOptions {
    /// The preprocessing value.
    pub preprocessing: ImageModelPreprocessing,
    /// Expected vector size.
    pub expected_vector_size: Option<usize>,
    /// Whether to L2 normalize output.
    pub normalize: bool,
}

impl Default for OnnxImageEmbeddingOptions {
    fn default() -> Self {
        Self {
            preprocessing: ImageModelPreprocessing {
                input_width: 224,
                input_height: 224,
                rescale_factor: 1.0 / 255.0,
                mean: [0.48145466, 0.4578275, 0.40821073],
                std: [0.26862954, 0.261_302_6, 0.275_777_1],
                channel_order: ChannelOrder::Rgb,
            },
            expected_vector_size: None,
            normalize: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
/// Data type for ONNX face embedding options.
pub struct OnnxFaceEmbeddingOptions {
    /// The preprocessing value.
    pub preprocessing: ImageModelPreprocessing,
    /// Expected vector size.
    pub expected_vector_size: Option<usize>,
    /// Whether to L2 normalize output.
    pub normalize: bool,
}

impl Default for OnnxFaceEmbeddingOptions {
    fn default() -> Self {
        Self {
            preprocessing: ImageModelPreprocessing {
                input_width: 112,
                input_height: 112,
                rescale_factor: 1.0,
                mean: [0.0, 0.0, 0.0],
                std: [1.0, 1.0, 1.0],
                channel_order: ChannelOrder::Rgb,
            },
            expected_vector_size: None,
            normalize: true,
        }
    }
}

/// Trait for ONNX image embedding runner implementations.
pub trait OnnxImageEmbeddingRunner {
    /// Runs image embedding.
    fn run_image_embedding(
        &mut self,
        input: &ImageModelTensor,
    ) -> Result<Vec<runtime_onnx::OnnxF32Tensor>>;
}

/// Trait for ONNX face embedding runner implementations.
pub trait OnnxFaceEmbeddingRunner {
    /// Runs face embedding.
    fn run_face_embedding(
        &mut self,
        input: &ImageModelTensor,
    ) -> Result<Vec<runtime_onnx::OnnxF32Tensor>>;
}

#[derive(Debug, Clone, Default)]
/// Data type for unavailable ONNX image embedding runner.
pub struct UnavailableOnnxImageEmbeddingRunner;

impl OnnxImageEmbeddingRunner for UnavailableOnnxImageEmbeddingRunner {
    fn run_image_embedding(
        &mut self,
        _input: &ImageModelTensor,
    ) -> Result<Vec<runtime_onnx::OnnxF32Tensor>> {
        Err(DetectError::Source(
            "native ONNX image embedding execution is unavailable; construct with a runner or enable `onnx`"
                .to_string(),
        ))
    }
}

#[derive(Debug, Clone, Default)]
/// Data type for unavailable ONNX face embedding runner.
pub struct UnavailableOnnxFaceEmbeddingRunner;

impl OnnxFaceEmbeddingRunner for UnavailableOnnxFaceEmbeddingRunner {
    fn run_face_embedding(
        &mut self,
        _input: &ImageModelTensor,
    ) -> Result<Vec<runtime_onnx::OnnxF32Tensor>> {
        Err(DetectError::Source(
            "native ONNX face embedding execution is unavailable; construct with a runner or enable `onnx`"
                .to_string(),
        ))
    }
}

#[cfg(feature = "onnx")]
impl OnnxImageEmbeddingRunner for runtime_onnx::OnnxSession {
    fn run_image_embedding(
        &mut self,
        input: &ImageModelTensor,
    ) -> Result<Vec<runtime_onnx::OnnxF32Tensor>> {
        run_session_f32_outputs(self, input)
    }
}

#[cfg(feature = "onnx")]
impl OnnxFaceEmbeddingRunner for runtime_onnx::OnnxSession {
    fn run_face_embedding(
        &mut self,
        input: &ImageModelTensor,
    ) -> Result<Vec<runtime_onnx::OnnxF32Tensor>> {
        run_session_f32_outputs(self, input)
    }
}

#[derive(Debug)]
/// Data type for ONNX image embedder.
pub struct OnnxImageEmbedder<R = UnavailableOnnxImageEmbeddingRunner> {
    options: OnnxImageEmbeddingOptions,
    runner: R,
}

#[cfg(not(feature = "onnx"))]
impl OnnxImageEmbedder<UnavailableOnnxImageEmbeddingRunner> {
    /// Builds this value from bundle.
    pub fn from_bundle(bundle: model_runtime::ModelBundle) -> Result<Self> {
        Ok(Self {
            options: image_embedding_options_from_bundle(&bundle)?,
            runner: UnavailableOnnxImageEmbeddingRunner,
        })
    }
}

#[cfg(feature = "onnx")]
impl OnnxImageEmbedder<runtime_onnx::OnnxSession> {
    /// Builds this value from bundle.
    pub fn from_bundle(bundle: model_runtime::ModelBundle) -> Result<Self> {
        let info = validate_onnx_embedding_bundle(&bundle, EmbeddingBundleKind::Image)?;
        Ok(Self {
            options: image_embedding_options_from_bundle(&bundle)?,
            runner: runtime_onnx::OnnxSession::from_file(info.model_path)
                .map_err(runtime_onnx_error)?,
        })
    }
}

impl<R: OnnxImageEmbeddingRunner> OnnxImageEmbedder<R> {
    /// Returns this value with options.
    pub fn with_options(options: OnnxImageEmbeddingOptions, runner: R) -> Result<Self> {
        validate_image_model_preprocessing(&options.preprocessing)?;
        validate_expected_size(options.expected_vector_size, "image")?;
        Ok(Self { options, runner })
    }
}

impl<R: OnnxImageEmbeddingRunner> ImageEmbedderBackend for OnnxImageEmbedder<R> {
    fn embed_image(&mut self, image: &ImageView<'_>) -> Result<ImageEmbedding> {
        let input = preprocess_image_for_model(image, &self.options.preprocessing)?;
        let output = self.runner.run_image_embedding(&input)?;
        let mut vector = select_embedding_vector(&output, self.options.expected_vector_size)?;
        if self.options.normalize {
            normalize_vector(&mut vector);
        }
        ImageEmbedding::new(vector)
    }
}

#[derive(Debug)]
/// Data type for ONNX face embedder.
pub struct OnnxFaceEmbedder<R = UnavailableOnnxFaceEmbeddingRunner> {
    options: OnnxFaceEmbeddingOptions,
    runner: R,
}

#[cfg(not(feature = "onnx"))]
impl OnnxFaceEmbedder<UnavailableOnnxFaceEmbeddingRunner> {
    /// Builds this value from bundle.
    pub fn from_bundle(bundle: model_runtime::ModelBundle) -> Result<Self> {
        Ok(Self {
            options: face_embedding_options_from_bundle(&bundle)?,
            runner: UnavailableOnnxFaceEmbeddingRunner,
        })
    }
}

#[cfg(feature = "onnx")]
impl OnnxFaceEmbedder<runtime_onnx::OnnxSession> {
    /// Builds this value from bundle.
    pub fn from_bundle(bundle: model_runtime::ModelBundle) -> Result<Self> {
        let info = validate_onnx_embedding_bundle(&bundle, EmbeddingBundleKind::Face)?;
        Ok(Self {
            options: face_embedding_options_from_bundle(&bundle)?,
            runner: runtime_onnx::OnnxSession::from_file(info.model_path)
                .map_err(runtime_onnx_error)?,
        })
    }
}

impl<R: OnnxFaceEmbeddingRunner> OnnxFaceEmbedder<R> {
    /// Returns this value with options.
    pub fn with_options(options: OnnxFaceEmbeddingOptions, runner: R) -> Result<Self> {
        validate_image_model_preprocessing(&options.preprocessing)?;
        validate_expected_size(options.expected_vector_size, "face")?;
        Ok(Self { options, runner })
    }
}

impl<R: OnnxFaceEmbeddingRunner> FaceEmbedderBackend for OnnxFaceEmbedder<R> {
    fn embed_face(
        &mut self,
        image: &ImageView<'_>,
        detection: Option<&FaceDetection>,
    ) -> Result<FaceEmbedding> {
        image.validate()?;
        let cropped;
        let aligned;
        let (input, preprocessing_kind) = if let Some(detection) = detection {
            if let Some(landmarks) = detection.landmarks.as_ref() {
                aligned = align_face_for_sface(
                    image,
                    landmarks,
                    self.options.preprocessing.input_width,
                    self.options.preprocessing.input_height,
                )?;
                (
                    image_to_model_tensor(&aligned.as_view(), &self.options.preprocessing)?,
                    "sface-five-point-alignment",
                )
            } else {
                let region = face_detection_rect(detection, image)?;
                cropped = crop_image_rect(image, region)?;
                (
                    preprocess_image_for_model(&cropped.as_view(), &self.options.preprocessing)?,
                    "bounding-box-crop",
                )
            }
        } else {
            (
                preprocess_image_for_model(image, &self.options.preprocessing)?,
                "full-image",
            )
        };
        let output = self.runner.run_face_embedding(&input)?;
        let mut vector = select_embedding_vector(&output, self.options.expected_vector_size)?;
        if self.options.normalize {
            normalize_vector(&mut vector);
        }
        let mut embedding =
            FaceEmbedding::new(vector)?.attribute("facePreprocessing", preprocessing_kind);
        if let Some(detection) = detection {
            embedding = embedding.region(face_detection_box(detection, image)?);
        }
        Ok(embedding)
    }
}

fn face_detection_rect(detection: &FaceDetection, image: &ImageView<'_>) -> Result<RectU32> {
    let bbox = face_detection_box(detection, image)?;
    Ok(RectU32::new(bbox.x, bbox.y, bbox.width, bbox.height)?)
}

fn face_detection_box(detection: &FaceDetection, image: &ImageView<'_>) -> Result<BoundingBox> {
    let width = image.width as f32;
    let height = image.height as f32;
    let x = (detection.bbox.x * width).floor().clamp(0.0, width) as u32;
    let y = (detection.bbox.y * height).floor().clamp(0.0, height) as u32;
    let max_x = ((detection.bbox.x + detection.bbox.width) * width)
        .ceil()
        .clamp(0.0, width) as u32;
    let max_y = ((detection.bbox.y + detection.bbox.height) * height)
        .ceil()
        .clamp(0.0, height) as u32;
    if max_x <= x || max_y <= y {
        return Err(DetectError::InvalidArgument(
            "face detection crop region is empty".to_string(),
        ));
    }
    BoundingBox::new(x, y, max_x - x, max_y - y)
}

fn validate_expected_size(size: Option<usize>, kind: &str) -> Result<()> {
    if let Some(size) = size {
        if size == 0 {
            return Err(DetectError::InvalidArgument(format!(
                "ONNX {kind} embedding expected vector size must be greater than zero"
            )));
        }
    }
    Ok(())
}

#[cfg(feature = "onnx")]
fn runtime_onnx_error(error: runtime_onnx::OnnxRuntimeError) -> DetectError {
    match error {
        runtime_onnx::OnnxRuntimeError::InvalidArgument(message)
        | runtime_onnx::OnnxRuntimeError::InvalidTensorShape(message) => {
            DetectError::InvalidArgument(message)
        }
        runtime_onnx::OnnxRuntimeError::Io(error) => DetectError::Io(error),
        other => DetectError::Source(other.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    use image_analysis_detection::FaceBox;

    use crate::test_support::{coordinate_image, image, sface_landmarks_for_transform, tensor};

    #[derive(Debug, Clone)]
    struct FakeImageRunner {
        outputs: Vec<runtime_onnx::OnnxF32Tensor>,
    }

    impl OnnxImageEmbeddingRunner for FakeImageRunner {
        fn run_image_embedding(
            &mut self,
            _input: &ImageModelTensor,
        ) -> Result<Vec<runtime_onnx::OnnxF32Tensor>> {
            Ok(self.outputs.clone())
        }
    }

    #[derive(Debug, Clone)]
    struct FakeFaceRunner {
        outputs: Vec<runtime_onnx::OnnxF32Tensor>,
        last_input_size: Rc<RefCell<Option<(u32, u32)>>>,
    }

    impl OnnxFaceEmbeddingRunner for FakeFaceRunner {
        fn run_face_embedding(
            &mut self,
            input: &ImageModelTensor,
        ) -> Result<Vec<runtime_onnx::OnnxF32Tensor>> {
            *self.last_input_size.borrow_mut() = Some((input.width, input.height));
            Ok(self.outputs.clone())
        }
    }

    fn unchecked_tensor(values: Vec<f32>) -> runtime_onnx::OnnxF32Tensor {
        runtime_onnx::OnnxF32Tensor {
            shape: vec![1, values.len()],
            values,
        }
    }

    #[test]
    fn image_embedder_selects_expected_vector_and_normalizes() {
        let options = OnnxImageEmbeddingOptions {
            expected_vector_size: Some(2),
            normalize: true,
            ..OnnxImageEmbeddingOptions::default()
        };
        let runner = FakeImageRunner {
            outputs: vec![tensor(vec![9.0, 9.0, 9.0]), tensor(vec![3.0, 4.0])],
        };
        let mut embedder = OnnxImageEmbedder::with_options(options, runner).unwrap();
        let embedding = embedder.embed_image(&image().as_view()).unwrap();
        assert_eq!(embedding.vector, vec![0.6, 0.8]);
    }

    #[test]
    fn image_embedder_can_skip_normalization() {
        let options = OnnxImageEmbeddingOptions {
            normalize: false,
            ..OnnxImageEmbeddingOptions::default()
        };
        let runner = FakeImageRunner {
            outputs: vec![tensor(vec![3.0, 4.0])],
        };
        let mut embedder = OnnxImageEmbedder::with_options(options, runner).unwrap();
        let embedding = embedder.embed_image(&image().as_view()).unwrap();
        assert_eq!(embedding.vector, vec![3.0, 4.0]);
    }

    #[test]
    fn image_embedder_rejects_non_finite_output_before_normalization() {
        let runner = FakeImageRunner {
            outputs: vec![unchecked_tensor(vec![1.0, f32::NAN])],
        };
        let mut embedder =
            OnnxImageEmbedder::with_options(OnnxImageEmbeddingOptions::default(), runner).unwrap();
        let err = embedder.embed_image(&image().as_view()).unwrap_err();
        assert!(err.to_string().contains("finite"));
    }

    #[test]
    fn image_embedder_rejects_expected_size_mismatch() {
        let options = OnnxImageEmbeddingOptions {
            expected_vector_size: Some(3),
            ..OnnxImageEmbeddingOptions::default()
        };
        let runner = FakeImageRunner {
            outputs: vec![tensor(vec![1.0, 2.0])],
        };
        let mut embedder = OnnxImageEmbedder::with_options(options, runner).unwrap();
        let err = embedder.embed_image(&image().as_view()).unwrap_err();
        let message = err.to_string();
        assert!(message.contains("expected vector size 3"));
        assert!(message.contains("2"));
    }

    #[test]
    fn image_embedder_rejects_empty_output_vector() {
        let runner = FakeImageRunner {
            outputs: vec![runtime_onnx::OnnxF32Tensor::new(vec![1, 0], vec![]).unwrap()],
        };
        let mut embedder =
            OnnxImageEmbedder::with_options(OnnxImageEmbeddingOptions::default(), runner).unwrap();
        let err = embedder.embed_image(&image().as_view()).unwrap_err();
        assert!(err.to_string().contains("must not be empty"));
    }

    #[test]
    fn face_embedder_crops_detection_region_before_preprocessing() {
        let options = OnnxFaceEmbeddingOptions {
            preprocessing: ImageModelPreprocessing {
                input_width: 2,
                input_height: 2,
                ..OnnxFaceEmbeddingOptions::default().preprocessing
            },
            normalize: false,
            ..OnnxFaceEmbeddingOptions::default()
        };
        let last_input_size = Rc::new(RefCell::new(None));
        let runner = FakeFaceRunner {
            outputs: vec![tensor(vec![1.0, 2.0])],
            last_input_size: Rc::clone(&last_input_size),
        };
        let mut embedder = OnnxFaceEmbedder::with_options(options, runner).unwrap();
        let detection =
            FaceDetection::new(FaceBox::new(0.25, 0.25, 0.5, 0.5).unwrap(), 0.9).unwrap();
        let embedding = embedder
            .embed_face(&image().as_view(), Some(&detection))
            .unwrap();
        assert_eq!(*last_input_size.borrow(), Some((2, 2)));
        assert_eq!(
            embedding.region,
            Some(BoundingBox::new(1, 1, 2, 2).unwrap())
        );
        assert_eq!(embedding.vector, vec![1.0, 2.0]);
    }

    #[test]
    fn face_embedder_uses_five_point_alignment_when_landmarks_are_present() {
        #[derive(Debug)]
        struct InspectRunner {
            first_rgb: Rc<RefCell<Option<[f32; 3]>>>,
        }
        impl OnnxFaceEmbeddingRunner for InspectRunner {
            fn run_face_embedding(
                &mut self,
                input: &ImageModelTensor,
            ) -> Result<Vec<runtime_onnx::OnnxF32Tensor>> {
                let plane = input.width as usize * input.height as usize;
                *self.first_rgb.borrow_mut() = Some([
                    input.values[0],
                    input.values[plane],
                    input.values[2 * plane],
                ]);
                Ok(vec![tensor(vec![1.0, 2.0])])
            }
        }

        let first_rgb = Rc::new(RefCell::new(None));
        let runner = InspectRunner {
            first_rgb: Rc::clone(&first_rgb),
        };
        let options = OnnxFaceEmbeddingOptions {
            normalize: false,
            ..OnnxFaceEmbeddingOptions::default()
        };
        let mut embedder = OnnxFaceEmbedder::with_options(options, runner).unwrap();
        let detection = FaceDetection::new(FaceBox::new(0.05, 0.05, 0.85, 0.9).unwrap(), 0.99)
            .unwrap()
            .landmarks(sface_landmarks_for_transform(224, 224, 2.0, 10.0, 12.0));

        let embedding = embedder
            .embed_face(&coordinate_image(224, 224).as_view(), Some(&detection))
            .unwrap();

        assert_eq!(*first_rgb.borrow(), Some([10.0, 12.0, 11.0]));
        assert_eq!(
            embedding.attributes["facePreprocessing"],
            "sface-five-point-alignment"
        );
    }

    #[test]
    fn face_embedder_clamps_partially_out_of_bounds_detection_region() {
        let options = OnnxFaceEmbeddingOptions {
            preprocessing: ImageModelPreprocessing {
                input_width: 4,
                input_height: 4,
                ..OnnxFaceEmbeddingOptions::default().preprocessing
            },
            normalize: false,
            ..OnnxFaceEmbeddingOptions::default()
        };
        let last_input_size = Rc::new(RefCell::new(None));
        let runner = FakeFaceRunner {
            outputs: vec![tensor(vec![1.0, 2.0])],
            last_input_size: Rc::clone(&last_input_size),
        };
        let mut embedder = OnnxFaceEmbedder::with_options(options, runner).unwrap();
        let detection =
            FaceDetection::new(FaceBox::new(-0.25, -0.25, 0.75, 0.75).unwrap(), 0.9).unwrap();
        let embedding = embedder
            .embed_face(&image().as_view(), Some(&detection))
            .unwrap();
        assert_eq!(*last_input_size.borrow(), Some((4, 4)));
        assert_eq!(
            embedding.region,
            Some(BoundingBox::new(0, 0, 2, 2).unwrap())
        );
    }
}
