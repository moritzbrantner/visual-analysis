//! Native SAM point-prompt segmentation over a pinned two-file ONNX bundle.
//!
//! The bundle is the Transformers.js export of `Xenova/slimsam-77-uniform`: a
//! `vision_encoder.onnx` that turns a padded 1024x1024 image into embeddings
//! and a `prompt_encoder_mask_decoder.onnx` that turns those embeddings plus
//! point prompts into three candidate masks and their predicted IoU scores.
//! Pre- and post-processing follow the Hugging Face `SamProcessor` defaults
//! that the browser adapter uses: resize the longest edge to 1024, normalize,
//! pad bottom/right, then upsample the 256x256 mask logits to the padded size,
//! crop the padding and resize back to the source image before thresholding
//! at zero.

use std::path::PathBuf;

use image_analysis_core::ImageView;
use model_runtime::{HuggingFaceModelSpec, ModelTask};
use video_analysis_core::{DetectError, Result};

use crate::{
    BinaryMask, ImageSegment, ImageSegmentationBackend, ImageSegmentationRequest,
    ModelBackedImageSegmentationBackend, PointLabel, SegmentationPoint,
};

/// Stable model id of the native SAM bundle.
pub const SLIMSAM_ONNX_MODEL_ID: &str = "xenova-slimsam-77-uniform-onnx";
/// Hugging Face repository of the native SAM bundle.
pub const SLIMSAM_ONNX_REPO_ID: &str = "Xenova/slimsam-77-uniform";
/// Exact Hugging Face revision of the native SAM bundle. It is the revision
/// the browser adapter pins, so both adapters load the same weights.
pub const SLIMSAM_ONNX_REVISION: &str = "5850ab45f587c112167512ffef949107115e26a0";
/// Image encoder file inside the bundle.
pub const SAM_VISION_ENCODER_FILE: &str = "onnx/vision_encoder.onnx";
/// Prompt encoder and mask decoder file inside the bundle.
pub const SAM_MASK_DECODER_FILE: &str = "onnx/prompt_encoder_mask_decoder.onnx";

/// Side length of the square SAM encoder input.
pub const SAM_INPUT_SIZE: u32 = 1024;
#[cfg(feature = "onnx")]
const SAM_EMBEDDING_CHANNELS: usize = 256;
#[cfg(feature = "onnx")]
const SAM_EMBEDDING_SIZE: usize = 64;
const SAM_MASK_LOGIT_SIZE: usize = 256;
const SAM_IMAGE_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const SAM_IMAGE_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// Returns the pinned native SAM model spec. Resolving it downloads only when
/// the caller explicitly opts in through the model-runtime bundle options.
pub fn slimsam_onnx_model_spec() -> HuggingFaceModelSpec {
    HuggingFaceModelSpec::new(SLIMSAM_ONNX_REPO_ID, ModelTask::ImageSegmentation)
        .name(SLIMSAM_ONNX_MODEL_ID)
        .revision(SLIMSAM_ONNX_REVISION)
        .file("config.json")
        .file("preprocessor_config.json")
        .file(SAM_VISION_ENCODER_FILE)
        .file(SAM_MASK_DECODER_FILE)
}

#[derive(Debug, Clone, PartialEq, Eq)]
/// Encoder and decoder paths of a validated native SAM bundle.
pub struct SamOnnxBundleInfo {
    /// The vision encoder model path.
    pub vision_encoder_path: PathBuf,
    /// The prompt encoder and mask decoder model path.
    pub mask_decoder_path: PathBuf,
}

/// Validates that a resolved bundle carries both SAM ONNX files.
#[cfg(not(target_arch = "wasm32"))]
pub fn validate_sam_onnx_bundle(bundle: &model_runtime::ModelBundle) -> Result<SamOnnxBundleInfo> {
    if bundle.manifest.task != ModelTask::ImageSegmentation {
        return Err(DetectError::InvalidArgument(format!(
            "SAM ONNX bundle `{}` task must be image_segmentation, got {:?}",
            bundle.manifest.name, bundle.manifest.task
        )));
    }
    let file = |remote_path: &str| {
        bundle.file_path(remote_path).ok_or_else(|| {
            DetectError::InvalidArgument(format!(
                "SAM ONNX bundle `{}` is missing required file `{remote_path}`",
                bundle.manifest.name
            ))
        })
    };
    Ok(SamOnnxBundleInfo {
        vision_encoder_path: file(SAM_VISION_ENCODER_FILE)?,
        mask_decoder_path: file(SAM_MASK_DECODER_FILE)?,
    })
}

#[derive(Debug, Clone, PartialEq)]
/// The normalized, padded encoder input for one image.
pub struct SamImageTensor {
    /// CHW values of the padded 1024x1024 input.
    pub values: Vec<f32>,
    /// Width of the source image.
    pub original_width: u32,
    /// Height of the source image.
    pub original_height: u32,
    /// Width of the resized image inside the padded input.
    pub reshaped_width: u32,
    /// Height of the resized image inside the padded input.
    pub reshaped_height: u32,
}

/// Returns the resized `(width, height)` whose longest edge is 1024.
pub fn sam_reshaped_size(width: u32, height: u32) -> (u32, u32) {
    let scale = SAM_INPUT_SIZE as f64 / width.max(height) as f64;
    let resize = |value: u32| ((value as f64 * scale + 0.5) as u32).clamp(1, SAM_INPUT_SIZE);
    (resize(width), resize(height))
}

/// Resizes, normalizes and pads one image into the SAM encoder input.
pub fn sam_image_tensor(image: &ImageView<'_>) -> Result<SamImageTensor> {
    image.validate()?;
    if image.width == 0 || image.height == 0 {
        return Err(DetectError::InvalidArgument(
            "SAM segmentation requires a non-empty image".to_string(),
        ));
    }
    let (reshaped_width, reshaped_height) = sam_reshaped_size(image.width, image.height);
    let side = SAM_INPUT_SIZE as usize;
    let plane = side * side;
    let mut values = vec![0.0_f32; 3 * plane];
    let x_taps = bilinear_taps(image.width as usize, reshaped_width as usize);
    let y_taps = bilinear_taps(image.height as usize, reshaped_height as usize);
    for (y, &(y0, y1, wy)) in y_taps.iter().enumerate() {
        for (x, &(x0, x1, wx)) in x_taps.iter().enumerate() {
            let p00 = image.pixel_rgb(x0 as u32, y0 as u32);
            let p01 = image.pixel_rgb(x1 as u32, y0 as u32);
            let p10 = image.pixel_rgb(x0 as u32, y1 as u32);
            let p11 = image.pixel_rgb(x1 as u32, y1 as u32);
            for channel in 0..3 {
                let top = p00[channel] as f32 * (1.0 - wx) + p01[channel] as f32 * wx;
                let bottom = p10[channel] as f32 * (1.0 - wx) + p11[channel] as f32 * wx;
                let value = (top * (1.0 - wy) + bottom * wy) / 255.0;
                values[channel * plane + y * side + x] =
                    (value - SAM_IMAGE_MEAN[channel]) / SAM_IMAGE_STD[channel];
            }
        }
    }
    Ok(SamImageTensor {
        values,
        original_width: image.width,
        original_height: image.height,
        reshaped_width,
        reshaped_height,
    })
}

#[derive(Debug, Clone, PartialEq)]
/// Point prompt tensors in SAM input coordinates.
pub struct SamPointPrompt {
    /// Flattened `[x, y]` pairs scaled into the resized image.
    pub coordinates: Vec<f32>,
    /// One label per point: `1` foreground, `0` background.
    pub labels: Vec<i64>,
}

impl SamPointPrompt {
    /// Number of points in the prompt.
    pub fn len(&self) -> usize {
        self.labels.len()
    }

    /// Returns true when the prompt has no points.
    pub fn is_empty(&self) -> bool {
        self.labels.is_empty()
    }
}

/// Scales source-pixel points into the resized SAM input. Every point of a
/// cumulative interactive prompt is sent together, like the browser adapter.
pub fn sam_point_prompt(points: &[SegmentationPoint], tensor: &SamImageTensor) -> SamPointPrompt {
    let scale_x = tensor.reshaped_width as f32 / tensor.original_width as f32;
    let scale_y = tensor.reshaped_height as f32 / tensor.original_height as f32;
    let mut coordinates = Vec::with_capacity(points.len() * 2);
    let mut labels = Vec::with_capacity(points.len());
    for point in points {
        coordinates.push(point.x as f32 * scale_x);
        coordinates.push(point.y as f32 * scale_y);
        labels.push(match point.label {
            PointLabel::Foreground => 1,
            PointLabel::Background => 0,
        });
    }
    SamPointPrompt {
        coordinates,
        labels,
    }
}

#[derive(Debug, Clone, PartialEq)]
/// Image embeddings returned by the SAM vision encoder.
pub struct SamImageEmbeddings {
    /// `[1, 256, 64, 64]` image embeddings.
    pub image_embeddings: Vec<f32>,
    /// `[1, 256, 64, 64]` positional embeddings.
    pub image_positional_embeddings: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
/// Raw candidate masks returned by the SAM mask decoder.
pub struct SamDecoderOutput {
    /// Predicted IoU score per candidate mask.
    pub iou_scores: Vec<f32>,
    /// `[candidates, 256, 256]` mask logits.
    pub mask_logits: Vec<f32>,
}

/// Trait for native SAM encoder/decoder runner implementations.
pub trait SamOnnxRunner {
    /// Encodes one padded image tensor.
    fn encode_image(&mut self, tensor: &SamImageTensor) -> Result<SamImageEmbeddings>;

    /// Decodes candidate masks for one point prompt.
    fn decode_masks(
        &mut self,
        embeddings: &SamImageEmbeddings,
        prompt: &SamPointPrompt,
    ) -> Result<SamDecoderOutput>;
}

#[derive(Debug, Clone, Default)]
/// Runner used when native ONNX execution is not compiled in.
pub struct UnavailableSamOnnxRunner;

impl SamOnnxRunner for UnavailableSamOnnxRunner {
    fn encode_image(&mut self, _tensor: &SamImageTensor) -> Result<SamImageEmbeddings> {
        Err(unavailable())
    }

    fn decode_masks(
        &mut self,
        _embeddings: &SamImageEmbeddings,
        _prompt: &SamPointPrompt,
    ) -> Result<SamDecoderOutput> {
        Err(unavailable())
    }
}

fn unavailable() -> DetectError {
    DetectError::Source(
        "native SAM ONNX execution is unavailable; construct with a runner or enable `onnx`"
            .to_string(),
    )
}

#[cfg(feature = "onnx")]
#[derive(Debug)]
/// ONNX Runtime sessions for the SAM encoder and decoder.
pub struct SamOnnxSessions {
    vision_encoder: runtime_onnx::OnnxSession,
    mask_decoder: runtime_onnx::OnnxSession,
}

#[cfg(feature = "onnx")]
impl SamOnnxSessions {
    /// Loads both sessions from model files.
    pub fn from_files(
        vision_encoder: &std::path::Path,
        mask_decoder: &std::path::Path,
    ) -> Result<Self> {
        Ok(Self {
            vision_encoder: runtime_onnx::OnnxSession::from_file(vision_encoder)
                .map_err(runtime_onnx_error)?,
            mask_decoder: runtime_onnx::OnnxSession::from_file(mask_decoder)
                .map_err(runtime_onnx_error)?,
        })
    }
}

#[cfg(feature = "onnx")]
impl SamOnnxRunner for SamOnnxSessions {
    fn encode_image(&mut self, tensor: &SamImageTensor) -> Result<SamImageEmbeddings> {
        use runtime_onnx::OnnxRunner;

        let side = SAM_INPUT_SIZE as usize;
        let outputs = self
            .vision_encoder
            .run(vec![runtime_onnx::single_f32_input(
                "pixel_values",
                vec![1, 3, side, side],
                tensor.values.clone(),
            )
            .map_err(runtime_onnx_error)?])
            .map_err(runtime_onnx_error)?;
        let embedding_len = SAM_EMBEDDING_CHANNELS * SAM_EMBEDDING_SIZE * SAM_EMBEDDING_SIZE;
        let take = |name: &str, index: usize| -> Result<Vec<f32>> {
            let tensor = runtime_onnx::f32_output_by_name_or_index(&outputs, name, index)
                .map_err(runtime_onnx_error)?;
            if tensor.values.len() != embedding_len {
                return Err(DetectError::InvalidArgument(format!(
                    "SAM vision encoder output `{name}` has shape {:?}; expected [1, 256, 64, 64]",
                    tensor.shape
                )));
            }
            Ok(tensor.values.clone())
        };
        Ok(SamImageEmbeddings {
            image_embeddings: take("image_embeddings", 0)?,
            image_positional_embeddings: take("image_positional_embeddings", 1)?,
        })
    }

    fn decode_masks(
        &mut self,
        embeddings: &SamImageEmbeddings,
        prompt: &SamPointPrompt,
    ) -> Result<SamDecoderOutput> {
        use runtime_onnx::OnnxRunner;

        let embedding_shape = vec![
            1,
            SAM_EMBEDDING_CHANNELS,
            SAM_EMBEDDING_SIZE,
            SAM_EMBEDDING_SIZE,
        ];
        let inputs = vec![
            runtime_onnx::single_f32_input(
                "input_points",
                vec![1, 1, prompt.len(), 2],
                prompt.coordinates.clone(),
            ),
            runtime_onnx::single_i64_input(
                "input_labels",
                vec![1, 1, prompt.len()],
                prompt.labels.clone(),
            ),
            runtime_onnx::single_f32_input(
                "image_embeddings",
                embedding_shape.clone(),
                embeddings.image_embeddings.clone(),
            ),
            runtime_onnx::single_f32_input(
                "image_positional_embeddings",
                embedding_shape,
                embeddings.image_positional_embeddings.clone(),
            ),
        ]
        .into_iter()
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(runtime_onnx_error)?;
        let outputs = self.mask_decoder.run(inputs).map_err(runtime_onnx_error)?;
        let iou_scores = runtime_onnx::f32_output_by_name_or_index(&outputs, "iou_scores", 0)
            .map_err(runtime_onnx_error)?
            .values
            .clone();
        let mask_logits = runtime_onnx::f32_output_by_name_or_index(&outputs, "pred_masks", 1)
            .map_err(runtime_onnx_error)?
            .values
            .clone();
        Ok(SamDecoderOutput {
            iou_scores,
            mask_logits,
        })
    }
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

/// Upsamples SAM mask logits back to source-image dimensions and thresholds
/// them at zero. Returns one segment per non-empty candidate, sorted by
/// descending predicted IoU; with `multimask_output` disabled only the best
/// candidate is kept, which is what the browser adapter shows.
pub fn sam_segments_from_decoder_output(
    output: &SamDecoderOutput,
    tensor: &SamImageTensor,
    multimask_output: bool,
) -> Result<Vec<ImageSegment>> {
    let mask_len = SAM_MASK_LOGIT_SIZE * SAM_MASK_LOGIT_SIZE;
    let candidates = output.iou_scores.len();
    if candidates == 0 || output.mask_logits.len() != candidates * mask_len {
        return Err(DetectError::InvalidArgument(format!(
            "SAM decoder returned {} IoU score(s) and {} mask logit(s); expected {} logits per score",
            candidates,
            output.mask_logits.len(),
            mask_len
        )));
    }
    let mut order = (0..candidates).collect::<Vec<_>>();
    order.sort_by(|left, right| output.iou_scores[*right].total_cmp(&output.iou_scores[*left]));
    if !multimask_output {
        order.truncate(1);
    }

    let side = SAM_INPUT_SIZE as usize;
    let x_padded = bilinear_taps(SAM_MASK_LOGIT_SIZE, side);
    let y_padded = bilinear_taps(SAM_MASK_LOGIT_SIZE, side);
    let reshaped_width = tensor.reshaped_width as usize;
    let reshaped_height = tensor.reshaped_height as usize;
    let x_source = bilinear_taps(reshaped_width, tensor.original_width as usize);
    let y_source = bilinear_taps(reshaped_height, tensor.original_height as usize);

    let mut segments = Vec::with_capacity(order.len());
    for index in order {
        let logits = &output.mask_logits[index * mask_len..(index + 1) * mask_len];
        // Upsample to the padded encoder size, keeping only the unpadded crop.
        let mut cropped = vec![0.0_f32; reshaped_width * reshaped_height];
        for (y, &(y0, y1, wy)) in y_padded.iter().take(reshaped_height).enumerate() {
            for (x, &(x0, x1, wx)) in x_padded.iter().take(reshaped_width).enumerate() {
                cropped[y * reshaped_width + x] =
                    bilinear(logits, SAM_MASK_LOGIT_SIZE, x0, x1, wx, y0, y1, wy);
            }
        }
        let width = tensor.original_width as usize;
        let mut data = vec![0_u8; width * tensor.original_height as usize];
        for (y, &(y0, y1, wy)) in y_source.iter().enumerate() {
            for (x, &(x0, x1, wx)) in x_source.iter().enumerate() {
                if bilinear(&cropped, reshaped_width, x0, x1, wx, y0, y1, wy) > 0.0 {
                    data[y * width + x] = 255;
                }
            }
        }
        let mask = BinaryMask::new(tensor.original_width, tensor.original_height, data)?;
        if mask.active_pixels() == 0 {
            continue;
        }
        let score = output.iou_scores[index];
        segments.push(
            ImageSegment::new(mask)?
                .score(if score.is_finite() { score } else { 0.0 })
                .attribute("backend", "native-onnx-sam")
                .attribute("modelId", SLIMSAM_ONNX_MODEL_ID)
                .attribute("candidateIndex", index.to_string()),
        );
    }
    Ok(segments)
}

/// Native SAM point-prompt segmentation backend.
#[derive(Debug)]
pub struct SamOnnxSegmenter<R = UnavailableSamOnnxRunner> {
    runner: R,
}

#[cfg(all(not(feature = "onnx"), not(target_arch = "wasm32")))]
impl SamOnnxSegmenter<UnavailableSamOnnxRunner> {
    /// Builds a segmenter from a resolved bundle.
    pub fn from_bundle(bundle: model_runtime::ModelBundle) -> Result<Self> {
        validate_sam_onnx_bundle(&bundle)?;
        Ok(Self::from_runner(UnavailableSamOnnxRunner))
    }
}

#[cfg(feature = "onnx")]
impl SamOnnxSegmenter<SamOnnxSessions> {
    /// Builds a segmenter from a resolved bundle.
    pub fn from_bundle(bundle: model_runtime::ModelBundle) -> Result<Self> {
        let info = validate_sam_onnx_bundle(&bundle)?;
        Ok(Self::from_runner(SamOnnxSessions::from_files(
            &info.vision_encoder_path,
            &info.mask_decoder_path,
        )?))
    }
}

impl<R: SamOnnxRunner> SamOnnxSegmenter<R> {
    /// Builds a segmenter around an explicit runner.
    pub fn from_runner(runner: R) -> Self {
        Self { runner }
    }
}

impl<R: SamOnnxRunner> ImageSegmentationBackend for SamOnnxSegmenter<R> {
    fn segment_image(
        &mut self,
        image: &ImageView<'_>,
        request: &ImageSegmentationRequest,
    ) -> Result<Vec<ImageSegment>> {
        let prompt = &request.prompt;
        if prompt.automatic_mask_generation {
            return Err(DetectError::InvalidArgument(
                "native SAM segmentation supports point prompts only; automatic mask generation is not implemented".to_string(),
            ));
        }
        if !prompt.boxes.is_empty() {
            return Err(DetectError::InvalidArgument(
                "native SAM segmentation supports point prompts only; the pinned ONNX decoder has no box input".to_string(),
            ));
        }
        if prompt.points.is_empty() {
            return Err(DetectError::InvalidArgument(
                "native SAM segmentation requires at least one point prompt".to_string(),
            ));
        }
        let tensor = sam_image_tensor(image)?;
        let embeddings = self.runner.encode_image(&tensor)?;
        let output = self
            .runner
            .decode_masks(&embeddings, &sam_point_prompt(&prompt.points, &tensor))?;
        sam_segments_from_decoder_output(&output, &tensor, prompt.multimask_output)
    }
}

impl<R: SamOnnxRunner> ModelBackedImageSegmentationBackend for SamOnnxSegmenter<R> {
    fn model_spec(&self) -> HuggingFaceModelSpec {
        slimsam_onnx_model_spec()
    }
}

/// PyTorch `align_corners=False` bilinear source taps for each output index.
fn bilinear_taps(input: usize, output: usize) -> Vec<(usize, usize, f32)> {
    let scale = input as f64 / output as f64;
    (0..output)
        .map(|index| {
            let source = ((index as f64 + 0.5) * scale - 0.5).max(0.0);
            let lower = (source.floor() as usize).min(input - 1);
            let upper = (lower + 1).min(input - 1);
            (lower, upper, (source - lower as f64) as f32)
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn bilinear(
    plane: &[f32],
    width: usize,
    x0: usize,
    x1: usize,
    wx: f32,
    y0: usize,
    y1: usize,
    wy: f32,
) -> f32 {
    let top = plane[y0 * width + x0] * (1.0 - wx) + plane[y0 * width + x1] * wx;
    let bottom = plane[y1 * width + x0] * (1.0 - wx) + plane[y1 * width + x1] * wx;
    top * (1.0 - wy) + bottom * wy
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{segment_image_with_backend, ImageSegmentationPrompt};
    use image_analysis_core::OwnedImage;

    /// Returns logits that are positive on the left half of the 256 grid for
    /// candidate 0 and everywhere for candidate 1.
    struct FakeRunner {
        prompts: Vec<SamPointPrompt>,
    }

    impl SamOnnxRunner for FakeRunner {
        fn encode_image(&mut self, tensor: &SamImageTensor) -> Result<SamImageEmbeddings> {
            assert_eq!(tensor.values.len(), 3 * 1024 * 1024);
            Ok(SamImageEmbeddings {
                image_embeddings: Vec::new(),
                image_positional_embeddings: Vec::new(),
            })
        }

        fn decode_masks(
            &mut self,
            _embeddings: &SamImageEmbeddings,
            prompt: &SamPointPrompt,
        ) -> Result<SamDecoderOutput> {
            self.prompts.push(prompt.clone());
            let mut logits = vec![-1.0_f32; 3 * 256 * 256];
            for y in 0..256 {
                for x in 0..256 {
                    if x < 128 {
                        logits[y * 256 + x] = 1.0;
                    }
                    logits[256 * 256 + y * 256 + x] = 1.0;
                }
            }
            Ok(SamDecoderOutput {
                iou_scores: vec![0.9, 0.5, 0.7],
                mask_logits: logits,
            })
        }
    }

    fn image(width: u32, height: u32) -> OwnedImage {
        OwnedImage::new_rgb(width, height, vec![128; (width * height * 3) as usize]).unwrap()
    }

    #[test]
    fn reshaped_size_keeps_aspect_ratio_with_longest_edge_1024() {
        assert_eq!(sam_reshaped_size(640, 480), (1024, 768));
        assert_eq!(sam_reshaped_size(480, 640), (768, 1024));
        assert_eq!(sam_reshaped_size(2048, 1), (1024, 1));
    }

    #[test]
    fn image_tensor_pads_bottom_right_with_zero() {
        let source = image(640, 480);
        let tensor = sam_image_tensor(&source.as_view()).unwrap();
        let expected = (128.0 / 255.0 - SAM_IMAGE_MEAN[0]) / SAM_IMAGE_STD[0];
        assert!((tensor.values[0] - expected).abs() < 1e-5);
        assert!((tensor.values[767 * 1024 + 1023] - expected).abs() < 1e-5);
        assert_eq!(tensor.values[768 * 1024], 0.0);
    }

    #[test]
    fn point_prompt_scales_to_reshaped_input_and_keeps_every_point() {
        let tensor = sam_image_tensor(&image(640, 480).as_view()).unwrap();
        let prompt = sam_point_prompt(
            &[
                SegmentationPoint::foreground(320, 240),
                SegmentationPoint::background(10, 20),
            ],
            &tensor,
        );
        assert_eq!(prompt.coordinates, vec![512.0, 384.0, 16.0, 32.0]);
        assert_eq!(prompt.labels, vec![1, 0]);
    }

    #[test]
    fn single_mask_output_keeps_best_candidate_at_source_dimensions() {
        let source = image(640, 480);
        let mut backend = SamOnnxSegmenter::from_runner(FakeRunner {
            prompts: Vec::new(),
        });
        let request = ImageSegmentationRequest::new(
            ImageSegmentationPrompt::new().point(SegmentationPoint::foreground(100, 100)),
        );
        let segments =
            segment_image_with_backend(&mut backend, &source.as_view(), &request).unwrap();
        assert_eq!(segments.len(), 1);
        let segment = &segments[0];
        assert_eq!((segment.mask.width, segment.mask.height), (640, 480));
        assert_eq!(segment.score, Some(0.9));
        // Candidate 0 covers the left half of the padded 1024 input, which is
        // 512/1024 * 640 = 320 source columns.
        assert_eq!(segment.region.x, 0);
        assert!(
            (319..=321).contains(&segment.region.width),
            "{:?}",
            segment.region
        );
        assert_eq!(segment.region.height, 480);
    }

    #[test]
    fn multimask_output_sorts_non_empty_candidates_by_score() {
        let source = image(64, 48);
        let mut backend = SamOnnxSegmenter::from_runner(FakeRunner {
            prompts: Vec::new(),
        });
        let request = ImageSegmentationRequest::new(
            ImageSegmentationPrompt::new()
                .point(SegmentationPoint::foreground(1, 1))
                .point(SegmentationPoint::background(60, 40))
                .multimask_output(true),
        );
        let segments =
            segment_image_with_backend(&mut backend, &source.as_view(), &request).unwrap();
        let scores = segments
            .iter()
            .map(|segment| segment.score)
            .collect::<Vec<_>>();
        assert_eq!(
            scores,
            vec![Some(0.9), Some(0.5)],
            "empty candidate 2 is dropped"
        );
        assert_eq!(backend.runner.prompts[0].labels, vec![1, 0]);
    }

    #[test]
    fn rejects_box_and_automatic_prompts() {
        let source = image(64, 48);
        let mut backend = SamOnnxSegmenter::from_runner(FakeRunner {
            prompts: Vec::new(),
        });
        let boxed = ImageSegmentationRequest::new(ImageSegmentationPrompt::new().bounding_box(
            video_analysis_core::BoundingBox {
                x: 0,
                y: 0,
                width: 8,
                height: 8,
            },
        ));
        assert!(segment_image_with_backend(&mut backend, &source.as_view(), &boxed).is_err());
        let automatic = ImageSegmentationRequest::automatic_mask_generation();
        assert!(segment_image_with_backend(&mut backend, &source.as_view(), &automatic).is_err());
    }

    #[test]
    fn model_spec_pins_revision_and_both_onnx_files() {
        let spec = slimsam_onnx_model_spec();
        assert_eq!(spec.revision_value(), Some(SLIMSAM_ONNX_REVISION));
        let files = serde_json::to_string(&spec.files).unwrap();
        assert!(files.contains(SAM_VISION_ENCODER_FILE));
        assert!(files.contains(SAM_MASK_DECODER_FILE));
    }
}
