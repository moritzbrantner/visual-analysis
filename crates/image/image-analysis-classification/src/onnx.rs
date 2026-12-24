//! ONNX image classifier.

mod bundle;

use std::collections::BTreeMap;

use image_analysis_core::ImageView;
use image_analysis_processing::{
    preprocess_image_for_model, validate_image_model_preprocessing, ImageModelPreprocessing,
    ImageModelTensor,
};
use video_analysis_core::{DetectError, Result};

use crate::classification::{ImageClassification, ImageClassifierBackend};
#[cfg(feature = "local-onnx")]
use bundle::validate_onnx_classification_bundle;

pub use bundle::classification_options_from_bundle;

#[derive(Debug, Clone, PartialEq)]
/// Data type for ONNX image classification options.
pub struct OnnxImageClassificationOptions {
    /// The preprocessing value.
    pub preprocessing: ImageModelPreprocessing,
    /// The score threshold value.
    pub score_threshold: f32,
    /// The labels value.
    pub labels: BTreeMap<i64, String>,
    /// The top k value.
    pub top_k: usize,
}

impl Default for OnnxImageClassificationOptions {
    fn default() -> Self {
        Self {
            preprocessing: ImageModelPreprocessing::default(),
            score_threshold: 0.0,
            labels: BTreeMap::new(),
            top_k: 5,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
/// Data type for ONNX image classification output.
pub struct OnnxImageClassificationOutput {
    /// The class identifiers value.
    pub class_ids: Vec<i64>,
    /// The scores value.
    pub scores: Vec<f32>,
}

/// Trait for ONNX image classification runner implementations.
pub trait OnnxImageClassificationRunner {
    /// Runs image classification.
    fn run_image_classification(
        &mut self,
        input: &ImageModelTensor,
    ) -> Result<OnnxImageClassificationOutput>;
}

#[derive(Debug, Clone, Default)]
/// Data type for unavailable ONNX image classification runner.
pub struct UnavailableOnnxImageClassificationRunner;

impl OnnxImageClassificationRunner for UnavailableOnnxImageClassificationRunner {
    fn run_image_classification(
        &mut self,
        _input: &ImageModelTensor,
    ) -> Result<OnnxImageClassificationOutput> {
        Err(DetectError::Source(
            "native ONNX image classification execution is unavailable; construct with a runner or enable `local-onnx`"
                .to_string(),
        ))
    }
}

#[cfg(feature = "local-onnx")]
impl OnnxImageClassificationRunner for runtime_onnx::OnnxSession {
    fn run_image_classification(
        &mut self,
        input: &ImageModelTensor,
    ) -> Result<OnnxImageClassificationOutput> {
        use runtime_onnx::{OnnxRunner, OnnxTensor, OnnxTensorValue};

        let metadata = self.metadata().map_err(runtime_onnx_error)?;
        let input_name = runtime_onnx::input_name(&metadata, 0)
            .map_err(runtime_onnx_error)?
            .to_string();
        let outputs = self
            .run(vec![runtime_onnx::OnnxNamedTensor {
                name: input_name,
                tensor: OnnxTensorValue::F32(
                    OnnxTensor::new(
                        vec![
                            1,
                            input.channels,
                            input.height as usize,
                            input.width as usize,
                        ],
                        input.values.clone(),
                    )
                    .map_err(runtime_onnx_error)?,
                ),
            }])
            .map_err(runtime_onnx_error)?;
        let logits = outputs
            .iter()
            .find_map(|output| {
                runtime_onnx::f32_output_by_name_or_index(&outputs, &output.name, 0)
                    .ok()
                    .and_then(|tensor| classification_logits_from_tensor(tensor).ok())
            })
            .ok_or_else(|| {
                DetectError::InvalidArgument(
                    "ONNX image classification model did not return a logits tensor".to_string(),
                )
            })?;
        let probabilities = softmax(&logits);
        let mut ranked = probabilities
            .into_iter()
            .enumerate()
            .map(|(index, score)| (index as i64, score))
            .collect::<Vec<_>>();
        ranked.sort_by(|left, right| right.1.total_cmp(&left.1));
        Ok(OnnxImageClassificationOutput {
            class_ids: ranked.iter().map(|(class_id, _)| *class_id).collect(),
            scores: ranked.into_iter().map(|(_, score)| score).collect(),
        })
    }
}

#[derive(Debug)]
/// Data type for ONNX image classifier.
pub struct OnnxImageClassifier<R = UnavailableOnnxImageClassificationRunner> {
    options: OnnxImageClassificationOptions,
    runner: R,
}

#[cfg(not(feature = "local-onnx"))]
impl OnnxImageClassifier<UnavailableOnnxImageClassificationRunner> {
    /// Builds this value from bundle.
    pub fn from_bundle(bundle: model_runtime::ModelBundle) -> Result<Self> {
        Ok(Self {
            options: classification_options_from_bundle(&bundle)?,
            runner: UnavailableOnnxImageClassificationRunner,
        })
    }
}

#[cfg(feature = "local-onnx")]
impl OnnxImageClassifier<runtime_onnx::OnnxSession> {
    /// Builds this value from bundle.
    pub fn from_bundle(bundle: model_runtime::ModelBundle) -> Result<Self> {
        let info = validate_onnx_classification_bundle(&bundle)?;
        Ok(Self {
            options: classification_options_from_bundle(&bundle)?,
            runner: runtime_onnx::OnnxSession::from_file(info.model_path)
                .map_err(runtime_onnx_error)?,
        })
    }
}

impl<R: OnnxImageClassificationRunner> OnnxImageClassifier<R> {
    /// Builds this value from runner.
    pub fn from_runner(bundle: model_runtime::ModelBundle, runner: R) -> Result<Self> {
        Ok(Self {
            options: classification_options_from_bundle(&bundle)?,
            runner,
        })
    }

    /// Returns this value with options.
    pub fn with_options(options: OnnxImageClassificationOptions, runner: R) -> Result<Self> {
        validate_image_model_preprocessing(&options.preprocessing)?;
        validate_threshold(options.score_threshold)?;
        if options.top_k == 0 {
            return Err(DetectError::InvalidArgument(
                "ONNX classification top_k must be greater than zero".to_string(),
            ));
        }
        Ok(Self { options, runner })
    }

    /// Returns options.
    pub fn options(&self) -> &OnnxImageClassificationOptions {
        &self.options
    }
}

impl<R: OnnxImageClassificationRunner> ImageClassifierBackend for OnnxImageClassifier<R> {
    fn classify_image(&mut self, image: &ImageView<'_>) -> Result<Vec<ImageClassification>> {
        let input = preprocess_image_for_model(image, &self.options.preprocessing)?;
        let output = self.runner.run_image_classification(&input)?;
        if output.class_ids.len() != output.scores.len() {
            return Err(DetectError::InvalidArgument(
                "ONNX image classification outputs must have the same number of class ids and scores"
                    .to_string(),
            ));
        }
        let mut labels = output
            .class_ids
            .into_iter()
            .zip(output.scores)
            .filter(|(_, score)| score.is_finite() && *score >= self.options.score_threshold)
            .map(|(class_id, score)| {
                ImageClassification::new(
                    self.options
                        .labels
                        .get(&class_id)
                        .cloned()
                        .unwrap_or_else(|| format!("LABEL_{class_id}")),
                )
                .score(score)
            })
            .collect::<Vec<_>>();
        labels.sort_by(|left, right| {
            right
                .score
                .unwrap_or(0.0)
                .total_cmp(&left.score.unwrap_or(0.0))
        });
        labels.truncate(self.options.top_k);
        Ok(labels)
    }
}

fn validate_threshold(value: f32) -> Result<()> {
    if !value.is_finite() || !(0.0..=1.0).contains(&value) {
        return Err(DetectError::InvalidArgument(
            "ONNX score threshold must be finite and in the range 0..=1".to_string(),
        ));
    }
    Ok(())
}

#[cfg(feature = "local-onnx")]
fn classification_logits_from_tensor(tensor: &runtime_onnx::OnnxF32Tensor) -> Result<Vec<f32>> {
    if tensor.values.iter().any(|value| !value.is_finite()) {
        return Err(DetectError::InvalidArgument(
            "ONNX image classification logits must be finite".to_string(),
        ));
    }
    match tensor.shape.as_slice() {
        [classes] if *classes == tensor.values.len() => Ok(tensor.values.clone()),
        [1, classes] if *classes == tensor.values.len() => Ok(tensor.values.clone()),
        _ => Err(DetectError::InvalidArgument(format!(
            "unsupported ONNX image classification output shape `{:?}`",
            tensor.shape
        ))),
    }
}

#[cfg(feature = "local-onnx")]
fn softmax(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probabilities = logits
        .iter()
        .map(|value| (value - max).exp())
        .collect::<Vec<_>>();
    let total = probabilities.iter().sum::<f32>();
    if total <= f32::EPSILON || !total.is_finite() {
        return vec![0.0; logits.len()];
    }
    for probability in &mut probabilities {
        *probability /= total;
    }
    probabilities
}

#[cfg(feature = "local-onnx")]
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
