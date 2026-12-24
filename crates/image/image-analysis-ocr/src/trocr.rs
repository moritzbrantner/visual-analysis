//! Native ONNX TrOCR backend.

mod bundle;
#[cfg(any(feature = "local-onnx", test))]
mod generation;

use std::path::PathBuf;

use image_analysis_core::ImageView;
#[cfg(feature = "local-onnx")]
use image_analysis_processing::preprocess_image_for_model;
#[cfg(any(feature = "local-onnx", test))]
use image_analysis_processing::validate_image_model_preprocessing;
use image_analysis_processing::ImageModelPreprocessing;
use model_runtime::HuggingFaceModelSpec;
use video_analysis_core::{DetectError, Result};

use crate::backend::{ModelBackedOcrBackend, OcrBackend, OcrRequest};
use crate::catalog::OcrPreset;
use crate::document::OcrDocument;
#[cfg(feature = "local-onnx")]
use crate::document::{OcrTextBlock, OcrTextLine, OcrToken};
use bundle::{bundle_spec, validate_onnx_trocr_bundle};
#[cfg(feature = "local-onnx")]
use generation::{
    greedy_decode_trocr_token_ids, resolve_trocr_token_ids, run_trocr_decoder, run_trocr_encoder,
    validate_decoded_ocr_text,
};

pub use bundle::onnx_trocr_options_from_bundle;

#[derive(Debug, Clone, PartialEq, Eq)]
/// Options for resolving a local OCR model bundle.
pub struct OcrLocalModelOptions {
    /// OCR preset to resolve.
    pub preset: OcrPreset,
    /// Root directory containing model-runtime bundles.
    pub bundle_root: PathBuf,
    /// Whether missing bundles may be downloaded.
    pub auto_download: bool,
    /// Whether downloads should report progress.
    pub download_progress: bool,
    /// Optional Hugging Face token.
    pub hf_token: Option<String>,
    /// Optional Hugging Face cache directory.
    pub cache_dir: Option<PathBuf>,
    /// Maximum download retries.
    pub max_retries: usize,
}

impl Default for OcrLocalModelOptions {
    fn default() -> Self {
        Self {
            preset: OcrPreset::TrOcrBasePrintedOnnx,
            bundle_root: PathBuf::from(".model-runtime"),
            auto_download: false,
            download_progress: false,
            hf_token: None,
            cache_dir: None,
            max_retries: 1,
        }
    }
}

impl OcrLocalModelOptions {
    /// Converts to model-runtime bundle resolution options.
    pub fn bundle_resolve_options(&self) -> model_runtime::ModelBundleResolveOptions {
        model_runtime::ModelBundleResolveOptions {
            bundle_root: self.bundle_root.clone(),
            auto_download: self.auto_download,
            download_progress: self.download_progress,
            hf_token: self.hf_token.clone(),
            cache_dir: self.cache_dir.clone(),
            max_retries: self.max_retries,
            overwrite: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
/// Options for ONNX TrOCR execution.
pub struct OnnxTrOcrOptions {
    /// Image preprocessing options.
    pub preprocessing: ImageModelPreprocessing,
    /// Maximum generated token count.
    pub max_new_tokens: usize,
    /// Decoder start token id.
    pub decoder_start_token_id: Option<u32>,
    /// End-of-sequence token id.
    pub eos_token_id: Option<u32>,
    /// Padding token id.
    pub pad_token_id: Option<u32>,
}

impl Default for OnnxTrOcrOptions {
    fn default() -> Self {
        Self {
            preprocessing: ImageModelPreprocessing {
                input_width: 384,
                input_height: 384,
                rescale_factor: 1.0 / 255.0,
                mean: [0.5, 0.5, 0.5],
                std: [0.5, 0.5, 0.5],
                channel_order: image_analysis_processing::ChannelOrder::Rgb,
            },
            max_new_tokens: 128,
            decoder_start_token_id: None,
            eos_token_id: None,
            pad_token_id: None,
        }
    }
}

#[derive(Debug)]
/// ONNX TrOCR OCR backend.
pub struct OnnxTrOcrBackend {
    spec: HuggingFaceModelSpec,
    pub(crate) options: OnnxTrOcrOptions,
    #[cfg(not(feature = "local-onnx"))]
    encoder_path: PathBuf,
    #[cfg(not(feature = "local-onnx"))]
    decoder_path: PathBuf,
    #[cfg(not(feature = "local-onnx"))]
    tokenizer_path: PathBuf,
    #[cfg(feature = "local-onnx")]
    encoder: runtime_onnx::OnnxSession,
    #[cfg(feature = "local-onnx")]
    decoder: runtime_onnx::OnnxSession,
    #[cfg(feature = "local-onnx")]
    tokenizer: tokenizers::Tokenizer,
}

impl OnnxTrOcrBackend {
    /// Resolves and builds the backend from local model options.
    pub fn from_local_model(options: OcrLocalModelOptions) -> Result<Self> {
        #[cfg(not(feature = "local-onnx"))]
        {
            let _ = options;
            Err(local_onnx_feature_error())
        }
        #[cfg(feature = "local-onnx")]
        {
            let spec = options.preset.model_spec();
            let bundle_options = options.bundle_resolve_options();
            let bundle = model_runtime::resolve_or_download_bundle(&spec, &bundle_options)
                .map_err(model_runtime_error)?;
            Self::from_bundle(bundle)
        }
    }

    /// Builds this backend from a model-runtime bundle.
    pub fn from_bundle(bundle: model_runtime::ModelBundle) -> Result<Self> {
        let info = validate_onnx_trocr_bundle(&bundle)?;
        #[cfg(not(feature = "local-onnx"))]
        let options = onnx_trocr_options_from_bundle(&bundle)?;
        #[cfg(feature = "local-onnx")]
        let mut options = onnx_trocr_options_from_bundle(&bundle)?;

        #[cfg(feature = "local-onnx")]
        {
            let tokenizer =
                tokenizers::Tokenizer::from_file(&info.tokenizer_path).map_err(|err| {
                    DetectError::Source(format!(
                        "failed to load tokenizer `{}`: {err}",
                        info.tokenizer_path.display()
                    ))
                })?;
            resolve_trocr_token_ids(&mut options, &tokenizer, &info)?;
            validate_trocr_options(&options)?;
            // The early return is required while the registry-path tail below exists without this feature.
            #[allow(clippy::needless_return)]
            return Ok(Self {
                spec: bundle_spec(&bundle),
                options,
                encoder: runtime_onnx::OnnxSession::from_file(&info.encoder_path)
                    .map_err(runtime_onnx_error)?,
                decoder: runtime_onnx::OnnxSession::from_file(&info.decoder_path)
                    .map_err(runtime_onnx_error)?,
                tokenizer,
            });
        }

        #[cfg(not(feature = "local-onnx"))]
        Ok(Self {
            spec: bundle_spec(&bundle),
            options,
            encoder_path: info.encoder_path,
            decoder_path: info.decoder_path,
            tokenizer_path: info.tokenizer_path,
        })
    }

    /// Returns ONNX TrOCR options.
    pub fn options(&self) -> &OnnxTrOcrOptions {
        &self.options
    }
}

impl OcrBackend for OnnxTrOcrBackend {
    fn recognize_image(
        &mut self,
        image: &ImageView<'_>,
        request: &OcrRequest,
    ) -> Result<OcrDocument> {
        #[cfg(feature = "local-onnx")]
        {
            validate_trocr_options(&self.options)?;
            let input = preprocess_image_for_model(image, &self.options.preprocessing)?;
            let encoder_hidden_states = run_trocr_encoder(&mut self.encoder, &input)?;
            let decoder_start_token_id = self.options.decoder_start_token_id.ok_or_else(|| {
                DetectError::InvalidArgument(
                    "ONNX TrOCR requires decoder_start_token_id".to_string(),
                )
            })?;
            let eos_token_id = self.options.eos_token_id.ok_or_else(|| {
                DetectError::InvalidArgument("ONNX TrOCR requires eos_token_id".to_string())
            })?;
            let generated = greedy_decode_trocr_token_ids(
                decoder_start_token_id,
                eos_token_id,
                self.options.max_new_tokens,
                |input_ids| run_trocr_decoder(&mut self.decoder, input_ids, &encoder_hidden_states),
            )?;
            let text = self
                .tokenizer
                .decode(&generated, true)
                .map_err(|err| DetectError::Source(format!("failed to decode OCR text: {err}")))?
                .trim()
                .to_string();
            validate_decoded_ocr_text(&text)?;
            let mut line = OcrTextLine::new(text.clone())?;
            if request.include_tokens {
                for token in text.split_whitespace() {
                    if let Ok(ocr_token) = OcrToken::new(token) {
                        line = line.token(ocr_token);
                    }
                }
            }
            let block = OcrTextBlock::paragraph(text.clone())?.line(line);
            let language = request.languages.first().cloned();
            let mut document = OcrDocument::new(text, image.width, image.height)?
                .block(block)
                .attribute(
                    "modelId",
                    self.spec.repo_id_value().unwrap_or("").to_string(),
                )
                .attribute("runtime", "onnx");
            if let Some(language) = language {
                document = document.language(language);
            }
            Ok(document)
        }

        #[cfg(not(feature = "local-onnx"))]
        {
            let _ = (image, request);
            let _ = (&self.encoder_path, &self.decoder_path, &self.tokenizer_path);
            Err(local_onnx_feature_error())
        }
    }
}

impl ModelBackedOcrBackend for OnnxTrOcrBackend {
    fn model_spec(&self) -> HuggingFaceModelSpec {
        self.spec.clone()
    }
}

#[cfg(any(feature = "local-onnx", test))]
fn validate_trocr_options(options: &OnnxTrOcrOptions) -> Result<()> {
    validate_image_model_preprocessing(&options.preprocessing)?;
    validate_trocr_max_tokens(options.max_new_tokens)?;
    if options.decoder_start_token_id.is_none() {
        return Err(DetectError::InvalidArgument(
            "ONNX TrOCR requires decoder_start_token_id".to_string(),
        ));
    }
    if options.eos_token_id.is_none() {
        return Err(DetectError::InvalidArgument(
            "ONNX TrOCR requires eos_token_id".to_string(),
        ));
    }
    Ok(())
}

fn validate_trocr_max_tokens(max_new_tokens: usize) -> Result<()> {
    if max_new_tokens == 0 {
        return Err(DetectError::InvalidArgument(
            "ONNX TrOCR max_new_tokens must be greater than zero".to_string(),
        ));
    }
    Ok(())
}

#[cfg(any(feature = "local-onnx", test))]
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

#[cfg(feature = "local-onnx")]
fn model_runtime_error(error: model_runtime::ModelRuntimeError) -> DetectError {
    match error {
        model_runtime::ModelRuntimeError::InvalidArgument(message) => {
            DetectError::InvalidArgument(message)
        }
        model_runtime::ModelRuntimeError::Source(message) => DetectError::Source(message),
        model_runtime::ModelRuntimeError::Io(error) => DetectError::Io(error),
        // The standalone visual-analysis and downstream corpus builds can pin
        // different Foundation revisions. New runtime error variants must remain
        // visible to OCR callers without requiring an in-lockstep release.
        #[allow(unreachable_patterns)]
        other => DetectError::Source(other.to_string()),
    }
}

#[cfg(not(feature = "local-onnx"))]
fn local_onnx_feature_error() -> DetectError {
    DetectError::Source(
        "native ONNX TrOCR OCR execution requires building image-analysis-ocr with the `local-onnx` feature"
            .to_string(),
    )
}

#[cfg(test)]
mod tests {
    use super::generation::{
        final_token_logits, trocr_logits_output, validate_encoder_hidden_states,
    };
    use super::*;

    #[test]
    fn onnx_trocr_options_and_logits_validate_shapes() {
        let missing = OnnxTrOcrOptions::default();
        assert!(validate_trocr_options(&missing).is_err());
        let present = OnnxTrOcrOptions {
            decoder_start_token_id: Some(1),
            eos_token_id: Some(2),
            ..OnnxTrOcrOptions::default()
        };
        assert!(validate_trocr_options(&present).is_ok());

        let hidden = runtime_onnx::OnnxF32Tensor::new(vec![1, 2, 3], vec![0.0; 6]).unwrap();
        assert!(validate_encoder_hidden_states(&hidden).is_ok());
        let logits =
            runtime_onnx::OnnxF32Tensor::new(vec![1, 2, 3], vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
                .unwrap();
        assert_eq!(final_token_logits(&logits).unwrap(), vec![3.0, 4.0, 5.0]);
        let outputs = vec![runtime_onnx::OnnxNamedTensor {
            name: "logits".to_string(),
            tensor: runtime_onnx::OnnxTensorValue::F32(logits),
        }];
        assert_eq!(trocr_logits_output(&outputs).unwrap().shape, vec![1, 2, 3]);
    }
}
