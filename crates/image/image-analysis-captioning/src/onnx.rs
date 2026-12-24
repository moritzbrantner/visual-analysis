//! ONNX encoder-decoder captioner.

mod bundle;
#[cfg(any(feature = "local-onnx", test))]
mod generation;

#[cfg(not(feature = "local-onnx"))]
use std::path::PathBuf;

use image_analysis_core::ImageView;
#[cfg(any(feature = "local-onnx", test))]
use image_analysis_processing::validate_image_model_preprocessing;
use image_analysis_processing::{preprocess_image_for_model, ImageModelPreprocessing};
use video_analysis_core::{DetectError, Result};

use crate::caption::{ImageCaption, ImageCaptionerBackend};
use bundle::validate_onnx_captioning_bundle;
#[cfg(feature = "local-onnx")]
use generation::{
    greedy_decode_token_ids, resolve_captioning_token_ids, run_caption_decoder,
    run_caption_encoder, validate_decoded_caption_text,
};

pub use bundle::captioning_options_from_bundle;

#[derive(Debug, Clone, PartialEq)]
/// Data type for ONNX image captioning options.
pub struct OnnxImageCaptioningOptions {
    /// The preprocessing value.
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

impl Default for OnnxImageCaptioningOptions {
    fn default() -> Self {
        Self {
            preprocessing: ImageModelPreprocessing {
                input_width: 224,
                input_height: 224,
                rescale_factor: 1.0 / 255.0,
                mean: [0.5, 0.5, 0.5],
                std: [0.5, 0.5, 0.5],
                channel_order: image_analysis_processing::ChannelOrder::Rgb,
            },
            max_new_tokens: 32,
            decoder_start_token_id: None,
            eos_token_id: None,
            pad_token_id: None,
        }
    }
}

#[derive(Debug)]
/// Data type for ONNX image captioner.
pub struct OnnxImageCaptioner {
    options: OnnxImageCaptioningOptions,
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

impl OnnxImageCaptioner {
    /// Builds this value from bundle.
    pub fn from_bundle(bundle: model_runtime::ModelBundle) -> Result<Self> {
        let info = validate_onnx_captioning_bundle(&bundle)?;
        #[cfg(not(feature = "local-onnx"))]
        let options = captioning_options_from_bundle(&bundle)?;
        #[cfg(feature = "local-onnx")]
        let mut options = captioning_options_from_bundle(&bundle)?;
        #[cfg(feature = "local-onnx")]
        {
            let tokenizer =
                tokenizers::Tokenizer::from_file(&info.tokenizer_path).map_err(|err| {
                    DetectError::Source(format!(
                        "failed to load tokenizer `{}`: {err}",
                        info.tokenizer_path.display()
                    ))
                })?;
            resolve_captioning_token_ids(&mut options, &tokenizer, &info)?;
            validate_captioning_options(&options)?;
            return Ok(Self {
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
            options,
            encoder_path: info.encoder_path,
            decoder_path: info.decoder_path,
            tokenizer_path: info.tokenizer_path,
        })
    }

    /// Returns options.
    pub fn options(&self) -> &OnnxImageCaptioningOptions {
        &self.options
    }
}

impl ImageCaptionerBackend for OnnxImageCaptioner {
    fn caption_image(&mut self, image: &ImageView<'_>) -> Result<Vec<ImageCaption>> {
        let input = preprocess_image_for_model(image, &self.options.preprocessing)?;
        #[cfg(feature = "local-onnx")]
        {
            validate_captioning_options(&self.options)?;
            let encoder_hidden_states = run_caption_encoder(&mut self.encoder, &input)?;
            let decoder_start_token_id = self.options.decoder_start_token_id.ok_or_else(|| {
                DetectError::InvalidArgument(
                    "ONNX image captioning requires decoder_start_token_id".to_string(),
                )
            })?;
            let eos_token_id = self.options.eos_token_id.ok_or_else(|| {
                DetectError::InvalidArgument(
                    "ONNX image captioning requires eos_token_id".to_string(),
                )
            })?;
            let generated = greedy_decode_token_ids(
                decoder_start_token_id,
                eos_token_id,
                self.options.max_new_tokens,
                |input_ids| {
                    run_caption_decoder(&mut self.decoder, input_ids, &encoder_hidden_states)
                },
            )?;
            let text = self
                .tokenizer
                .decode(&generated, true)
                .map_err(|err| DetectError::Source(format!("failed to decode caption: {err}")))?
                .trim()
                .to_string();
            validate_decoded_caption_text(&text)?;
            Ok(vec![ImageCaption::new(text)])
        }

        #[cfg(not(feature = "local-onnx"))]
        {
            let _ = input;
            let _ = (&self.encoder_path, &self.decoder_path, &self.tokenizer_path);
            Err(DetectError::Source(
                "native ONNX image caption decoding is not available in this build path"
                    .to_string(),
            ))
        }
    }
}

#[cfg(any(feature = "local-onnx", test))]
fn validate_captioning_options(options: &OnnxImageCaptioningOptions) -> Result<()> {
    validate_image_model_preprocessing(&options.preprocessing)?;
    validate_captioning_max_tokens(options.max_new_tokens)?;
    if options.decoder_start_token_id.is_none() {
        return Err(DetectError::InvalidArgument(
            "ONNX image captioning requires decoder_start_token_id".to_string(),
        ));
    }
    if options.eos_token_id.is_none() {
        return Err(DetectError::InvalidArgument(
            "ONNX image captioning requires eos_token_id".to_string(),
        ));
    }
    Ok(())
}

fn validate_captioning_max_tokens(max_new_tokens: usize) -> Result<()> {
    if max_new_tokens == 0 {
        return Err(DetectError::InvalidArgument(
            "ONNX image captioning max_new_tokens must be greater than zero".to_string(),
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
