//! Encoder and decoder runs, greedy token generation and output checks.

use video_analysis_core::{DetectError, Result};

#[cfg(feature = "local-onnx")]
use super::bundle::{read_json, OnnxCaptioningBundleInfo};
#[cfg(feature = "local-onnx")]
use super::OnnxImageCaptioningOptions;
use super::{runtime_onnx_error, validate_captioning_max_tokens};

pub(super) fn greedy_decode_token_ids<F>(
    decoder_start_token_id: u32,
    eos_token_id: u32,
    max_new_tokens: usize,
    mut next_logits: F,
) -> Result<Vec<u32>>
where
    F: FnMut(&[u32]) -> Result<Vec<f32>>,
{
    validate_captioning_max_tokens(max_new_tokens)?;
    let mut input_ids = vec![decoder_start_token_id];
    let mut generated = Vec::new();
    for _ in 0..max_new_tokens {
        let logits = next_logits(&input_ids)?;
        let next = argmax(&logits)?;
        if next == eos_token_id {
            break;
        }
        input_ids.push(next);
        generated.push(next);
    }
    Ok(generated)
}

fn argmax(values: &[f32]) -> Result<u32> {
    values
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, value)| value.is_finite())
        .max_by(|left, right| left.1.total_cmp(&right.1))
        .map(|(index, _)| index as u32)
        .ok_or_else(|| {
            DetectError::InvalidArgument("ONNX caption decoder logits were empty".to_string())
        })
}

#[cfg(feature = "local-onnx")]
pub(super) fn resolve_captioning_token_ids(
    options: &mut OnnxImageCaptioningOptions,
    tokenizer: &tokenizers::Tokenizer,
    info: &OnnxCaptioningBundleInfo,
) -> Result<()> {
    let tokenizer_config = info
        .tokenizer_config_path
        .as_deref()
        .map(read_json)
        .transpose()?;
    if options.decoder_start_token_id.is_none() {
        options.decoder_start_token_id = tokenizer_special_id(
            tokenizer,
            tokenizer_config.as_ref(),
            &["decoder_start_token", "bos_token", "cls_token"],
            &["<|startoftext|>", "<s>", "[CLS]"],
        );
    }
    if options.eos_token_id.is_none() {
        options.eos_token_id = tokenizer_special_id(
            tokenizer,
            tokenizer_config.as_ref(),
            &["eos_token", "sep_token"],
            &["<|endoftext|>", "</s>", "[SEP]"],
        );
    }
    if options.pad_token_id.is_none() {
        options.pad_token_id = tokenizer_special_id(
            tokenizer,
            tokenizer_config.as_ref(),
            &["pad_token"],
            &["<|endoftext|>", "<pad>", "[PAD]"],
        )
        .or(options.eos_token_id);
    }
    Ok(())
}

#[cfg(feature = "local-onnx")]
fn tokenizer_special_id(
    tokenizer: &tokenizers::Tokenizer,
    tokenizer_config: Option<&serde_json::Value>,
    config_keys: &[&str],
    fallback_tokens: &[&str],
) -> Option<u32> {
    fallback_tokens
        .iter()
        .copied()
        .chain(config_keys.iter().filter_map(|key| {
            tokenizer_config.and_then(|config| special_token_from_config(config, key))
        }))
        .find_map(|token| tokenizer.token_to_id(token))
}

#[cfg(feature = "local-onnx")]
fn special_token_from_config<'a>(config: &'a serde_json::Value, key: &str) -> Option<&'a str> {
    let value = config.get(key)?;
    value
        .as_str()
        .or_else(|| value.get("content").and_then(serde_json::Value::as_str))
}

#[cfg(feature = "local-onnx")]
pub(super) fn run_caption_encoder(
    encoder: &mut runtime_onnx::OnnxSession,
    input: &image_analysis_processing::ImageModelTensor,
) -> Result<runtime_onnx::OnnxF32Tensor> {
    use runtime_onnx::{OnnxRunner, OnnxTensor, OnnxTensorValue};

    let metadata = encoder.metadata().map_err(runtime_onnx_error)?;
    let input_name = runtime_onnx::input_name(&metadata, 0)
        .map_err(runtime_onnx_error)?
        .to_string();
    let outputs = encoder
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
    runtime_onnx::first_f32_output(&outputs)
        .map(Clone::clone)
        .map_err(runtime_onnx_error)
        .and_then(|tensor| {
            validate_encoder_hidden_states(&tensor)?;
            Ok(tensor)
        })
}

#[cfg(feature = "local-onnx")]
pub(super) fn run_caption_decoder(
    decoder: &mut runtime_onnx::OnnxSession,
    input_ids: &[u32],
    encoder_hidden_states: &runtime_onnx::OnnxF32Tensor,
) -> Result<Vec<f32>> {
    use runtime_onnx::{OnnxRunner, OnnxTensor, OnnxTensorValue};

    let metadata = decoder.metadata().map_err(runtime_onnx_error)?;
    let input_ids_name = find_input_name(&metadata, &["input_ids"], 0)?;
    let hidden_name = find_input_name(
        &metadata,
        &["encoder_hidden_states", "encoder_outputs", "hidden_states"],
        1,
    )?;
    let mut inputs = vec![
        runtime_onnx::OnnxNamedTensor {
            name: input_ids_name,
            tensor: OnnxTensorValue::I64(
                OnnxTensor::new(
                    vec![1, input_ids.len()],
                    input_ids.iter().map(|id| i64::from(*id)).collect(),
                )
                .map_err(runtime_onnx_error)?,
            ),
        },
        runtime_onnx::OnnxNamedTensor {
            name: hidden_name,
            tensor: OnnxTensorValue::F32(encoder_hidden_states.clone()),
        },
    ];
    if let Some(mask_name) = metadata
        .inputs
        .iter()
        .find(|input| input.name.contains("encoder_attention_mask"))
        .map(|input| input.name.clone())
    {
        let sequence_len = encoder_hidden_states.shape.get(1).copied().unwrap_or(1);
        inputs.push(runtime_onnx::OnnxNamedTensor {
            name: mask_name,
            tensor: OnnxTensorValue::I64(
                OnnxTensor::new(vec![1, sequence_len], vec![1_i64; sequence_len])
                    .map_err(runtime_onnx_error)?,
            ),
        });
    }
    let outputs = decoder.run(inputs).map_err(runtime_onnx_error)?;
    let logits = caption_logits_output(&outputs)?;
    final_token_logits(logits)
}

#[cfg(feature = "local-onnx")]
fn find_input_name(
    metadata: &runtime_onnx::OnnxSessionMetadata,
    needles: &[&str],
    fallback_index: usize,
) -> Result<String> {
    metadata
        .inputs
        .iter()
        .find(|input| needles.iter().any(|needle| input.name.contains(needle)))
        .or_else(|| metadata.inputs.get(fallback_index))
        .map(|input| input.name.clone())
        .ok_or_else(|| {
            DetectError::InvalidArgument(format!(
                "ONNX caption decoder is missing input #{fallback_index}"
            ))
        })
}

fn caption_logits_output(
    outputs: &[runtime_onnx::OnnxNamedTensor],
) -> Result<&runtime_onnx::OnnxF32Tensor> {
    runtime_onnx::f32_output_by_preferred_name_or_index(outputs, &["logits"], 0)
        .map_err(runtime_onnx_error)
}

fn validate_encoder_hidden_states(tensor: &runtime_onnx::OnnxF32Tensor) -> Result<()> {
    match tensor.shape.as_slice() {
        [batch, sequence, hidden] if *batch > 0 && *sequence > 0 && *hidden > 0 => Ok(()),
        shape => Err(DetectError::InvalidArgument(format!(
            "ONNX caption encoder hidden states must have shape `[batch, sequence, hidden]`, got `{shape:?}`"
        ))),
    }
}

fn final_token_logits(tensor: &runtime_onnx::OnnxF32Tensor) -> Result<Vec<f32>> {
    let vocab = match tensor.shape.as_slice() {
        [sequence, vocab] if *sequence > 0 && *vocab > 0 => *vocab,
        [batch, sequence, vocab] if *batch > 0 && *sequence > 0 && *vocab > 0 => *vocab,
        shape => {
            return Err(DetectError::InvalidArgument(format!(
                "ONNX caption logits must have shape `[sequence, vocab]` or `[batch, sequence, vocab]`, got `{shape:?}`"
            )))
        }
    };
    if tensor.values.len() < vocab {
        return Err(DetectError::InvalidArgument(
            "ONNX caption logits values do not match shape".to_string(),
        ));
    }
    Ok(tensor.values[tensor.values.len() - vocab..].to_vec())
}

pub(super) fn validate_decoded_caption_text(text: &str) -> Result<()> {
    if text.trim().is_empty() {
        return Err(DetectError::InvalidArgument(
            "ONNX image captioning decoded an empty caption".to_string(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::onnx::{validate_captioning_options, OnnxImageCaptioningOptions};

    #[test]
    fn greedy_decode_stops_on_eos() {
        let mut calls = 0;
        let generated = greedy_decode_token_ids(1, 3, 8, |_| {
            calls += 1;
            Ok(match calls {
                1 => vec![0.0, 0.0, 8.0, 0.0],
                _ => vec![0.0, 0.0, 0.0, 9.0],
            })
        })
        .unwrap();
        assert_eq!(generated, vec![2]);
        assert_eq!(calls, 2);
    }

    #[test]
    fn greedy_decode_excludes_eos_token_from_payload() {
        let generated =
            greedy_decode_token_ids(1, 2, 8, |_| Ok(vec![0.0, 0.0, 10.0, 1.0])).unwrap();
        assert!(generated.is_empty());
    }

    #[test]
    fn greedy_decode_honors_token_limit() {
        let generated = greedy_decode_token_ids(1, 9, 3, |_| Ok(vec![0.0, 0.0, 1.0])).unwrap();
        assert_eq!(generated, vec![2, 2, 2]);
    }

    #[test]
    fn captioning_options_validate_required_token_ids() {
        let missing = OnnxImageCaptioningOptions::default();
        assert!(validate_captioning_options(&missing).is_err());

        let missing_eos = OnnxImageCaptioningOptions {
            decoder_start_token_id: Some(1),
            ..OnnxImageCaptioningOptions::default()
        };
        let err = validate_captioning_options(&missing_eos).unwrap_err();
        assert!(err.to_string().contains("eos_token_id"));

        let present = OnnxImageCaptioningOptions {
            decoder_start_token_id: Some(1),
            eos_token_id: Some(2),
            ..OnnxImageCaptioningOptions::default()
        };
        assert!(validate_captioning_options(&present).is_ok());
    }

    #[test]
    fn encoder_hidden_states_accepts_rank_three() {
        let tensor = runtime_onnx::OnnxF32Tensor::new(vec![1, 2, 3], vec![0.0; 6]).unwrap();
        validate_encoder_hidden_states(&tensor).unwrap();
    }

    #[test]
    fn final_token_logits_selects_last_position() {
        let tensor =
            runtime_onnx::OnnxF32Tensor::new(vec![1, 2, 3], vec![0.1, 0.2, 0.3, 1.0, 2.0, 3.0])
                .unwrap();
        assert_eq!(final_token_logits(&tensor).unwrap(), vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn final_token_logits_supports_implicit_batch_shape() {
        let tensor =
            runtime_onnx::OnnxF32Tensor::new(vec![2, 3], vec![0.1, 0.2, 0.3, 1.0, 2.0, 3.0])
                .unwrap();
        assert_eq!(final_token_logits(&tensor).unwrap(), vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn caption_logits_output_prefers_logits_name() {
        let outputs = vec![
            runtime_onnx::OnnxNamedTensor {
                name: "past_key_values".to_string(),
                tensor: runtime_onnx::OnnxTensorValue::F32(
                    runtime_onnx::OnnxF32Tensor::new(vec![1, 1, 2], vec![1.0, 2.0]).unwrap(),
                ),
            },
            runtime_onnx::OnnxNamedTensor {
                name: "logits".to_string(),
                tensor: runtime_onnx::OnnxTensorValue::F32(
                    runtime_onnx::OnnxF32Tensor::new(vec![1, 1, 3], vec![3.0, 4.0, 5.0]).unwrap(),
                ),
            },
        ];
        assert_eq!(
            final_token_logits(caption_logits_output(&outputs).unwrap()).unwrap(),
            vec![3.0, 4.0, 5.0]
        );
    }

    #[test]
    fn final_token_logits_rejects_unsupported_shape() {
        let tensor = runtime_onnx::OnnxF32Tensor::new(vec![3], vec![1.0, 2.0, 3.0]).unwrap();
        let err = final_token_logits(&tensor).unwrap_err();
        assert!(err.to_string().contains("[3]"));
    }

    #[test]
    fn encoder_hidden_states_rejects_unsupported_shape() {
        let tensor = runtime_onnx::OnnxF32Tensor::new(vec![1, 3], vec![1.0, 2.0, 3.0]).unwrap();
        let err = validate_encoder_hidden_states(&tensor).unwrap_err();
        assert!(err.to_string().contains("hidden states"));
    }

    #[test]
    fn empty_decoded_caption_is_rejected() {
        let err = validate_decoded_caption_text("  ").unwrap_err();
        assert!(err.to_string().contains("empty caption"));
    }
}
