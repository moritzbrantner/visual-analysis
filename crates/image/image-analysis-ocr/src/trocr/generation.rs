//! TrOCR encoder and decoder runs, greedy token generation and output checks.

use video_analysis_core::{DetectError, Result};

#[cfg(feature = "local-onnx")]
use super::bundle::{read_json, OnnxTrOcrBundleInfo};
#[cfg(feature = "local-onnx")]
use super::OnnxTrOcrOptions;
use super::{runtime_onnx_error, validate_trocr_max_tokens};

pub(super) fn greedy_decode_trocr_token_ids<F>(
    decoder_start_token_id: u32,
    eos_token_id: u32,
    max_new_tokens: usize,
    mut next_logits: F,
) -> Result<Vec<u32>>
where
    F: FnMut(&[u32]) -> Result<Vec<f32>>,
{
    validate_trocr_max_tokens(max_new_tokens)?;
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
            DetectError::InvalidArgument("ONNX TrOCR decoder logits were empty".to_string())
        })
}

#[cfg(feature = "local-onnx")]
pub(super) fn resolve_trocr_token_ids(
    options: &mut OnnxTrOcrOptions,
    tokenizer: &tokenizers::Tokenizer,
    info: &OnnxTrOcrBundleInfo,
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
            &["<s>", "[CLS]", "<|startoftext|>"],
        );
    }
    if options.eos_token_id.is_none() {
        options.eos_token_id = tokenizer_special_id(
            tokenizer,
            tokenizer_config.as_ref(),
            &["eos_token", "sep_token"],
            &["</s>", "[SEP]", "<|endoftext|>"],
        );
    }
    if options.pad_token_id.is_none() {
        options.pad_token_id = tokenizer_special_id(
            tokenizer,
            tokenizer_config.as_ref(),
            &["pad_token"],
            &["<pad>", "[PAD]", "</s>"],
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
pub(super) fn run_trocr_encoder(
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
        .cloned()
        .map_err(runtime_onnx_error)
        .and_then(|tensor| {
            validate_encoder_hidden_states(&tensor)?;
            Ok(tensor)
        })
}

#[cfg(feature = "local-onnx")]
pub(super) fn run_trocr_decoder(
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
    let logits = trocr_logits_output(&outputs)?;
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
                "ONNX TrOCR decoder is missing input #{fallback_index}"
            ))
        })
}

pub(super) fn trocr_logits_output(
    outputs: &[runtime_onnx::OnnxNamedTensor],
) -> Result<&runtime_onnx::OnnxF32Tensor> {
    runtime_onnx::f32_output_by_preferred_name_or_index(outputs, &["logits"], 0)
        .map_err(runtime_onnx_error)
}

pub(super) fn validate_encoder_hidden_states(tensor: &runtime_onnx::OnnxF32Tensor) -> Result<()> {
    match tensor.shape.as_slice() {
        [batch, sequence, hidden] if *batch > 0 && *sequence > 0 && *hidden > 0 => Ok(()),
        shape => Err(DetectError::InvalidArgument(format!(
            "ONNX TrOCR encoder hidden states must have shape `[batch, sequence, hidden]`, got `{shape:?}`"
        ))),
    }
}

pub(super) fn final_token_logits(tensor: &runtime_onnx::OnnxF32Tensor) -> Result<Vec<f32>> {
    let vocab = match tensor.shape.as_slice() {
        [sequence, vocab] if *sequence > 0 && *vocab > 0 => *vocab,
        [batch, sequence, vocab] if *batch > 0 && *sequence > 0 && *vocab > 0 => *vocab,
        shape => {
            return Err(DetectError::InvalidArgument(format!(
                "ONNX TrOCR logits must have shape `[sequence, vocab]` or `[batch, sequence, vocab]`, got `{shape:?}`"
            )))
        }
    };
    if tensor.values.len() < vocab {
        return Err(DetectError::InvalidArgument(
            "ONNX TrOCR logits values do not match shape".to_string(),
        ));
    }
    Ok(tensor.values[tensor.values.len() - vocab..].to_vec())
}

pub(super) fn validate_decoded_ocr_text(text: &str) -> Result<()> {
    if text.trim().is_empty() {
        return Err(DetectError::InvalidArgument(
            "ONNX TrOCR decoded empty OCR text".to_string(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_decoder_stops_on_eos_and_rejects_empty_logits() {
        let mut calls = 0;
        let generated = greedy_decode_trocr_token_ids(1, 3, 8, |_| {
            calls += 1;
            Ok(match calls {
                1 => vec![0.0, 0.0, 8.0, 0.0],
                _ => vec![0.0, 0.0, 0.0, 9.0],
            })
        })
        .unwrap();
        assert_eq!(generated, vec![2]);
        assert_eq!(calls, 2);

        let error = greedy_decode_trocr_token_ids(1, 3, 8, |_| Ok(Vec::new()))
            .unwrap_err()
            .to_string();
        assert!(error.contains("logits"));
        assert!(validate_decoded_ocr_text(" ").is_err());
    }
}
