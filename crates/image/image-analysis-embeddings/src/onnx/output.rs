//! Runs an embedding session and selects, checks and normalizes its vector.

#[cfg(feature = "onnx")]
use image_analysis_processing::ImageModelTensor;
use video_analysis_core::{DetectError, Result};

#[cfg(feature = "onnx")]
use super::runtime_onnx_error;

#[cfg(any(feature = "onnx", test))]
const EMBEDDING_OUTPUT_NAME_HINTS: &[&str] =
    &["image_embeds", "embeds", "embedding", "pooler_output"];

pub(super) fn select_embedding_vector(
    outputs: &[runtime_onnx::OnnxF32Tensor],
    expected_size: Option<usize>,
) -> Result<Vec<f32>> {
    let vector = outputs
        .iter()
        .find(|tensor| expected_size.is_none_or(|size| tensor.values.len() == size))
        .ok_or_else(|| {
            let sizes = outputs
                .iter()
                .map(|tensor| tensor.values.len().to_string())
                .collect::<Vec<_>>()
                .join(", ");
            let expected = expected_size
                .map(|size| size.to_string())
                .unwrap_or_else(|| "any".to_string());
            DetectError::InvalidArgument(format!(
                "ONNX embedding output was missing expected vector size {expected}; available vector sizes: [{}]",
                sizes
            ))
        })?
        .values
        .clone();
    validate_embedding_vector(&vector)?;
    Ok(vector)
}

#[cfg(test)]
fn select_embedding_vector_from_named_outputs(
    outputs: &[runtime_onnx::OnnxNamedTensor],
    expected_size: Option<usize>,
) -> Result<Vec<f32>> {
    let ordered = ordered_embedding_f32_outputs(outputs);
    select_embedding_vector(&ordered, expected_size)
}

#[cfg(any(feature = "onnx", test))]
fn ordered_embedding_f32_outputs(
    outputs: &[runtime_onnx::OnnxNamedTensor],
) -> Vec<runtime_onnx::OnnxF32Tensor> {
    let mut selected = Vec::new();
    if let Some((preferred_index, tensor)) =
        outputs
            .iter()
            .enumerate()
            .find_map(|(index, output)| match &output.tensor {
                runtime_onnx::OnnxTensorValue::F32(tensor)
                    if embedding_output_name_is_preferred(&output.name) =>
                {
                    Some((index, tensor.clone()))
                }
                _ => None,
            })
    {
        selected.push(tensor);
        selected.extend(outputs.iter().enumerate().filter_map(|(index, output)| {
            if index == preferred_index {
                return None;
            }
            match &output.tensor {
                runtime_onnx::OnnxTensorValue::F32(tensor) => Some(tensor.clone()),
                _ => None,
            }
        }));
        return selected;
    }
    selected.extend(outputs.iter().filter_map(|output| match &output.tensor {
        runtime_onnx::OnnxTensorValue::F32(tensor) => Some(tensor.clone()),
        _ => None,
    }));
    selected
}

#[cfg(any(feature = "onnx", test))]
fn embedding_output_name_is_preferred(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    EMBEDDING_OUTPUT_NAME_HINTS
        .iter()
        .any(|hint| name.contains(hint))
}

fn validate_embedding_vector(vector: &[f32]) -> Result<()> {
    if vector.is_empty() {
        return Err(DetectError::InvalidArgument(
            "ONNX embedding output vector must not be empty".to_string(),
        ));
    }
    if vector.iter().any(|value| !value.is_finite()) {
        return Err(DetectError::InvalidArgument(
            "ONNX embedding output vector values must be finite".to_string(),
        ));
    }
    Ok(())
}

pub(super) fn normalize_vector(vector: &mut [f32]) {
    let norm = vector.iter().map(|value| value * value).sum::<f32>().sqrt();
    if norm > f32::EPSILON && norm.is_finite() {
        for value in vector {
            *value /= norm;
        }
    }
}

#[cfg(feature = "onnx")]
pub(super) fn run_session_f32_outputs(
    session: &mut runtime_onnx::OnnxSession,
    input: &ImageModelTensor,
) -> Result<Vec<runtime_onnx::OnnxF32Tensor>> {
    use runtime_onnx::{OnnxRunner, OnnxTensor, OnnxTensorValue};

    let metadata = session.metadata().map_err(runtime_onnx_error)?;
    let input_name = runtime_onnx::input_name(&metadata, 0)
        .map_err(runtime_onnx_error)?
        .to_string();
    let outputs = session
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
    let selected = ordered_embedding_f32_outputs(&outputs);
    if selected.is_empty() {
        return Err(DetectError::InvalidArgument(
            "ONNX embedding session returned no f32 outputs".to_string(),
        ));
    }
    Ok(selected)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::tensor;

    fn named_tensor(name: &str, values: Vec<f32>) -> runtime_onnx::OnnxNamedTensor {
        runtime_onnx::OnnxNamedTensor {
            name: name.to_string(),
            tensor: runtime_onnx::OnnxTensorValue::F32(tensor(values)),
        }
    }

    #[test]
    fn named_embedding_output_wins_over_fallback() {
        let outputs = vec![
            named_tensor("last_hidden_state", vec![9.0, 9.0]),
            named_tensor("image_embeds", vec![3.0, 4.0]),
        ];
        let vector = select_embedding_vector_from_named_outputs(&outputs, Some(2)).unwrap();
        assert_eq!(vector, vec![3.0, 4.0]);
    }

    #[test]
    fn named_pooler_output_wins_over_fallback() {
        let outputs = vec![
            named_tensor("last_hidden_state", vec![9.0, 9.0]),
            named_tensor("pooler_output", vec![5.0, 12.0]),
        ];
        let vector = select_embedding_vector_from_named_outputs(&outputs, Some(2)).unwrap();
        assert_eq!(vector, vec![5.0, 12.0]);
    }

    #[test]
    fn embedding_output_falls_back_to_first_f32_tensor() {
        let outputs = vec![named_tensor("last_hidden_state", vec![1.0, 2.0])];
        let vector = select_embedding_vector_from_named_outputs(&outputs, None).unwrap();
        assert_eq!(vector, vec![1.0, 2.0]);
    }
}
