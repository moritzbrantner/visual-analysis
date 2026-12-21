//! Library-owned runtime surface for `image-analysis-segmentation`.

use image_analysis_core::contracts::{sample_image_json, ImagePayload};
use runtime_core::{
    describe_surface_response, structured_operation_response, OperationId, PackageSurface,
    RuntimeCapabilities, RuntimeRequirement, SurfaceExecutionMode, SurfaceExecutionPlan,
    SurfaceOperation, SurfaceRequest, SurfaceResponse, SurfaceSideEffect,
};
use serde::Deserialize;
use video_analysis_core::BoundingBox;

use crate::{
    default_sam_model_spec, slimsam_onnx_model_spec, BinaryMask, ImageSegment,
    ImageSegmentationPrompt, ImageSegmentationRequest, SamImagePreset, SegmentationPoint,
    SLIMSAM_ONNX_MODEL_ID,
};

/// Returns the package surface exposed by every transport wrapper.
pub fn package_surface() -> PackageSurface {
    PackageSurface {
        library: env!("CARGO_PKG_NAME").to_string(),
        version: env!("CARGO_PKG_VERSION").to_string(),
        capabilities: RuntimeCapabilities::pure_rust(),
        operations: vec![
            operation(
                "describe",
                "Describe package",
                "Image segmentation model metadata, prompt validation, and imported mask summaries.",
                serde_json::json!({"includeOperations": true}),
            ),
            operation(
                "image.segmentation.model",
                "SAM model",
                "Returns the default SAM model spec without downloading or running SAM.",
                serde_json::json!({}),
            ),
            operation(
                "image.segmentation.models",
                "SAM model catalog",
                "Returns every canonical SAM preset plus its prompt/output contract without downloading or running a model.",
                serde_json::json!({}),
            ),
            operation(
                "image.segmentation.promptSummary",
                "Prompt summary",
                "Validates segmentation prompt/request-shaped JSON and summarizes prompt controls.",
                serde_json::json!({"points": [{"x": 1, "y": 2, "label": "foreground"}], "boxes": [{"x": 0, "y": 0, "width": 8, "height": 8}], "multimaskOutput": true, "minMaskPixels": 4}),
            ),
            operation(
                "image.segmentation.maskSummary",
                "Mask summary",
                "Builds a binary mask from raw bytes or a rectangle and returns active pixels and bounds.",
                serde_json::json!({"width": 4, "height": 3, "rect": {"x": 1, "y": 1, "width": 2, "height": 1}}),
            ),
            operation(
                "image.segmentation.segment",
                "Segment with points",
                "Runs native ONNX SAM (pinned SlimSAM) on an in-memory image payload or local image path with cumulative foreground/background point prompts. Model downloads remain opt-in through autoDownload.",
                serde_json::json!({"image": sample_image_json(), "model": SLIMSAM_ONNX_MODEL_ID, "autoDownload": false, "points": [{"x": 1, "y": 1, "label": "foreground"}], "multimaskOutput": false, "minMaskPixels": 1}),
            ),
        ],
    }
}

fn operation(
    id: &str,
    name: &str,
    description: &str,
    example_request: serde_json::Value,
) -> SurfaceOperation {
    let mut operation = SurfaceOperation {
        id: OperationId::new(id),
        name: name.to_string(),
        description: Some(description.to_string()),
        curation: runtime_core::SurfaceOperationCuration::from_operation_id(id),
        input_schema: serde_json::json!({"type": "object", "additionalProperties": true, "xOperationCategory": runtime_core::operation_category(id)}),
        output_schema: serde_json::json!({"type": "object", "xOperationCategory": runtime_core::operation_category(id)}),
        example_request,
        wasm_supported: true,
        server_supported: true,
    };
    if id == "image.segmentation.segment" {
        let plan = model_execution_plan(id);
        operation.input_schema["xExecutionPlan"] =
            runtime_core::surface_execution_plan_value(&plan);
        operation.output_schema["xExecutionPlan"] =
            runtime_core::surface_execution_plan_value(&plan);
        operation.wasm_supported = false;
    }
    operation
}

fn model_execution_plan(operation: &str) -> SurfaceExecutionPlan {
    SurfaceExecutionPlan {
        operation: OperationId::new(operation),
        mode: SurfaceExecutionMode::InMemory,
        side_effects: vec![
            SurfaceSideEffect::ReadsFiles,
            SurfaceSideEffect::WritesFiles,
            SurfaceSideEffect::Network,
        ],
        cancellable: false,
        progress_unit: Some("masks".to_string()),
        expected_artifacts: Vec::new(),
        requirements: vec![
            RuntimeRequirement {
                name: "onnxruntime".to_string(),
                description: Some("ONNX Runtime CPU execution via runtime-onnx".to_string()),
                required: true,
            },
            RuntimeRequirement {
                name: "local-filesystem".to_string(),
                description: Some("Readable and writable .model-runtime bundle root".to_string()),
                required: true,
            },
            RuntimeRequirement {
                name: "hugging-face-access".to_string(),
                description: Some(
                    "Network access only when autoDownload is explicitly true".to_string(),
                ),
                required: false,
            },
        ],
        max_recommended_input_bytes: Some(16_777_216),
    }
}

/// Runs one library-owned operation.
pub fn run_surface_operation(request: SurfaceRequest) -> Result<SurfaceResponse, String> {
    let surface = package_surface();
    let operation = request.operation.clone();
    let value = match request.operation.as_str() {
        "describe" => return Ok(describe_surface_response(&surface, request)),
        "image.segmentation.model" => model_value(),
        "image.segmentation.models" => models_value(),
        "image.segmentation.promptSummary" => prompt_summary_value(parse_input(request.input)?)?,
        "image.segmentation.maskSummary" => mask_summary_value(parse_input(request.input)?)?,
        "image.segmentation.segment" => segment_value(parse_input(request.input)?)?,
        operation => {
            return Err(format!(
                "unsupported operation `{operation}` for {}",
                env!("CARGO_PKG_NAME")
            ))
        }
    };
    Ok(structured_operation_response(&surface, operation, value))
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct PromptSummaryInput {
    #[serde(default)]
    prompt: Option<PromptInput>,
    #[serde(default)]
    points: Vec<PointInput>,
    #[serde(default)]
    boxes: Vec<BoxInput>,
    #[serde(default)]
    automatic_mask_generation: bool,
    #[serde(default)]
    multimask_output: bool,
    #[serde(default = "default_min_mask_pixels")]
    min_mask_pixels: usize,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
struct SegmentInput {
    #[serde(default)]
    image: Option<ImagePayload>,
    #[serde(default)]
    image_path: Option<String>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    auto_download: bool,
    #[serde(default)]
    model_root: Option<String>,
    #[serde(default)]
    points: Vec<PointInput>,
    #[serde(default)]
    multimask_output: bool,
    #[serde(default = "default_min_mask_pixels")]
    min_mask_pixels: usize,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct PromptInput {
    #[serde(default)]
    points: Vec<PointInput>,
    #[serde(default)]
    boxes: Vec<BoxInput>,
    #[serde(default)]
    automatic_mask_generation: bool,
    #[serde(default)]
    multimask_output: bool,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct PointInput {
    x: u32,
    y: u32,
    #[serde(default = "default_point_label")]
    label: String,
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "camelCase")]
struct BoxInput {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct MaskInput {
    width: u32,
    height: u32,
    #[serde(default)]
    data: Option<Vec<u8>>,
    #[serde(default)]
    rect: Option<BoxInput>,
}

fn model_value() -> serde_json::Value {
    let spec = default_sam_model_spec();
    serde_json::json!({
        "model": {
            "name": spec.name,
            "repoId": spec.repo_id_value(),
            "revision": spec.revision_value(),
            "task": spec.task.as_protocol_str(),
            "files": spec.files
        }
    })
}

fn models_value() -> serde_json::Value {
    let default = SamImagePreset::default();
    let models = SamImagePreset::ALL
        .iter()
        .copied()
        .map(|preset| {
            let spec = preset.model_spec();
            serde_json::json!({
                "id": preset.as_str(),
                "name": spec.name,
                "repoId": spec.repo_id_value(),
                "revision": spec.revision_value(),
                "task": spec.task.as_protocol_str(),
                "files": spec.files,
                "default": preset == default,
                "executionStatus": "model-spec-only",
                "requiresBackend": true,
                "downloadPolicy": "no-download-from-metadata-surface",
                "requestModes": ["point", "box", "automatic-mask-generation"],
                "multimaskOutput": true,
                "canonicalOutput": "ImageSegment"
            })
        })
        .collect::<Vec<_>>();
    let native = slimsam_onnx_model_spec();
    serde_json::json!({
        "models": models,
        "nativeModels": [{
            "id": SLIMSAM_ONNX_MODEL_ID,
            "name": native.name,
            "repoId": native.repo_id_value(),
            "revision": native.revision_value(),
            "task": native.task.as_protocol_str(),
            "files": native.files,
            "executionStatus": "native-onnx",
            "downloadPolicy": "opt-in-auto-download",
            "requestModes": ["point"],
            "multimaskOutput": true,
            "canonicalOutput": "ImageSegment"
        }],
        "execution": {
            "implementedByThisPackage": true,
            "backendContract": "ImageSegmentationBackend",
            "modelExecutionOperation": "image.segmentation.segment",
            "requestModes": ["point"]
        }
    })
}

fn prompt_summary_value(input: PromptSummaryInput) -> Result<serde_json::Value, String> {
    let merged_prompt = input.prompt.unwrap_or(PromptInput {
        points: input.points,
        boxes: input.boxes,
        automatic_mask_generation: input.automatic_mask_generation,
        multimask_output: input.multimask_output,
    });
    let mut prompt = points_prompt(merged_prompt.points)?;
    prompt.automatic_mask_generation = merged_prompt.automatic_mask_generation;
    prompt.multimask_output = merged_prompt.multimask_output;
    for region in merged_prompt.boxes {
        prompt = prompt.bounding_box(region.bounding_box()?);
    }
    let request = ImageSegmentationRequest::new(prompt).min_mask_pixels(input.min_mask_pixels);
    Ok(serde_json::json!({
        "pointCount": request.prompt.points.len(),
        "boxCount": request.prompt.boxes.len(),
        "hasBox": !request.prompt.boxes.is_empty(),
        "automaticMaskGeneration": request.prompt.automatic_mask_generation,
        "multimaskOutput": request.prompt.multimask_output,
        "minMaskPixels": request.min_mask_pixels
    }))
}

fn points_prompt(points: Vec<PointInput>) -> Result<ImageSegmentationPrompt, String> {
    let mut prompt = ImageSegmentationPrompt::new();
    for point in points {
        prompt = prompt.point(match point.label.as_str() {
            "foreground" | "fg" | "positive" => SegmentationPoint::foreground(point.x, point.y),
            "background" | "bg" | "negative" => SegmentationPoint::background(point.x, point.y),
            other => return Err(format!("unsupported point label `{other}`")),
        });
    }
    Ok(prompt)
}

fn segment_value(mut input: SegmentInput) -> Result<serde_json::Value, String> {
    match (&input.image, &input.image_path) {
        (Some(_), Some(_)) => {
            return Err(
                "image.segmentation.segment accepts either image or imagePath, not both"
                    .to_string(),
            )
        }
        (None, None) => {
            return Err("image.segmentation.segment requires image or imagePath".to_string())
        }
        _ => {}
    }
    let model = input.model.as_deref().unwrap_or(SLIMSAM_ONNX_MODEL_ID);
    if model != SLIMSAM_ONNX_MODEL_ID {
        return Err(format!(
            "unsupported segmentation model `{model}`; expected `{SLIMSAM_ONNX_MODEL_ID}`"
        ));
    }
    if input.points.is_empty() {
        return Err("image.segmentation.segment requires at least one point".to_string());
    }
    let request = ImageSegmentationRequest::new(
        points_prompt(std::mem::take(&mut input.points))?.multimask_output(input.multimask_output),
    )
    .min_mask_pixels(input.min_mask_pixels);
    run_native_segmentation(input, request)
}

#[cfg(target_arch = "wasm32")]
fn run_native_segmentation(
    _input: SegmentInput,
    _request: ImageSegmentationRequest,
) -> Result<serde_json::Value, String> {
    Err("image.segmentation.segment runs native ONNX SAM and is unavailable in WASM".to_string())
}

#[cfg(not(target_arch = "wasm32"))]
fn run_native_segmentation(
    input: SegmentInput,
    request: ImageSegmentationRequest,
) -> Result<serde_json::Value, String> {
    use crate::{segment_image_with_backend, SamOnnxSegmenter};
    use model_runtime::ModelBundleResolveOptions;
    use std::path::PathBuf;

    let mut options = ModelBundleResolveOptions {
        auto_download: input.auto_download,
        download_progress: input.auto_download,
        ..ModelBundleResolveOptions::default()
    };
    if let Some(model_root) = input.model_root {
        options.bundle_root = PathBuf::from(model_root);
    }
    let bundle_path = options.bundle_root.display().to_string();
    let bundle = model_runtime::resolve_or_download_bundle(&slimsam_onnx_model_spec(), &options)
        .map_err(|error| error.to_string())?;
    let mut segmenter = SamOnnxSegmenter::from_bundle(bundle).map_err(|error| error.to_string())?;

    let owned;
    let view = if let Some(image) = &input.image {
        image.view().map_err(|error| error.to_string())?
    } else {
        let path = input.image_path.as_deref().expect("validated imagePath");
        owned = image_analysis_io::read_image(path)
            .map_err(|error| format!("failed to read segmentation image `{path}`: {error}"))?;
        owned.as_view()
    };
    let segments = segment_image_with_backend(&mut segmenter, &view, &request)
        .map_err(|error| error.to_string())?;

    Ok(serde_json::json!({
        "executed": true,
        "nativeOnly": true,
        "wasmSupported": false,
        "count": segments.len(),
        "segments": segments.iter().map(segment_json).collect::<Vec<_>>(),
        "imageSize": {"width": view.width, "height": view.height},
        "modelId": SLIMSAM_ONNX_MODEL_ID,
        "bundlePath": bundle_path,
        "runtime": "onnx",
        "autoDownload": input.auto_download,
        "multimaskOutput": request.prompt.multimask_output,
        "minMaskPixels": request.min_mask_pixels
    }))
}

/// Serializes a segment with a row-major run-length mask whose counts
/// alternate inactive/active runs, starting with an inactive run.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
fn segment_json(segment: &ImageSegment) -> serde_json::Value {
    let mut counts = Vec::new();
    let mut active = false;
    let mut run = 0_u64;
    for &value in &segment.mask.data {
        if (value != 0) != active {
            counts.push(run);
            active = !active;
            run = 0;
        }
        run += 1;
    }
    counts.push(run);
    serde_json::json!({
        "score": segment.score,
        "region": {
            "x": segment.region.x,
            "y": segment.region.y,
            "width": segment.region.width,
            "height": segment.region.height
        },
        "activePixels": segment.mask.active_pixels(),
        "attributes": segment.attributes,
        "mask": {
            "width": segment.mask.width,
            "height": segment.mask.height,
            "encoding": "rle-row-major-inactive-first",
            "counts": counts
        }
    })
}

fn mask_summary_value(input: MaskInput) -> Result<serde_json::Value, String> {
    let mask = if let Some(rect) = input.rect {
        BinaryMask::filled_rect(input.width, input.height, rect.bounding_box()?)
    } else {
        BinaryMask::new(
            input.width,
            input.height,
            input
                .data
                .ok_or_else(|| "mask data or rect is required".to_string())?,
        )
    }
    .map_err(|error| error.to_string())?;
    let bounds = mask.bounding_box();
    Ok(serde_json::json!({
        "width": mask.width,
        "height": mask.height,
        "activePixels": mask.active_pixels(),
        "boundingBox": bounds.map(|region| serde_json::json!({
            "x": region.x,
            "y": region.y,
            "width": region.width,
            "height": region.height
        }))
    }))
}

impl BoxInput {
    fn bounding_box(self) -> Result<BoundingBox, String> {
        BoundingBox::new(self.x, self.y, self.width, self.height).map_err(|error| error.to_string())
    }
}

fn parse_input<T: for<'de> Deserialize<'de>>(input: serde_json::Value) -> Result<T, String> {
    serde_json::from_value(input).map_err(|error| format!("invalid request: {error}"))
}

fn default_min_mask_pixels() -> usize {
    1
}

fn default_point_label() -> String {
    "foreground".to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn package_surface_lists_segmentation_operations() {
        let ids = package_surface()
            .operations
            .into_iter()
            .map(|operation| operation.id.0)
            .collect::<Vec<_>>();
        assert!(ids.contains(&"image.segmentation.model".to_string()));
        assert!(ids.contains(&"image.segmentation.models".to_string()));
        assert!(ids.contains(&"image.segmentation.maskSummary".to_string()));
    }

    #[test]
    fn model_catalog_is_explicit_about_presets_and_missing_execution_backend() {
        let response = run_surface_operation(SurfaceRequest {
            operation: OperationId::new("image.segmentation.models"),
            input: serde_json::json!({}),
        })
        .expect("model catalog");
        let models = response.value["models"].as_array().expect("models array");
        assert_eq!(models.len(), SamImagePreset::ALL.len());
        assert_eq!(models[0]["id"], "sam-vit-base");
        assert_eq!(models[1]["id"], "sam-vit-large");
        assert_eq!(models[2]["id"], "sam-vit-huge");
        assert_eq!(models[0]["default"], true);
        assert!(models
            .iter()
            .all(|model| model["executionStatus"] == "model-spec-only"));
        assert_eq!(
            response.value["execution"]["implementedByThisPackage"],
            true
        );
        assert_eq!(
            response.value["execution"]["backendContract"],
            "ImageSegmentationBackend"
        );
        assert_eq!(
            response.value["execution"]["modelExecutionOperation"],
            "image.segmentation.segment"
        );
        let native = &response.value["nativeModels"][0];
        assert_eq!(native["id"], SLIMSAM_ONNX_MODEL_ID);
        assert_eq!(native["revision"], crate::SLIMSAM_ONNX_REVISION);
    }

    #[test]
    fn segment_validates_request_before_bundle_resolution() {
        let run = |input: serde_json::Value| {
            run_surface_operation(SurfaceRequest {
                operation: OperationId::new("image.segmentation.segment"),
                input,
            })
            .expect_err("invalid segment request")
        };
        assert!(run(serde_json::json!({"points": [{"x": 1, "y": 1}]})).contains("requires image"));
        assert!(run(serde_json::json!({"imagePath": "x.png", "model": "sam-vit-base", "points": [{"x": 1, "y": 1}]}))
            .contains("unsupported segmentation model"));
        assert!(run(serde_json::json!({"imagePath": "x.png"})).contains("at least one point"));
    }

    #[test]
    fn segment_json_encodes_mask_runs_inactive_first() {
        let mask = BinaryMask::filled_rect(4, 2, BoundingBox::new(1, 0, 2, 1).unwrap()).unwrap();
        let value = segment_json(&ImageSegment::new(mask).unwrap().score(0.5));
        assert_eq!(value["mask"]["counts"], serde_json::json!([1, 2, 5]));
        assert_eq!(value["activePixels"], 2);
    }

    #[test]
    fn mask_summary_builds_rect_mask() {
        let response = run_surface_operation(SurfaceRequest {
            operation: OperationId::new("image.segmentation.maskSummary"),
            input: serde_json::json!({"width": 4, "height": 3, "rect": {"x": 1, "y": 1, "width": 2, "height": 1}}),
        })
        .expect("mask summary");
        assert_eq!(response.value["activePixels"], 2);
        assert_eq!(response.value["boundingBox"]["x"], 1);
    }

    #[test]
    fn prompt_summary_rejects_unknown_point_label() {
        let error = run_surface_operation(SurfaceRequest {
            operation: OperationId::new("image.segmentation.promptSummary"),
            input: serde_json::json!({"points": [{"x": 1, "y": 2, "label": "maybe"}]}),
        })
        .expect_err("bad point label");
        assert!(error.contains("unsupported point label"));
    }
}
