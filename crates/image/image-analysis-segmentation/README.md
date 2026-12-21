# image-analysis-segmentation

Image segmentation primitives and SAM model defaults for `moritzbrantner-video-analysis`.

## Feature flags

- `onnx`: runs the native SAM backend through ONNX Runtime (`runtime-onnx`).
  Without it, `SamOnnxSegmenter::from_bundle` validates the bundle but returns
  an "unavailable" error on execution.
- `external-tests`: enables `onnx` for the opt-in native acceptance test.

## Runtime Surface

- Workflow operations: `image.segmentation.segment` runs native SAM with
  foreground/background point prompts on an image payload or `imagePath`;
  `image.segmentation.maskSummary` summarizes raw or rectangle-built masks.
- Debug operations: `image.segmentation.model`, `image.segmentation.models`,
  `image.segmentation.promptSummary`, and `describe` inspect model metadata,
  prompt controls, and package metadata.
- Only `image.segmentation.segment` touches model files. It downloads only
  when `autoDownload` is `true`, and it is native-only (not WASM).

## Native SAM (`SamOnnxSegmenter`)

The native backend runs the Transformers.js ONNX export of
`Xenova/slimsam-77-uniform` pinned at revision
`5850ab45f587c112167512ffef949107115e26a0`. That is the same model and revision
as the browser adapter in `site/vision-models.js`, and the bundle files are
explicit (`onnx/vision_encoder.onnx`, `onnx/prompt_encoder_mask_decoder.onnx`,
`config.json` and `preprocessor_config.json`).

- Pre- and post-processing follow the `SamProcessor` defaults: the longest edge
  is resized to 1024, the image is normalized and padded bottom/right, and mask
  logits are upsampled, cropped and resized back to the source image. Masks are
  then thresholded at zero, so returned masks always have the source dimensions.
- Point prompts are cumulative. Interactive callers resend every accumulated
  point, as the browser adapter does.
- With `multimask_output` disabled, the backend keeps the best predicted-IoU
  candidate, which is what the browser adapter shows. With it enabled, it
  returns every non-empty candidate in descending score order.
- Box prompts and automatic mask generation are rejected: the pinned decoder
  export has no box input.
- Semantics match the browser adapter. Numerical parity with it is not
  claimed.

Acceptance (requires ONNX Runtime via `ORT_DYLIB_PATH`; it downloads about
40 MB once into `.model-runtime`):

```bash
bash scripts/setup_visual_acceptance_fixtures.sh
cargo test -p moenarch-image-analysis-segmentation --features external-tests \
  --test external_onnx_smoke -- --ignored
```

## Backend execution contract

Use `segment_image_with_backend` as the standard Rust execution seam for an
`ImageSegmentationBackend`. The helper keeps request/result policy in this
package instead of duplicating it across model backends: manual prompts must be
present and inside the source image, automatic-mask generation cannot be mixed
with explicit point/box prompts, returned masks must match the source image and
their declared bounds, `min_mask_pixels` is enforced centrally, and a backend
must not return multiple accepted masks when `multimask_output` is disabled.

Model loading, inference and runtime-specific policy stay backend concerns.
`SamOnnxSegmenter` is the built-in native backend. The `facebook/sam-vit-*`
presets in the model catalog are still spec-only: they are described, never
downloaded or executed.

## Example

```rust
# fn main() -> Result<(), Box<dyn std::error::Error>> {
use image_analysis_segmentation::{
    ImageSegmentationPrompt, ImageSegmentationRequest, SegmentationPoint,
};

let prompt = ImageSegmentationPrompt::new()
    .point(SegmentationPoint::foreground(200, 120))
    .multimask_output(false);

let request = ImageSegmentationRequest::new(prompt);
let _ = request.min_mask_pixels(32);
# Ok(())
# }
```

## Related crates

- `image-analysis-core`
- `image-analysis-detection`
- `image-analysis-classification, image-analysis-embeddings, image-analysis-captioning, image-analysis-ocr, image-analysis-segmentation, or image-analysis-detection`
