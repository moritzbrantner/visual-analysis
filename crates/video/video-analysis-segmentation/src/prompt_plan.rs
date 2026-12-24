//! Validates and normalizes a prompt before any model runs.

use image_analysis_segmentation::PointLabel;
use video_analysis_core::{BoundingBox, Result};

use crate::invalid_argument;
use crate::segmenter::VideoSegmentationPrompt;

#[derive(Debug, Clone, PartialEq, Eq)]
/// Request for normalizing a SAM-style video segmentation prompt.
pub struct VideoPromptPlanRequest {
    /// Frame to which the prompt is anchored.
    pub frame_index: u64,
    /// Prompt payload.
    pub prompt: VideoSegmentationPrompt,
    /// Minimum accepted mask area in downstream segmentation.
    pub min_mask_pixels: usize,
}

impl VideoPromptPlanRequest {
    /// Creates a new prompt plan request for a frame.
    pub fn new(frame_index: u64, prompt: VideoSegmentationPrompt) -> Self {
        Self {
            frame_index,
            prompt,
            min_mask_pixels: 1,
        }
    }

    /// Returns min mask pixels.
    pub fn min_mask_pixels(mut self, value: usize) -> Self {
        self.min_mask_pixels = value.max(1);
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
/// Normalized point prompt with SAM label encoding.
pub struct NormalizedPromptPoint {
    /// X coordinate in pixels.
    pub x: u32,
    /// Y coordinate in pixels.
    pub y: u32,
    /// Semantic point label.
    pub label: PointLabel,
    /// SAM point label value: foreground is `1`, background is `0`.
    pub sam_label: u8,
}

#[derive(Debug, Clone, PartialEq, Eq)]
/// Normalized box prompt with inclusive-exclusive edges.
pub struct NormalizedPromptBox {
    /// Original bounding box.
    pub region: BoundingBox,
    /// Left edge in pixels.
    pub x_min: u32,
    /// Top edge in pixels.
    pub y_min: u32,
    /// Right edge in pixels.
    pub x_max: u32,
    /// Bottom edge in pixels.
    pub y_max: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
/// SAM-style prompt normalization plan.
pub struct VideoPromptPlan {
    /// Frame to which the prompt is anchored.
    pub frame_index: u64,
    /// Optional object identifier.
    pub object_id: Option<String>,
    /// Whether masks should propagate to later frames.
    pub propagate: bool,
    /// Automatic mask generation flag.
    pub automatic_mask_generation: bool,
    /// Multimask output flag.
    pub multimask_output: bool,
    /// Minimum accepted mask area.
    pub min_mask_pixels: usize,
    /// Prompt modes represented by the request.
    pub prompt_modes: Vec<String>,
    /// Normalized points.
    pub points: Vec<NormalizedPromptPoint>,
    /// Normalized boxes.
    pub boxes: Vec<NormalizedPromptBox>,
}

/// Normalizes boxes, points, labels, and propagation controls into a SAM-style prompt plan.
pub fn plan_video_prompt(request: &VideoPromptPlanRequest) -> Result<VideoPromptPlan> {
    let prompt = &request.prompt.prompt;
    if !prompt.automatic_mask_generation && prompt.points.is_empty() && prompt.boxes.is_empty() {
        return Err(invalid_argument(
            "prompt must include points, boxes, or automatic_mask_generation",
        ));
    }
    let mut modes = Vec::new();
    if prompt.automatic_mask_generation {
        modes.push("automatic".to_string());
    }
    if !prompt.points.is_empty() {
        modes.push("points".to_string());
    }
    if !prompt.boxes.is_empty() {
        modes.push("boxes".to_string());
    }

    let points = prompt
        .points
        .iter()
        .map(|point| NormalizedPromptPoint {
            x: point.x,
            y: point.y,
            label: point.label,
            sam_label: match point.label {
                PointLabel::Foreground => 1,
                PointLabel::Background => 0,
            },
        })
        .collect::<Vec<_>>();
    let boxes = prompt
        .boxes
        .iter()
        .map(|region| {
            let x_max = region
                .x
                .checked_add(region.width)
                .ok_or_else(|| invalid_argument("prompt box x + width overflows"))?;
            let y_max = region
                .y
                .checked_add(region.height)
                .ok_or_else(|| invalid_argument("prompt box y + height overflows"))?;
            Ok(NormalizedPromptBox {
                region: *region,
                x_min: region.x,
                y_min: region.y,
                x_max,
                y_max,
            })
        })
        .collect::<Result<Vec<_>>>()?;

    Ok(VideoPromptPlan {
        frame_index: request.frame_index,
        object_id: request.prompt.object_id.clone(),
        propagate: request.prompt.propagate,
        automatic_mask_generation: prompt.automatic_mask_generation,
        multimask_output: prompt.multimask_output,
        min_mask_pixels: request.min_mask_pixels.max(1),
        prompt_modes: modes,
        points,
        boxes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image_analysis_segmentation::{ImageSegmentationPrompt, SegmentationPoint};

    #[test]
    fn prompt_plan_normalizes_sam_points_boxes_and_labels() {
        let prompt = ImageSegmentationPrompt::new()
            .point(SegmentationPoint::foreground(1, 2))
            .point(SegmentationPoint::background(3, 4))
            .bounding_box(BoundingBox::new(0, 1, 5, 6).unwrap())
            .multimask_output(true);
        let plan = plan_video_prompt(
            &VideoPromptPlanRequest::new(
                9,
                VideoSegmentationPrompt::new(prompt)
                    .object_id("person")
                    .propagate(false),
            )
            .min_mask_pixels(4),
        )
        .unwrap();

        assert_eq!(plan.frame_index, 9);
        assert_eq!(plan.object_id.as_deref(), Some("person"));
        assert!(!plan.propagate);
        assert_eq!(plan.points[0].sam_label, 1);
        assert_eq!(plan.points[1].sam_label, 0);
        assert_eq!(plan.boxes[0].x_max, 5);
        assert_eq!(plan.boxes[0].y_max, 7);
        assert_eq!(plan.min_mask_pixels, 4);
        assert_eq!(plan.prompt_modes, vec!["points", "boxes"]);
    }
}
