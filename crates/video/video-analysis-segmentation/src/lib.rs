#![doc = include_str!("../README.md")]

mod mask_summary;
mod mask_tracks;
mod model;
mod prompt_plan;
mod segmenter;
pub mod surface;
#[cfg(test)]
mod test_support;

use video_analysis_core::DetectError;

pub use mask_summary::{
    summarize_video_masks, ConfidenceSummary, VideoMaskObservation, VideoMaskStats,
    VideoMaskSummary, VideoMaskSummaryRequest,
};
pub use mask_tracks::{
    mask_iou, plan_mask_tracks, MaskAssociation, MaskTrack, TrackObservation, VideoTrackPlan,
    VideoTrackPlanOptions, VideoTrackPlanRequest,
};
pub use model::{default_sam2_model_spec, SamVideoPreset};
pub use prompt_plan::{
    plan_video_prompt, NormalizedPromptBox, NormalizedPromptPoint, VideoPromptPlan,
    VideoPromptPlanRequest,
};
pub use segmenter::{
    FrameSegmentation, TrackedSegment, VideoSegmentationBackend, VideoSegmentationPrompt,
    VideoSegmentationRequest, VideoSegmenter,
};

fn invalid_argument(message: impl Into<String>) -> DetectError {
    DetectError::InvalidArgument(message.into())
}
