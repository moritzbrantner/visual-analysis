//! Coverage, motion and confidence statistics of masks over time.

use std::collections::BTreeSet;

use image_analysis_segmentation::BinaryMask;
use video_analysis_core::{BoundingBox, Result};

use crate::invalid_argument;

#[derive(Debug, Clone, PartialEq)]
/// Input mask with video frame metadata for deterministic segmentation summaries and tracking.
pub struct VideoMaskObservation {
    /// Zero-based frame index associated with this mask.
    pub frame_index: u64,
    /// Optional object identifier supplied by a prompt or upstream tracker.
    pub object_id: Option<String>,
    /// Optional semantic label.
    pub label: Option<String>,
    /// Optional confidence score.
    pub confidence: Option<f32>,
    /// Binary mask payload.
    pub mask: BinaryMask,
}

impl VideoMaskObservation {
    /// Creates a new mask observation for a frame.
    pub fn new(frame_index: u64, mask: BinaryMask) -> Self {
        Self {
            frame_index,
            object_id: None,
            label: None,
            confidence: None,
            mask,
        }
    }

    /// Returns object identifier.
    pub fn object_id(mut self, value: impl Into<String>) -> Self {
        self.object_id = Some(value.into());
        self
    }

    /// Returns label.
    pub fn label(mut self, value: impl Into<String>) -> Self {
        self.label = Some(value.into());
        self
    }

    /// Returns confidence.
    pub fn confidence(mut self, value: f32) -> Self {
        self.confidence = Some(value);
        self
    }
}

#[derive(Debug, Clone, PartialEq)]
/// Request for summarizing a set of video masks.
pub struct VideoMaskSummaryRequest {
    /// Mask observations to summarize.
    pub masks: Vec<VideoMaskObservation>,
    /// Minimum active pixels required for each mask.
    pub min_mask_pixels: usize,
}

impl VideoMaskSummaryRequest {
    /// Creates a new request and defaults to requiring at least one active pixel.
    pub fn new(masks: impl Into<Vec<VideoMaskObservation>>) -> Self {
        Self {
            masks: masks.into(),
            min_mask_pixels: 1,
        }
    }

    /// Returns min mask pixels.
    pub fn min_mask_pixels(mut self, value: usize) -> Self {
        self.min_mask_pixels = value.max(1);
        self
    }
}

#[derive(Debug, Clone, PartialEq)]
/// Per-mask summary derived from a binary video mask.
pub struct VideoMaskStats {
    /// Index of the input mask.
    pub mask_index: usize,
    /// Frame index associated with the mask.
    pub frame_index: u64,
    /// Optional object identifier.
    pub object_id: Option<String>,
    /// Optional semantic label.
    pub label: Option<String>,
    /// Optional confidence score.
    pub confidence: Option<f32>,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Active mask area in pixels.
    pub active_pixels: usize,
    /// Total mask area in pixels.
    pub total_pixels: usize,
    /// Active-pixel coverage in the range `0.0..=1.0`.
    pub coverage: f32,
    /// Tight bounds around active pixels.
    pub bounding_box: BoundingBox,
}

#[derive(Debug, Clone, PartialEq)]
/// Aggregate confidence summary for masks that include scores.
pub struct ConfidenceSummary {
    /// Number of masks with a confidence value.
    pub count: usize,
    /// Minimum confidence.
    pub min: f32,
    /// Maximum confidence.
    pub max: f32,
    /// Mean confidence.
    pub mean: f32,
}

#[derive(Debug, Clone, PartialEq)]
/// Summary of mask areas, coverage, bounds, and confidence values.
pub struct VideoMaskSummary {
    /// Number of accepted masks.
    pub mask_count: usize,
    /// Number of distinct frames represented by accepted masks.
    pub frame_count: usize,
    /// Sum of active pixels across masks.
    pub active_pixels: usize,
    /// Sum of total pixels across masks.
    pub total_pixels: usize,
    /// Aggregate active-pixel coverage.
    pub coverage: f32,
    /// Aggregate confidence statistics when any mask has confidence.
    pub confidence: Option<ConfidenceSummary>,
    /// Per-mask summaries.
    pub masks: Vec<VideoMaskStats>,
}

/// Summarizes video masks with area, coverage, bounds, and confidence statistics.
pub fn summarize_video_masks(request: &VideoMaskSummaryRequest) -> Result<VideoMaskSummary> {
    if request.masks.is_empty() {
        return Err(invalid_argument("mask summary requires at least one mask"));
    }

    let mut stats = Vec::with_capacity(request.masks.len());
    let mut frames = BTreeSet::new();
    let mut active_pixels = 0_usize;
    let mut total_pixels = 0_usize;
    let mut confidences = Vec::new();

    for (mask_index, observation) in request.masks.iter().enumerate() {
        if let Some(confidence) = observation.confidence {
            if !confidence.is_finite() {
                return Err(invalid_argument("mask confidence must be finite"));
            }
        }
        let active = observation.mask.active_pixels();
        if active < request.min_mask_pixels {
            return Err(invalid_argument(format!(
                "mask {mask_index} has {active} active pixels, below min_mask_pixels {}",
                request.min_mask_pixels
            )));
        }
        let bounding_box = observation.mask.bounding_box().ok_or_else(|| {
            invalid_argument(format!("mask {mask_index} must contain active pixels"))
        })?;
        let total = observation.mask.width as usize * observation.mask.height as usize;
        active_pixels += active;
        total_pixels += total;
        frames.insert(observation.frame_index);
        if let Some(confidence) = observation.confidence {
            confidences.push(confidence);
        }
        stats.push(VideoMaskStats {
            mask_index,
            frame_index: observation.frame_index,
            object_id: observation.object_id.clone(),
            label: observation.label.clone(),
            confidence: observation.confidence,
            width: observation.mask.width,
            height: observation.mask.height,
            active_pixels: active,
            total_pixels: total,
            coverage: active as f32 / total as f32,
            bounding_box,
        });
    }

    let confidence = if confidences.is_empty() {
        None
    } else {
        let min = confidences.iter().copied().fold(f32::INFINITY, f32::min);
        let max = confidences
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let mean = confidences.iter().sum::<f32>() / confidences.len() as f32;
        Some(ConfidenceSummary {
            count: confidences.len(),
            min,
            max,
            mean,
        })
    };

    Ok(VideoMaskSummary {
        mask_count: stats.len(),
        frame_count: frames.len(),
        active_pixels,
        total_pixels,
        coverage: active_pixels as f32 / total_pixels as f32,
        confidence,
        masks: stats,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_summary_reports_area_coverage_bounds_and_confidence() {
        let mask = BinaryMask::filled_rect(4, 4, BoundingBox::new(1, 1, 2, 2).unwrap()).unwrap();
        let summary =
            summarize_video_masks(&VideoMaskSummaryRequest::new([VideoMaskObservation::new(
                3, mask,
            )
            .object_id("car")
            .label("vehicle")
            .confidence(0.75)]))
            .unwrap();

        assert_eq!(summary.mask_count, 1);
        assert_eq!(summary.frame_count, 1);
        assert_eq!(summary.active_pixels, 4);
        assert_eq!(summary.total_pixels, 16);
        assert_eq!(
            summary.masks[0].bounding_box,
            BoundingBox::new(1, 1, 2, 2).unwrap()
        );
        assert!((summary.coverage - 0.25).abs() < f32::EPSILON);
        assert_eq!(summary.confidence.unwrap().mean, 0.75);
    }
}
