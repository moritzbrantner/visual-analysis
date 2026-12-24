//! Associates masks of neighboring frames into tracks by overlap.

use std::collections::{BTreeMap, BTreeSet};

use image_analysis_segmentation::BinaryMask;
use video_analysis_core::{BoundingBox, Result};

use crate::invalid_argument;
use crate::mask_summary::VideoMaskObservation;

#[derive(Debug, Clone, Copy, PartialEq)]
/// Options for deterministic IoU-based mask association.
pub struct VideoTrackPlanOptions {
    /// Minimum IoU required to associate a mask with an existing track.
    pub iou_threshold: f32,
}

impl Default for VideoTrackPlanOptions {
    fn default() -> Self {
        Self { iou_threshold: 0.5 }
    }
}

#[derive(Debug, Clone, PartialEq)]
/// Request for IoU-based mask association across frames.
pub struct VideoTrackPlanRequest {
    /// Mask observations to associate.
    pub masks: Vec<VideoMaskObservation>,
    /// Tracking options.
    pub options: VideoTrackPlanOptions,
}

impl VideoTrackPlanRequest {
    /// Creates a new track-plan request.
    pub fn new(masks: impl Into<Vec<VideoMaskObservation>>) -> Self {
        Self {
            masks: masks.into(),
            options: VideoTrackPlanOptions::default(),
        }
    }

    /// Returns iou threshold.
    pub fn iou_threshold(mut self, value: f32) -> Self {
        self.options.iou_threshold = value;
        self
    }
}

#[derive(Debug, Clone, PartialEq)]
/// A single mask observation assigned to a track.
pub struct TrackObservation {
    /// Frame index.
    pub frame_index: u64,
    /// Index of the input mask.
    pub mask_index: usize,
    /// Active mask area in pixels.
    pub active_pixels: usize,
    /// Tight bounds around active pixels.
    pub bounding_box: BoundingBox,
    /// IoU against the previous track mask; `None` for the first observation.
    pub iou_with_previous: Option<f32>,
}

#[derive(Debug, Clone, PartialEq)]
/// Deterministic mask track.
pub struct MaskTrack {
    /// Stable track identifier.
    pub track_id: String,
    /// Optional object identifier inherited from observations.
    pub object_id: Option<String>,
    /// Ordered observations in this track.
    pub observations: Vec<TrackObservation>,
}

#[derive(Debug, Clone, PartialEq)]
/// Association decision made for one input mask.
pub struct MaskAssociation {
    /// Assigned track identifier.
    pub track_id: String,
    /// Input mask index.
    pub mask_index: usize,
    /// Frame index.
    pub frame_index: u64,
    /// IoU used for an existing-track association.
    pub iou: Option<f32>,
    /// Whether this mask started a new track.
    pub new_track: bool,
}

#[derive(Debug, Clone, PartialEq)]
/// IoU tracking plan response.
pub struct VideoTrackPlan {
    /// IoU threshold used by association.
    pub iou_threshold: f32,
    /// Number of input masks.
    pub mask_count: usize,
    /// Number of output tracks.
    pub track_count: usize,
    /// Per-mask association decisions.
    pub associations: Vec<MaskAssociation>,
    /// Output tracks.
    pub tracks: Vec<MaskTrack>,
}

/// Builds deterministic tracks by associating masks to previous-frame tracks by IoU.
pub fn plan_mask_tracks(request: &VideoTrackPlanRequest) -> Result<VideoTrackPlan> {
    let threshold = request.options.iou_threshold;
    if !(0.0..=1.0).contains(&threshold) || !threshold.is_finite() {
        return Err(invalid_argument(
            "iou_threshold must be finite and within 0..=1",
        ));
    }
    if request.masks.is_empty() {
        return Err(invalid_argument("track plan requires at least one mask"));
    }

    let mut indexed = request
        .masks
        .iter()
        .enumerate()
        .map(|(index, mask)| {
            let bounding_box = mask.mask.bounding_box().ok_or_else(|| {
                invalid_argument(format!("mask {index} must contain active pixels"))
            })?;
            Ok(IndexedMask {
                input_index: index,
                frame_index: mask.frame_index,
                object_id: mask.object_id.clone(),
                active_pixels: mask.mask.active_pixels(),
                bounding_box,
                mask: &mask.mask,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    indexed.sort_by_key(|mask| (mask.frame_index, mask.input_index));

    let mut tracks = Vec::<InternalTrack>::new();
    let mut associations = Vec::with_capacity(indexed.len());
    // Tracks claimed by the masks of the current frame, best overlap first.
    let mut claims = BTreeMap::<usize, (usize, f32)>::new();

    for (position, mask) in indexed.iter().enumerate() {
        if position == 0 || indexed[position - 1].frame_index != mask.frame_index {
            let frame_masks = indexed[position..]
                .iter()
                .take_while(|other| other.frame_index == mask.frame_index);
            claims = claim_tracks(&tracks, frame_masks, threshold);
        }

        if let Some(&(track_index, best_iou)) = claims.get(&mask.input_index) {
            let track = &mut tracks[track_index];
            let track_id = track.track_id.clone();
            track.last_mask = mask.mask;
            track.last_bounding_box = mask.bounding_box;
            if track.object_id.is_none() {
                track.object_id = mask.object_id.clone();
            }
            track.observations.push(TrackObservation {
                frame_index: mask.frame_index,
                mask_index: mask.input_index,
                active_pixels: mask.active_pixels,
                bounding_box: mask.bounding_box,
                iou_with_previous: Some(best_iou),
            });
            associations.push(MaskAssociation {
                track_id,
                mask_index: mask.input_index,
                frame_index: mask.frame_index,
                iou: Some(best_iou),
                new_track: false,
            });
        } else {
            let track_id = mask
                .object_id
                .clone()
                .unwrap_or_else(|| format!("track-{}", tracks.len() + 1));
            tracks.push(InternalTrack {
                track_id: track_id.clone(),
                object_id: mask.object_id.clone(),
                last_mask: mask.mask,
                last_bounding_box: mask.bounding_box,
                observations: vec![TrackObservation {
                    frame_index: mask.frame_index,
                    mask_index: mask.input_index,
                    active_pixels: mask.active_pixels,
                    bounding_box: mask.bounding_box,
                    iou_with_previous: None,
                }],
            });
            associations.push(MaskAssociation {
                track_id,
                mask_index: mask.input_index,
                frame_index: mask.frame_index,
                iou: None,
                new_track: true,
            });
        }
    }

    associations.sort_by_key(|association| association.mask_index);
    let tracks = tracks
        .into_iter()
        .map(|track| MaskTrack {
            track_id: track.track_id,
            object_id: track.object_id,
            observations: track.observations,
        })
        .collect::<Vec<_>>();

    Ok(VideoTrackPlan {
        iou_threshold: threshold,
        mask_count: request.masks.len(),
        track_count: tracks.len(),
        associations,
        tracks,
    })
}

struct IndexedMask<'a> {
    input_index: usize,
    frame_index: u64,
    object_id: Option<String>,
    active_pixels: usize,
    bounding_box: BoundingBox,
    mask: &'a BinaryMask,
}

struct InternalTrack<'a> {
    track_id: String,
    object_id: Option<String>,
    last_mask: &'a BinaryMask,
    last_bounding_box: BoundingBox,
    observations: Vec<TrackObservation>,
}

/// Matches the masks of one frame to existing tracks, best overlap first, so the result does
/// not depend on mask order. Returns the track index and IoU per matched input mask.
fn claim_tracks<'a>(
    tracks: &[InternalTrack<'_>],
    masks: impl Iterator<Item = &'a IndexedMask<'a>>,
    threshold: f32,
) -> BTreeMap<usize, (usize, f32)> {
    let mut overlaps = Vec::new();
    for mask in masks {
        for (track_index, track) in tracks.iter().enumerate() {
            let different_objects = matches!(
                (&track.object_id, &mask.object_id),
                (Some(track), Some(mask)) if track != mask
            );
            if different_objects
                || bounding_box_iou(track.last_bounding_box, mask.bounding_box) == 0.0
            {
                continue;
            }
            let iou = mask_iou(track.last_mask, mask.mask);
            if iou > 0.0 && iou >= threshold {
                overlaps.push((iou, mask.input_index, track_index));
            }
        }
    }
    overlaps.sort_by(|left, right| {
        right
            .0
            .total_cmp(&left.0)
            .then_with(|| (left.1, left.2).cmp(&(right.1, right.2)))
    });

    let mut claims = BTreeMap::new();
    let mut used_tracks = BTreeSet::new();
    for (iou, mask_index, track_index) in overlaps {
        if !claims.contains_key(&mask_index) && used_tracks.insert(track_index) {
            claims.insert(mask_index, (track_index, iou));
        }
    }
    claims
}

/// Computes binary-mask IoU, falling back to bounding-box IoU for different dimensions.
pub fn mask_iou(left: &BinaryMask, right: &BinaryMask) -> f32 {
    if left.width == right.width && left.height == right.height {
        let mut intersection = 0_usize;
        let mut union = 0_usize;
        for (left, right) in left.data.iter().zip(&right.data) {
            let left_active = *left != 0;
            let right_active = *right != 0;
            if left_active && right_active {
                intersection += 1;
            }
            if left_active || right_active {
                union += 1;
            }
        }
        if union == 0 {
            0.0
        } else {
            intersection as f32 / union as f32
        }
    } else {
        match (left.bounding_box(), right.bounding_box()) {
            (Some(left), Some(right)) => bounding_box_iou(left, right),
            _ => 0.0,
        }
    }
}

fn bounding_box_iou(left: BoundingBox, right: BoundingBox) -> f32 {
    let left_x2 = left.x.saturating_add(left.width);
    let left_y2 = left.y.saturating_add(left.height);
    let right_x2 = right.x.saturating_add(right.width);
    let right_y2 = right.y.saturating_add(right.height);
    let intersection_width = left_x2.min(right_x2).saturating_sub(left.x.max(right.x));
    let intersection_height = left_y2.min(right_y2).saturating_sub(left.y.max(right.y));
    let intersection = intersection_width as usize * intersection_height as usize;
    let left_area = left.width as usize * left.height as usize;
    let right_area = right.width as usize * right.height as usize;
    let union = left_area + right_area - intersection;
    if union == 0 {
        0.0
    } else {
        intersection as f32 / union as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rect_mask(frame: u64, x: u32) -> VideoMaskObservation {
        VideoMaskObservation::new(
            frame,
            BinaryMask::filled_rect(32, 8, BoundingBox::new(x, 0, 12, 8).unwrap()).unwrap(),
        )
    }

    #[test]
    fn track_plan_gives_a_track_to_its_best_overlap_not_the_first_mask() {
        // Mask 1 overlaps the track at IoU 0.6, mask 2 is the unmoved object.
        let masks = vec![rect_mask(0, 0), rect_mask(1, 3), rect_mask(1, 0)];
        let plan = plan_mask_tracks(&VideoTrackPlanRequest::new(masks)).unwrap();

        assert!(plan.associations[1].new_track);
        assert_eq!(plan.associations[2].track_id, plan.associations[0].track_id);
        assert_eq!(plan.associations[2].iou, Some(1.0));
    }

    #[test]
    fn track_plan_keeps_masks_with_different_object_ids_apart() {
        let masks = vec![
            rect_mask(0, 0).object_id("ada"),
            rect_mask(1, 1).object_id("bob"),
        ];
        let plan = plan_mask_tracks(&VideoTrackPlanRequest::new(masks)).unwrap();

        assert_eq!(plan.track_count, 2);
        assert_eq!(plan.associations[1].track_id, "bob");
    }

    #[test]
    fn track_plan_associates_masks_by_iou_across_frames() {
        let masks = vec![
            VideoMaskObservation::new(
                0,
                BinaryMask::filled_rect(8, 8, BoundingBox::new(0, 0, 4, 4).unwrap()).unwrap(),
            )
            .object_id("subject"),
            VideoMaskObservation::new(
                1,
                BinaryMask::filled_rect(8, 8, BoundingBox::new(1, 0, 4, 4).unwrap()).unwrap(),
            ),
            VideoMaskObservation::new(
                1,
                BinaryMask::filled_rect(8, 8, BoundingBox::new(6, 6, 2, 2).unwrap()).unwrap(),
            ),
        ];
        let plan = plan_mask_tracks(&VideoTrackPlanRequest::new(masks).iou_threshold(0.5)).unwrap();

        assert_eq!(plan.mask_count, 3);
        assert_eq!(plan.track_count, 2);
        assert!(!plan.associations[1].new_track);
        assert!(plan.associations[1].iou.unwrap() > 0.5);
        assert_eq!(plan.tracks[0].observations.len(), 2);
        assert_eq!(plan.tracks[0].object_id.as_deref(), Some("subject"));
    }
}
