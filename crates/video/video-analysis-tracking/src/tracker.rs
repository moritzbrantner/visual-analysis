//! Associates detections of neighboring frames into tracks by overlap.

use std::collections::BTreeMap;

use video_analysis_core::{BoundingBox, DetectError, FramePosition, ObservationKind, Result};

use crate::bounding_box::bbox_iou;
use crate::collision::{
    detect_track_collisions, detect_track_collisions_with_broad_phase, CollisionBroadPhaseOptions,
    CollisionOptions, ObjectCollision,
};
use crate::detection::TrackedDetection;

#[derive(Debug, Clone, PartialEq)]
/// Data type for object track.
pub struct ObjectTrack {
    /// Identifier for this value.
    pub id: String,
    /// The kind value.
    pub kind: ObservationKind,
    /// The region value.
    pub region: BoundingBox,
    /// Label assigned to this value.
    pub label: Option<String>,
    /// Score assigned to this value.
    pub score: Option<f32>,
    /// The first position value.
    pub first_position: FramePosition,
    /// The last position value.
    pub last_position: FramePosition,
    /// The age frames value.
    pub age_frames: u64,
    /// The missed frames value.
    pub missed_frames: u64,
    /// The attributes value.
    pub attributes: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
/// Data type for tracking options.
pub struct TrackingOptions {
    /// The min IoU value.
    pub min_iou: f32,
    /// The max missed frames value.
    pub max_missed_frames: u64,
    /// The min score value.
    pub min_score: Option<f32>,
}

impl Default for TrackingOptions {
    fn default() -> Self {
        Self {
            min_iou: 0.3,
            max_missed_frames: 15,
            min_score: None,
        }
    }
}

impl TrackingOptions {
    /// Validates this value.
    pub fn validate(self) -> Result<()> {
        if !self.min_iou.is_finite() || !(0.0..=1.0).contains(&self.min_iou) {
            return Err(DetectError::InvalidArgument(
                "tracking min_iou must be finite and between 0.0 and 1.0".to_string(),
            ));
        }
        if let Some(min_score) = self.min_score {
            if !min_score.is_finite() {
                return Err(DetectError::InvalidArgument(
                    "tracking min_score must be finite".to_string(),
                ));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
/// Data type for IoU tracker.
pub struct IouTracker {
    options: TrackingOptions,
    tracks: BTreeMap<String, ObjectTrack>,
    next_id: u64,
}

impl IouTracker {
    /// Creates a new value.
    pub fn new(options: TrackingOptions) -> Result<Self> {
        options.validate()?;
        Ok(Self {
            options,
            tracks: BTreeMap::new(),
            next_id: 1,
        })
    }

    /// Returns options.
    pub fn options(&self) -> TrackingOptions {
        self.options
    }

    /// Returns tracks.
    pub fn tracks(&self) -> impl Iterator<Item = &ObjectTrack> {
        self.tracks.values()
    }

    /// Returns collisions between active tracks.
    pub fn collisions(&self, options: CollisionOptions) -> Result<Vec<ObjectCollision>> {
        detect_track_collisions(self.tracks.values(), options)
    }

    /// Returns collisions between active tracks using explicit broad-phase options.
    pub fn collisions_with_broad_phase(
        &self,
        options: CollisionOptions,
        broad_phase: CollisionBroadPhaseOptions,
    ) -> Result<Vec<ObjectCollision>> {
        detect_track_collisions_with_broad_phase(self.tracks.values(), options, broad_phase)
    }

    /// Returns update.
    pub fn update(
        &mut self,
        position: FramePosition,
        detections: impl IntoIterator<Item = TrackedDetection>,
    ) -> Result<Vec<ObjectTrack>> {
        self.options.validate()?;
        let detections = detections
            .into_iter()
            .filter(|detection| {
                self.options
                    .min_score
                    .zip(detection.score)
                    .map(|(minimum, score)| score >= minimum)
                    .unwrap_or(true)
            })
            .collect::<Vec<_>>();

        // Keep the map order through both association passes. A slot identifies
        // a track until the first insertion below, even for IDs like track-10.
        let active: Vec<_> = self.tracks.values().collect();
        let mut assignments = vec![None::<String>; detections.len()];
        let mut used = vec![false; active.len()];

        for (index, detection) in detections.iter().enumerate() {
            let Some(hint) = &detection.track_hint else {
                continue;
            };
            let Ok(slot) = active.binary_search_by(|track| track.id.cmp(hint)) else {
                continue;
            };
            if !used[slot] && compatible(active[slot], detection) {
                assignments[index] = Some(hint.clone());
                used[slot] = true;
            }
        }

        // Best overlaps claim their track first, so a track id does not depend on the order
        // in which the detector lists its detections.
        let mut overlaps = Vec::new();
        for (index, detection) in detections.iter().enumerate() {
            if assignments[index].is_some() {
                continue;
            }
            for (track_index, track) in active.iter().enumerate() {
                if used[track_index] || !compatible(track, detection) {
                    continue;
                }
                let iou = bbox_iou(track.region, detection.region);
                if iou >= self.options.min_iou {
                    overlaps.push((iou, index, track_index));
                }
            }
        }
        overlaps.sort_unstable_by(|left, right| {
            right
                .0
                .total_cmp(&left.0)
                .then_with(|| (left.1, left.2).cmp(&(right.1, right.2)))
        });
        for (_, index, track_index) in overlaps {
            if assignments[index].is_none() && !used[track_index] {
                assignments[index] = Some(active[track_index].id.clone());
                used[track_index] = true;
            }
        }

        for (track, assigned) in self.tracks.values_mut().zip(used) {
            if !assigned {
                track.missed_frames += 1;
            }
        }

        let mut visible = Vec::with_capacity(detections.len());
        for (detection, assignment) in detections.into_iter().zip(assignments) {
            let track_id = assignment.unwrap_or_else(|| self.allocate_track_id());
            let track = self
                .tracks
                .entry(track_id.clone())
                .or_insert_with(|| ObjectTrack {
                    id: track_id.clone(),
                    kind: detection.kind.clone(),
                    region: detection.region,
                    label: detection.label.clone(),
                    score: detection.score,
                    first_position: position,
                    last_position: position,
                    age_frames: 0,
                    missed_frames: 0,
                    attributes: BTreeMap::new(),
                });
            track.kind = detection.kind;
            track.region = detection.region;
            track.label = detection.label;
            track.score = detection.score;
            track.last_position = position;
            track.age_frames += 1;
            track.missed_frames = 0;
            track.attributes = detection.attributes;
            visible.push(track.clone());
        }

        self.tracks
            .retain(|_, track| track.missed_frames <= self.options.max_missed_frames);
        Ok(visible)
    }

    /// Returns reset.
    pub fn reset(&mut self) {
        self.tracks.clear();
        self.next_id = 1;
    }

    fn allocate_track_id(&mut self) -> String {
        let id = format!("track-{}", self.next_id);
        self.next_id += 1;
        id
    }
}

fn compatible(track: &ObjectTrack, detection: &TrackedDetection) -> bool {
    track.kind == detection.kind
        && match (&track.label, &detection.label) {
            (Some(left), Some(right)) => left == right,
            _ => true,
        }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::position;

    #[test]
    fn tracker_keeps_id_for_overlapping_detections() {
        let mut tracker = IouTracker::new(TrackingOptions::default()).unwrap();

        let first = tracker
            .update(
                position(0),
                [
                    TrackedDetection::new(BoundingBox::new(10, 10, 20, 20).unwrap())
                        .label("person"),
                ],
            )
            .unwrap();
        let second = tracker
            .update(
                position(1),
                [
                    TrackedDetection::new(BoundingBox::new(12, 10, 20, 20).unwrap())
                        .label("person"),
                ],
            )
            .unwrap();

        assert_eq!(first[0].id, second[0].id);
        assert_eq!(second[0].age_frames, 2);
    }

    #[test]
    fn track_ids_do_not_depend_on_detection_order() {
        // A second person steps in, overlapping the tracked one, and is detected first.
        let tracked = BoundingBox::new(10, 10, 20, 20).unwrap();
        let newcomer = BoundingBox::new(18, 10, 20, 20).unwrap();
        for detections in [[newcomer, tracked], [tracked, newcomer]] {
            let mut tracker = IouTracker::new(TrackingOptions::default()).unwrap();
            let first = tracker
                .update(position(0), [TrackedDetection::new(tracked)])
                .unwrap();
            let second = tracker
                .update(position(1), detections.map(TrackedDetection::new))
                .unwrap();

            let same = second.iter().find(|track| track.region == tracked).unwrap();
            assert_eq!(same.id, first[0].id);
            assert_eq!(same.age_frames, 2);
        }
    }

    #[test]
    fn duplicate_hints_fall_back_to_overlap_and_only_unmatched_tracks_age() {
        let mut tracker = IouTracker::new(TrackingOptions {
            max_missed_frames: 0,
            ..Default::default()
        })
        .unwrap();
        let initial = tracker
            .update(
                position(0),
                (0..12)
                    .map(|i| TrackedDetection::new(BoundingBox::new(i * 30, 0, 20, 20).unwrap())),
            )
            .unwrap();
        let hinted = &initial[9];
        let other = &initial[1];
        let visible = tracker
            .update(
                position(1),
                [
                    TrackedDetection::new(hinted.region).track_hint(&hinted.id),
                    TrackedDetection::new(other.region).track_hint(&hinted.id),
                ],
            )
            .unwrap();
        assert_eq!(visible[0].id, hinted.id);
        assert_eq!(visible[1].id, other.id);
        assert_eq!(tracker.tracks().count(), 2);
        tracker.update(position(2), []).unwrap();
        assert_eq!(tracker.tracks().count(), 0);
    }

    #[test]
    fn tracker_uses_new_id_for_incompatible_label() {
        let mut tracker = IouTracker::new(TrackingOptions::default()).unwrap();

        let first = tracker
            .update(
                position(0),
                [
                    TrackedDetection::new(BoundingBox::new(10, 10, 20, 20).unwrap())
                        .label("person"),
                ],
            )
            .unwrap();
        let second = tracker
            .update(
                position(1),
                [TrackedDetection::new(BoundingBox::new(11, 11, 20, 20).unwrap()).label("car")],
            )
            .unwrap();

        assert_ne!(first[0].id, second[0].id);
    }
}
