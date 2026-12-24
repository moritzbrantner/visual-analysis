//! Associates detections of neighboring frames into tracks by overlap.

use std::collections::{BTreeMap, BTreeSet};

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

        let active_ids = self.tracks.keys().cloned().collect::<Vec<_>>();
        let mut assignments = vec![None::<String>; detections.len()];
        let mut used_tracks = BTreeSet::new();

        for (index, detection) in detections.iter().enumerate() {
            let Some(hint) = &detection.track_hint else {
                continue;
            };
            let Some(track) = self.tracks.get(hint) else {
                continue;
            };
            if !used_tracks.contains(hint) && compatible(track, detection) {
                assignments[index] = Some(hint.clone());
                used_tracks.insert(hint.clone());
            }
        }

        // Best overlaps claim their track first, so a track id does not depend on the order
        // in which the detector lists its detections.
        let mut overlaps = Vec::new();
        for (index, detection) in detections.iter().enumerate() {
            if assignments[index].is_some() {
                continue;
            }
            for (track_index, track) in self.tracks.values().enumerate() {
                if used_tracks.contains(&track.id) || !compatible(track, detection) {
                    continue;
                }
                let iou = bbox_iou(track.region, detection.region);
                if iou >= self.options.min_iou {
                    overlaps.push((iou, index, track_index));
                }
            }
        }
        overlaps.sort_by(|left, right| {
            right
                .0
                .total_cmp(&left.0)
                .then_with(|| (left.1, left.2).cmp(&(right.1, right.2)))
        });
        for (_, index, track_index) in overlaps {
            let track_id = &active_ids[track_index];
            if assignments[index].is_none() && !used_tracks.contains(track_id) {
                assignments[index] = Some(track_id.clone());
                used_tracks.insert(track_id.clone());
            }
        }

        let assigned = assignments
            .iter()
            .filter_map(|assignment| assignment.as_ref())
            .cloned()
            .collect::<BTreeSet<_>>();
        for track_id in active_ids {
            if !assigned.contains(&track_id) {
                if let Some(track) = self.tracks.get_mut(&track_id) {
                    track.missed_frames += 1;
                }
            }
        }

        let mut visible = Vec::new();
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
