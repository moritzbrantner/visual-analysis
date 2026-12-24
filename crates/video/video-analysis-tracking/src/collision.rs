//! Finds overlapping detections or tracks.

use math_geometry_2d::{
    broad_phase_pairs_2d, BroadPhase2Config, BroadPhase2Strategy, RectU32, SpatialCellSize2,
};
use video_analysis_core::{BoundingBox, DetectError, Result};

use crate::bounding_box::{bbox_intersection, bbox_intersects, bbox_iou_with_intersection};
use crate::detection::TrackedDetection;
use crate::tracker::ObjectTrack;

#[derive(Debug, Clone, Copy, PartialEq)]
/// Options for object collision detection.
pub struct CollisionOptions {
    /// Minimum IoU required for two overlapping objects to count as a collision.
    pub min_iou: f32,
}

impl Default for CollisionOptions {
    fn default() -> Self {
        Self { min_iou: 0.0 }
    }
}

impl CollisionOptions {
    /// Validates this value.
    pub fn validate(self) -> Result<()> {
        if !self.min_iou.is_finite() || !(0.0..=1.0).contains(&self.min_iou) {
            return Err(DetectError::InvalidArgument(
                "collision min_iou must be finite and between 0.0 and 1.0".to_string(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Strategy used for broad-phase object collision detection.
pub enum CollisionBroadPhaseStrategy {
    /// Selects an implementation from the input shape.
    Auto,
    /// Checks every pair.
    BruteForce,
    /// Uses a spatial hash grid.
    SpatialHashGrid,
    /// Uses sweep and prune along the x axis.
    SweepAndPrune,
}

impl From<CollisionBroadPhaseStrategy> for BroadPhase2Strategy {
    fn from(value: CollisionBroadPhaseStrategy) -> Self {
        match value {
            CollisionBroadPhaseStrategy::Auto => Self::Auto,
            CollisionBroadPhaseStrategy::BruteForce => Self::BruteForce,
            CollisionBroadPhaseStrategy::SpatialHashGrid => Self::SpatialHashGrid,
            CollisionBroadPhaseStrategy::SweepAndPrune => Self::SweepAndPrune,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Cell size selection for broad-phase object collision detection.
pub enum CollisionCellSize {
    /// Uses median region dimensions.
    Auto,
    /// Uses a fixed cell size.
    Fixed {
        /// Cell width in pixels.
        width: u32,
        /// Cell height in pixels.
        height: u32,
    },
}

impl From<CollisionCellSize> for SpatialCellSize2 {
    fn from(value: CollisionCellSize) -> Self {
        match value {
            CollisionCellSize::Auto => Self::Auto,
            CollisionCellSize::Fixed { width, height } => Self::Fixed { width, height },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Options for broad-phase object collision detection.
pub struct CollisionBroadPhaseOptions {
    /// Strategy to use.
    pub strategy: CollisionBroadPhaseStrategy,
    /// Maximum region count handled with brute force in auto mode.
    pub brute_force_threshold: usize,
    /// Maximum cells a single region may span before auto mode uses sweep and prune.
    pub max_cells_per_region: usize,
    /// Spatial hash grid cell size.
    pub cell_size: CollisionCellSize,
}

impl Default for CollisionBroadPhaseOptions {
    fn default() -> Self {
        Self {
            strategy: CollisionBroadPhaseStrategy::Auto,
            brute_force_threshold: 128,
            max_cells_per_region: 1024,
            cell_size: CollisionCellSize::Auto,
        }
    }
}

impl CollisionBroadPhaseOptions {
    /// Validates this value.
    pub fn validate(self) -> Result<()> {
        Ok(to_broad_phase_config(self).validate()?)
    }
}

#[derive(Debug, Clone, PartialEq)]
/// Data type for a pair of colliding objects.
pub struct ObjectCollision {
    /// Index of the first object in the input collection.
    pub left_index: usize,
    /// Index of the second object in the input collection.
    pub right_index: usize,
    /// Track identifier for the first object, when available.
    pub left_id: Option<String>,
    /// Track identifier for the second object, when available.
    pub right_id: Option<String>,
    /// Region of the first object.
    pub left_region: BoundingBox,
    /// Region of the second object.
    pub right_region: BoundingBox,
    /// Overlapping region shared by both objects.
    pub intersection: BoundingBox,
    /// Intersection-over-union score for the two regions.
    pub iou: f32,
}

/// Returns collisions between tracked detections.
pub fn detect_detection_collisions(
    detections: &[TrackedDetection],
    options: CollisionOptions,
) -> Result<Vec<ObjectCollision>> {
    detect_detection_collisions_with_broad_phase(
        detections,
        options,
        CollisionBroadPhaseOptions::default(),
    )
}

/// Returns collisions between tracked detections using explicit broad-phase options.
pub fn detect_detection_collisions_with_broad_phase(
    detections: &[TrackedDetection],
    options: CollisionOptions,
    broad_phase: CollisionBroadPhaseOptions,
) -> Result<Vec<ObjectCollision>> {
    options.validate()?;
    broad_phase.validate()?;
    let regions = detections
        .iter()
        .map(|detection| CollisionRegion {
            id: None,
            region: detection.region,
        })
        .collect::<Vec<_>>();
    detect_collisions(&regions, options, broad_phase)
}

/// Returns collisions between object tracks.
pub fn detect_track_collisions<'a>(
    tracks: impl IntoIterator<Item = &'a ObjectTrack>,
    options: CollisionOptions,
) -> Result<Vec<ObjectCollision>> {
    detect_track_collisions_with_broad_phase(tracks, options, CollisionBroadPhaseOptions::default())
}

/// Returns collisions between object tracks using explicit broad-phase options.
pub fn detect_track_collisions_with_broad_phase<'a>(
    tracks: impl IntoIterator<Item = &'a ObjectTrack>,
    options: CollisionOptions,
    broad_phase: CollisionBroadPhaseOptions,
) -> Result<Vec<ObjectCollision>> {
    options.validate()?;
    broad_phase.validate()?;
    let regions = tracks
        .into_iter()
        .map(|track| CollisionRegion {
            id: Some(track.id.as_str()),
            region: track.region,
        })
        .collect::<Vec<_>>();
    detect_collisions(&regions, options, broad_phase)
}

#[derive(Debug, Clone, Copy)]
struct CollisionRegion<'a> {
    id: Option<&'a str>,
    region: BoundingBox,
}

fn detect_collisions(
    regions: &[CollisionRegion<'_>],
    options: CollisionOptions,
    broad_phase: CollisionBroadPhaseOptions,
) -> Result<Vec<ObjectCollision>> {
    let rects = regions
        .iter()
        .map(|region| rect_for_region(region.region))
        .collect::<Option<Vec<_>>>();
    let pairs = if let Some(rects) = rects {
        broad_phase_pairs_2d(&rects, to_broad_phase_config(broad_phase))?
    } else {
        brute_force_collision_pairs(regions)
    };

    let mut collisions = Vec::new();
    for pair in pairs {
        let left_index = pair.left_index;
        let right_index = pair.right_index;
        let left = regions[left_index];
        let right = regions[right_index];
        let Some(intersection) = bbox_intersection(left.region, right.region) else {
            continue;
        };
        let iou = bbox_iou_with_intersection(left.region, right.region, intersection);
        if iou < options.min_iou {
            continue;
        }
        collisions.push(ObjectCollision {
            left_index,
            right_index,
            left_id: left.id.map(str::to_string),
            right_id: right.id.map(str::to_string),
            left_region: left.region,
            right_region: right.region,
            intersection,
            iou,
        });
    }
    collisions.sort_by_key(|collision| (collision.left_index, collision.right_index));
    Ok(collisions)
}

fn to_broad_phase_config(options: CollisionBroadPhaseOptions) -> BroadPhase2Config {
    BroadPhase2Config {
        strategy: options.strategy.into(),
        brute_force_threshold: options.brute_force_threshold,
        max_cells_per_item: options.max_cells_per_region,
        cell_size: options.cell_size.into(),
    }
}

fn rect_for_region(region: BoundingBox) -> Option<RectU32> {
    let _ = region.x.checked_add(region.width)?;
    let _ = region.y.checked_add(region.height)?;
    RectU32::new(region.x, region.y, region.width, region.height).ok()
}

fn brute_force_collision_pairs(
    regions: &[CollisionRegion<'_>],
) -> Vec<math_geometry_2d::CollisionPair> {
    let mut pairs = Vec::new();
    for left_index in 0..regions.len() {
        for right_index in (left_index + 1)..regions.len() {
            if bbox_intersects(regions[left_index].region, regions[right_index].region) {
                pairs.push(math_geometry_2d::CollisionPair {
                    left_index,
                    right_index,
                });
            }
        }
    }
    pairs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::position;
    use crate::tracker::{IouTracker, TrackingOptions};

    #[test]
    fn detects_collisions_between_overlapping_detections() {
        let detections = [
            TrackedDetection::new(BoundingBox::new(0, 0, 10, 10).unwrap()).label("person"),
            TrackedDetection::new(BoundingBox::new(5, 4, 10, 10).unwrap()).label("bike"),
            TrackedDetection::new(BoundingBox::new(30, 30, 4, 4).unwrap()).label("car"),
        ];

        let collisions =
            detect_detection_collisions(&detections, CollisionOptions::default()).unwrap();

        assert_eq!(collisions.len(), 1);
        assert_eq!(collisions[0].left_index, 0);
        assert_eq!(collisions[0].right_index, 1);
        assert_eq!(
            collisions[0].intersection,
            BoundingBox::new(5, 4, 5, 6).unwrap()
        );
        assert!(collisions[0].iou > 0.0);
    }

    #[test]
    fn filters_collisions_by_iou() {
        let detections = [
            TrackedDetection::new(BoundingBox::new(0, 0, 10, 10).unwrap()),
            TrackedDetection::new(BoundingBox::new(9, 9, 10, 10).unwrap()),
        ];

        let collisions =
            detect_detection_collisions(&detections, CollisionOptions { min_iou: 0.1 }).unwrap();

        assert!(collisions.is_empty());
    }

    #[test]
    fn broad_phase_collision_strategies_match_brute_force() {
        let detections = (0..256)
            .map(|index| {
                let x = ((index % 32) * 8) as u32;
                let y = ((index / 32) * 8) as u32;
                TrackedDetection::new(BoundingBox::new(x, y, 6, 6).unwrap())
            })
            .chain([
                TrackedDetection::new(BoundingBox::new(0, 0, 20, 20).unwrap()),
                TrackedDetection::new(BoundingBox::new(3, 3, 5, 5).unwrap()),
            ])
            .collect::<Vec<_>>();
        let brute = detect_detection_collisions_with_broad_phase(
            &detections,
            CollisionOptions { min_iou: 0.0 },
            CollisionBroadPhaseOptions {
                strategy: CollisionBroadPhaseStrategy::BruteForce,
                ..CollisionBroadPhaseOptions::default()
            },
        )
        .unwrap();
        let grid = detect_detection_collisions_with_broad_phase(
            &detections,
            CollisionOptions { min_iou: 0.0 },
            CollisionBroadPhaseOptions {
                strategy: CollisionBroadPhaseStrategy::SpatialHashGrid,
                cell_size: CollisionCellSize::Fixed {
                    width: 8,
                    height: 8,
                },
                ..CollisionBroadPhaseOptions::default()
            },
        )
        .unwrap();
        let sweep = detect_detection_collisions_with_broad_phase(
            &detections,
            CollisionOptions { min_iou: 0.0 },
            CollisionBroadPhaseOptions {
                strategy: CollisionBroadPhaseStrategy::SweepAndPrune,
                ..CollisionBroadPhaseOptions::default()
            },
        )
        .unwrap();
        let auto =
            detect_detection_collisions(&detections, CollisionOptions { min_iou: 0.0 }).unwrap();

        assert_eq!(brute, grid);
        assert_eq!(brute, sweep);
        assert_eq!(brute, auto);
    }

    #[test]
    fn broad_phase_handles_large_sparse_detection_sets() {
        let detections = (0..1_000)
            .map(|index| {
                TrackedDetection::new(
                    BoundingBox::new((index * 10) as u32, (index * 7) as u32, 2, 2).unwrap(),
                )
            })
            .collect::<Vec<_>>();

        let collisions =
            detect_detection_collisions(&detections, CollisionOptions::default()).unwrap();

        assert!(collisions.is_empty());
    }

    #[test]
    fn tracker_reports_collisions_between_active_tracks() {
        let mut tracker = IouTracker::new(TrackingOptions::default()).unwrap();
        tracker
            .update(
                position(0),
                [
                    TrackedDetection::new(BoundingBox::new(0, 0, 12, 12).unwrap())
                        .track_hint("left"),
                    TrackedDetection::new(BoundingBox::new(6, 0, 12, 12).unwrap())
                        .track_hint("right"),
                ],
            )
            .unwrap();

        let collisions = tracker.collisions(CollisionOptions::default()).unwrap();

        assert_eq!(collisions.len(), 1);
        assert_eq!(collisions[0].left_id.as_deref(), Some("track-1"));
        assert_eq!(collisions[0].right_id.as_deref(), Some("track-2"));

        let explicit = tracker
            .collisions_with_broad_phase(
                CollisionOptions::default(),
                CollisionBroadPhaseOptions {
                    strategy: CollisionBroadPhaseStrategy::SpatialHashGrid,
                    cell_size: CollisionCellSize::Fixed {
                        width: 4,
                        height: 4,
                    },
                    ..CollisionBroadPhaseOptions::default()
                },
            )
            .unwrap();
        assert_eq!(collisions, explicit);
    }
}
