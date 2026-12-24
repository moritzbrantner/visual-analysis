//! Time windows and scene groups.

use std::collections::BTreeMap;

use video_analysis_dataset::{AnalysisDataset, DatasetRecord, SceneRecord};

use crate::error::{Result, TransformError};
use crate::order::{record_frame_index, record_scene_index, record_timestamp_seconds};

#[derive(Debug, Clone, PartialEq)]
/// Data type for time window.
pub struct TimeWindow {
    /// The index value.
    pub index: u64,
    /// The start seconds value.
    pub start_seconds: f64,
    /// The end seconds value.
    pub end_seconds: f64,
    /// The records value.
    pub records: Vec<DatasetRecord>,
}

/// Returns window by time.
pub fn window_by_time(records: &[DatasetRecord], seconds: f64) -> Result<Vec<TimeWindow>> {
    if seconds <= 0.0 || !seconds.is_finite() {
        return Err(TransformError::InvalidWindowSeconds(seconds));
    }

    let mut windows = BTreeMap::<u64, TimeWindow>::new();
    for record in records {
        let Some(timestamp) = record_timestamp_seconds(record) else {
            continue;
        };
        if timestamp < 0.0 || !timestamp.is_finite() {
            continue;
        }
        let index = (timestamp / seconds).floor() as u64;
        windows
            .entry(index)
            .or_insert_with(|| TimeWindow {
                index,
                start_seconds: index as f64 * seconds,
                end_seconds: (index + 1) as f64 * seconds,
                records: Vec::new(),
            })
            .records
            .push(record.clone());
    }
    Ok(windows.into_values().collect())
}

#[derive(Debug, Clone, PartialEq)]
/// Data type for scene group.
pub struct SceneGroup {
    /// The scene value.
    pub scene: SceneRecord,
    /// The records value.
    pub records: Vec<DatasetRecord>,
}

/// Returns group by scene.
pub fn group_by_scene(dataset: &AnalysisDataset) -> Vec<SceneGroup> {
    let scenes = dataset.scenes().cloned().collect::<Vec<_>>();
    let mut groups = scenes
        .iter()
        .cloned()
        .map(|scene| SceneGroup {
            scene,
            records: Vec::new(),
        })
        .collect::<Vec<_>>();

    for record in &dataset.records {
        if matches!(record, DatasetRecord::Scene(_)) {
            continue;
        }

        let scene_index =
            record_scene_index(record).or_else(|| scene_index_by_bounds(&scenes, record));
        let Some(scene_index) = scene_index else {
            continue;
        };
        if let Some(group) = groups
            .iter_mut()
            .find(|group| group.scene.scene_index == scene_index)
        {
            group.records.push(record.clone());
        }
    }

    groups
}

fn scene_index_by_bounds(scenes: &[SceneRecord], record: &DatasetRecord) -> Option<u64> {
    if let Some(frame_index) = record_frame_index(record) {
        if let Some(scene) = scenes.iter().find(|scene| {
            scene.start.frame_index <= frame_index && frame_index <= scene.end.frame_index
        }) {
            return Some(scene.scene_index);
        }
    }

    let timestamp = record_timestamp_seconds(record)?;
    scenes
        .iter()
        .find(|scene| {
            scene.start.timestamp.seconds <= timestamp && timestamp <= scene.end.timestamp.seconds
        })
        .map(|scene| scene.scene_index)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{observation, scene};

    #[test]
    fn groups_by_explicit_scene_index() {
        let mut dataset = AnalysisDataset::empty();
        dataset.push(scene(0, 0, 10));
        dataset.push(scene(1, 10, 20));
        dataset.push(observation(3, Some(1), "person"));

        let groups = group_by_scene(&dataset);
        assert_eq!(groups[1].records.len(), 1);
    }

    #[test]
    fn groups_by_scene_bounds_when_scene_index_is_absent() {
        let mut dataset = AnalysisDataset::empty();
        dataset.push(scene(0, 0, 10));
        dataset.push(scene(1, 11, 20));
        dataset.push(observation(15, None, "car"));

        let groups = group_by_scene(&dataset);
        assert_eq!(groups[1].records.len(), 1);
    }

    #[test]
    fn windows_by_time_and_rejects_invalid_windows() {
        let records = vec![
            observation(1, None, "person"),
            observation(15, None, "person"),
        ];
        let windows = window_by_time(&records, 1.0).unwrap();
        assert_eq!(windows.len(), 2);
        assert!(window_by_time(&records, 0.0).is_err());
    }
}
