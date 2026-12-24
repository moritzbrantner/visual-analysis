//! Record time, frame and scene lookup, and sorting, filtering and merging by them.

use video_analysis_dataset::{AnalysisDataset, DatasetRecord};

use crate::dedupe::record_identity_key;

/// Returns record timestamp seconds.
pub fn record_timestamp_seconds(record: &DatasetRecord) -> Option<f64> {
    match record {
        DatasetRecord::VideoFrame(record) => Some(record.position.timestamp.seconds),
        DatasetRecord::AudioFrame(record) => Some(record.timestamp.seconds),
        DatasetRecord::TextSegment(record) => record.timestamp.map(|timestamp| timestamp.seconds),
        DatasetRecord::Scene(record) => Some(record.start.timestamp.seconds),
        DatasetRecord::Cut(record) => Some(record.position.timestamp.seconds),
        DatasetRecord::Observation(record) => record.timestamp.map(|timestamp| timestamp.seconds),
        DatasetRecord::Event(record) => record.timestamp.map(|timestamp| timestamp.seconds),
        DatasetRecord::Metric(_) => None,
        DatasetRecord::Feature(record) => record.timestamp.map(|timestamp| timestamp.seconds),
        DatasetRecord::Track(record) => record.first_timestamp.map(|timestamp| timestamp.seconds),
    }
}

/// Returns record frame index.
pub fn record_frame_index(record: &DatasetRecord) -> Option<u64> {
    match record {
        DatasetRecord::VideoFrame(record) => Some(record.position.frame_index),
        DatasetRecord::AudioFrame(_) => None,
        DatasetRecord::TextSegment(_) => None,
        DatasetRecord::Scene(record) => Some(record.start.frame_index),
        DatasetRecord::Cut(record) => Some(record.position.frame_index),
        DatasetRecord::Observation(record) => record.frame.map(|frame| frame.frame_index),
        DatasetRecord::Event(_) => None,
        DatasetRecord::Metric(record) => Some(record.frame_index),
        DatasetRecord::Feature(record) => record.frame_index,
        DatasetRecord::Track(record) => record.first_frame,
    }
}

/// Returns record scene index.
pub fn record_scene_index(record: &DatasetRecord) -> Option<u64> {
    match record {
        DatasetRecord::Scene(record) => Some(record.scene_index),
        DatasetRecord::Observation(record) => record.scene_index,
        DatasetRecord::Feature(record) => record.scene_index,
        _ => None,
    }
}

/// Returns sort by time.
pub fn sort_by_time(records: &mut [DatasetRecord]) {
    records.sort_by(|left, right| {
        match (
            record_timestamp_seconds(left),
            record_timestamp_seconds(right),
        ) {
            (Some(left), Some(right)) => left.total_cmp(&right),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => record_identity_key(left).cmp(&record_identity_key(right)),
        }
    });
}

/// Returns filter records.
pub fn filter_records(
    records: impl IntoIterator<Item = DatasetRecord>,
    mut predicate: impl FnMut(&DatasetRecord) -> bool,
) -> Vec<DatasetRecord> {
    records
        .into_iter()
        .filter(|record| predicate(record))
        .collect()
}

/// Returns filter dataset.
pub fn filter_dataset(
    dataset: &AnalysisDataset,
    mut predicate: impl FnMut(&DatasetRecord) -> bool,
) -> AnalysisDataset {
    AnalysisDataset {
        metadata: dataset.metadata.clone(),
        records: dataset
            .records
            .iter()
            .filter(|record| predicate(record))
            .cloned()
            .collect(),
    }
}

/// Returns merge sorted by time.
pub fn merge_sorted_by_time(datasets: &[AnalysisDataset]) -> AnalysisDataset {
    let mut merged = datasets
        .first()
        .map(|dataset| AnalysisDataset::new(dataset.metadata.clone()))
        .unwrap_or_else(AnalysisDataset::empty);
    for dataset in datasets {
        merged.records.extend(dataset.records.iter().cloned());
    }
    sort_by_time(&mut merged.records);
    merged
}

#[cfg(test)]
mod tests {
    use super::*;
    use video_analysis_core::AnalysisEvent;
    use video_analysis_dataset::{AnalysisEventRecord, DatasetMetadata};

    use crate::test_support::{observation, position, scene};

    #[test]
    fn sorts_mixed_records_by_time() {
        let mut records = vec![observation(20, None, "late"), observation(5, None, "early")];
        sort_by_time(&mut records);
        assert_eq!(record_frame_index(&records[0]), Some(5));
    }

    #[test]
    fn filters_dataset_and_preserves_metadata() {
        let mut dataset = AnalysisDataset::new(DatasetMetadata {
            name: Some("sample".to_string()),
            ..DatasetMetadata::default()
        });
        dataset.push(observation(1, None, "person"));
        dataset.push(scene(0, 0, 10));

        let filtered = filter_dataset(&dataset, |record| matches!(record, DatasetRecord::Scene(_)));
        assert_eq!(filtered.metadata.name.as_deref(), Some("sample"));
        assert_eq!(filtered.records.len(), 1);
    }

    #[test]
    fn event_timestamp_is_discovered() {
        let event = AnalysisEvent::new("audio", "speech").at_timestamp(position(3).timestamp);
        let record = DatasetRecord::Event(AnalysisEventRecord::from_event(event));
        let seconds = record_timestamp_seconds(&record).unwrap();
        assert!((seconds - 0.3).abs() < f64::EPSILON);
    }
}
