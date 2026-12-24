//! Record identity and removal of duplicates.

use std::collections::BTreeSet;

use video_analysis_dataset::{AnalysisEventRecord, DatasetRecord, ObservationRecord};

/// Returns record identity key.
pub fn record_identity_key(record: &DatasetRecord) -> Option<String> {
    match record {
        DatasetRecord::VideoFrame(record) => {
            Some(format!("video:{}:{}", record.stream_id, record.sequence))
        }
        DatasetRecord::AudioFrame(record) => {
            Some(format!("audio:{}:{}", record.stream_id, record.sequence))
        }
        DatasetRecord::TextSegment(record) => Some(format!(
            "text:{}:{}",
            record.stream_id, record.segment_index
        )),
        DatasetRecord::Scene(record) => Some(format!("scene:{}", record.scene_index)),
        DatasetRecord::Cut(record) => Some(format!(
            "cut:{}:{}",
            record.position.frame_index, record.detector
        )),
        DatasetRecord::Observation(record) => Some(observation_identity(record)),
        DatasetRecord::Event(record) => Some(event_identity(record)),
        DatasetRecord::Metric(record) => {
            Some(format!("metric:{}:{}", record.frame_index, record.key))
        }
        DatasetRecord::Feature(record) => Some(format!(
            "feature:{}:{:?}:{:?}:{:?}:{:?}",
            record.name, record.scope, record.timestamp, record.frame_index, record.scene_index
        )),
        DatasetRecord::Track(record) => Some(format!("track:{}", record.track_id)),
    }
}

fn observation_identity(record: &ObservationRecord) -> String {
    format!(
        "observation:{}:{:?}:{:?}:{:?}:{:?}:{:?}",
        record.analyzer, record.kind, record.label, record.timestamp, record.frame, record.track_id
    )
}

fn event_identity(record: &AnalysisEventRecord) -> String {
    format!(
        "event:{}:{}:{:?}",
        record.analyzer, record.label, record.timestamp
    )
}

/// Returns dedupe records.
pub fn dedupe_records(records: Vec<DatasetRecord>) -> Vec<DatasetRecord> {
    dedupe_by(records, record_identity_key)
}

/// Returns dedupe by.
pub fn dedupe_by(
    records: Vec<DatasetRecord>,
    mut key_fn: impl FnMut(&DatasetRecord) -> Option<String>,
) -> Vec<DatasetRecord> {
    let mut seen = BTreeSet::new();
    let mut deduped = Vec::new();
    for record in records {
        let Some(key) = key_fn(&record) else {
            deduped.push(record);
            continue;
        };
        if seen.insert(key) {
            deduped.push(record);
        }
    }
    deduped
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::observation;

    #[test]
    fn dedupes_records_with_stable_identity_keys() {
        let records = vec![
            observation(10, None, "person"),
            observation(10, None, "person"),
        ];
        assert_eq!(dedupe_records(records).len(), 1);
    }
}
