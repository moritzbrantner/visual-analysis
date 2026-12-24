//! The record union and the conversion of analysis output into records.

use serde::{Deserialize, Serialize};

use crate::analysis_records::{
    AnalysisEventRecord, CutRecord, FeatureRecord, MetricRecord, ObservationRecord, SceneRecord,
    TrackRecord,
};
use crate::canonical_wire;
use crate::media_records::{AudioFrameRecord, TextSegmentRecord, VideoFrameRecord};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
/// Variants describing dataset record.
pub enum DatasetRecord {
    /// The video frame variant.
    VideoFrame(VideoFrameRecord),
    /// The audio frame variant.
    AudioFrame(AudioFrameRecord),
    /// The text segment variant.
    TextSegment(TextSegmentRecord),
    /// The scene variant.
    Scene(SceneRecord),
    /// The cut variant.
    Cut(CutRecord),
    /// The observation variant.
    Observation(ObservationRecord),
    /// The event variant.
    Event(AnalysisEventRecord),
    /// The metric variant.
    Metric(MetricRecord),
    /// The feature variant.
    Feature(FeatureRecord),
    /// The track variant.
    Track(TrackRecord),
}

impl DatasetRecord {
    /// Project a record onto the canonical v3 timestamp wire without changing
    /// the in-memory v2-compatible record model.
    pub fn canonical_v3_value(&self) -> std::result::Result<serde_json::Value, String> {
        canonical_wire::encode_record(self)
    }

    /// Decode a v3 record (or an unchanged v2 record) through the explicit
    /// timestamp compatibility adapter.
    pub fn from_canonical_v3_value(value: serde_json::Value) -> std::result::Result<Self, String> {
        canonical_wire::decode_record(value)
    }

    /// Returns kind.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::VideoFrame(_) => "video_frame",
            Self::AudioFrame(_) => "audio_frame",
            Self::TextSegment(_) => "text_segment",
            Self::Scene(_) => "scene",
            Self::Cut(_) => "cut",
            Self::Observation(_) => "observation",
            Self::Event(_) => "event",
            Self::Metric(_) => "metric",
            Self::Feature(_) => "feature",
            Self::Track(_) => "track",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    use video_analysis_core::{Cut, DetectionResult, MetricsSink, MetricsStore, Scene};

    use crate::dataset::AnalysisDataset;
    use crate::test_support::position;

    #[test]
    fn extends_detection_result_into_scene_cut_metric_records() {
        let mut metrics = MetricsStore::default();
        metrics.set_metric(4, "content", 27.5);
        let result = DetectionResult {
            scenes: vec![Scene {
                start: position(0),
                end: position(10),
            }],
            cuts: vec![Cut {
                position: position(10),
                detector: "content",
                score: Some(0.9),
            }],
            metrics,
            frames_processed: 11,
        };

        let mut dataset = AnalysisDataset::empty();
        dataset.extend_detection_result(&result);

        assert_eq!(dataset.scenes().count(), 1);
        assert_eq!(
            dataset
                .records
                .iter()
                .filter(|record| matches!(record, DatasetRecord::Cut(_)))
                .count(),
            1
        );
        assert_eq!(
            dataset
                .records
                .iter()
                .filter(|record| matches!(record, DatasetRecord::Metric(_)))
                .count(),
            1
        );
    }

    #[test]
    fn serializes_and_deserializes_representative_record() {
        let record = DatasetRecord::Feature(
            FeatureRecord::histogram(
                "labels",
                BTreeMap::from([("person".to_string(), 2), ("car".to_string(), 1)]),
            )
            .scene_index(4),
        );

        let json = serde_json::to_string(&record).unwrap();
        let round_trip: DatasetRecord = serde_json::from_str(&json).unwrap();
        assert_eq!(round_trip, record);
    }
}
