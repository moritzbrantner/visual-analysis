//! The dataset, its metadata and its versioned serialization.

use std::collections::BTreeMap;

use serde::de::Error as _;
use serde::ser::Error as _;
use serde::{Deserialize, Serialize};
use video_analysis_core::{AnalysisEvent, DetectionResult, Observation};

use crate::analysis_records::{
    metric_records, AnalysisEventRecord, CutRecord, FeatureRecord, ObservationRecord, SceneRecord,
    TrackRecord,
};
use crate::canonical_wire;
use crate::record::DatasetRecord;

/// Constant for dataset schema version.
pub const DATASET_SCHEMA_VERSION: u32 = 2;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
/// Data type for dataset metadata.
pub struct DatasetMetadata {
    /// The schema version value.
    pub schema_version: u32,
    /// Human-readable name for this value.
    pub name: Option<String>,
    /// The source value.
    pub source: Option<String>,
    /// The created at value.
    pub created_at: Option<String>,
    /// The attributes value.
    pub attributes: BTreeMap<String, String>,
}

impl Default for DatasetMetadata {
    fn default() -> Self {
        Self {
            schema_version: DATASET_SCHEMA_VERSION,
            name: None,
            source: None,
            created_at: None,
            attributes: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
/// Data type for analysis dataset.
pub struct AnalysisDataset {
    /// Metadata associated with this value.
    pub metadata: DatasetMetadata,
    /// The records value.
    pub records: Vec<DatasetRecord>,
}

// The existing record types remain source-compatible. Only the dataset's
// versioned persistence boundary chooses between legacy v2 timestamps and
// canonical Foundation timestamps; changing a TimestampRecord field would
// silently invalidate existing dataset consumers.
#[derive(Serialize)]
pub(crate) struct AnalysisDatasetBorrowed<'a> {
    pub(crate) metadata: &'a DatasetMetadata,
    pub(crate) records: &'a [DatasetRecord],
}

#[derive(Deserialize)]
pub(crate) struct AnalysisDatasetOwned {
    pub(crate) metadata: DatasetMetadata,
    pub(crate) records: Vec<DatasetRecord>,
}

impl Serialize for AnalysisDataset {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        if self.metadata.schema_version == canonical_wire::CANONICAL_SCHEMA_VERSION {
            canonical_wire::encode_dataset(self)
                .map_err(S::Error::custom)?
                .serialize(serializer)
        } else {
            AnalysisDatasetBorrowed {
                metadata: &self.metadata,
                records: &self.records,
            }
            .serialize(serializer)
        }
    }
}

impl<'de> Deserialize<'de> for AnalysisDataset {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = serde_json::Value::deserialize(deserializer)?;
        if value
            .pointer("/metadata/schema_version")
            .and_then(serde_json::Value::as_u64)
            == Some(u64::from(canonical_wire::CANONICAL_SCHEMA_VERSION))
        {
            canonical_wire::decode_dataset(value).map_err(D::Error::custom)
        } else {
            let wire: AnalysisDatasetOwned =
                serde_json::from_value(value).map_err(D::Error::custom)?;
            Ok(Self {
                metadata: wire.metadata,
                records: wire.records,
            })
        }
    }
}

impl AnalysisDataset {
    /// Explicitly opt into the v3 canonical rational-timestamp wire contract.
    ///
    /// Existing v2 datasets remain v2 when serialized or loaded unchanged.
    /// Promotion validates timebases and refuses inconsistent derived seconds.
    pub fn promote_to_canonical_v3(&mut self) -> std::result::Result<(), String> {
        if self.metadata.schema_version != DATASET_SCHEMA_VERSION
            && self.metadata.schema_version != canonical_wire::CANONICAL_SCHEMA_VERSION
        {
            return Err("only v2 or v3 datasets can use the canonical timestamp wire".into());
        }
        let previous = self.metadata.schema_version;
        self.metadata.schema_version = canonical_wire::CANONICAL_SCHEMA_VERSION;
        if let Err(error) = canonical_wire::encode_dataset(self) {
            self.metadata.schema_version = previous;
            return Err(error);
        }
        Ok(())
    }

    /// Creates a new value.
    pub fn new(metadata: DatasetMetadata) -> Self {
        Self {
            metadata,
            records: Vec::new(),
        }
    }

    /// Returns empty.
    pub fn empty() -> Self {
        Self::new(DatasetMetadata::default())
    }

    /// Adds push to this value.
    pub fn push(&mut self, record: DatasetRecord) {
        self.records.push(record);
    }

    /// Returns extend records.
    pub fn extend_records(&mut self, records: impl IntoIterator<Item = DatasetRecord>) {
        self.records.extend(records);
    }

    /// Returns extend detection result.
    pub fn extend_detection_result(&mut self, result: &DetectionResult) {
        self.records
            .extend(result.scenes.iter().enumerate().map(|(index, scene)| {
                DatasetRecord::Scene(SceneRecord::from_scene(index as u64, scene))
            }));
        self.records.extend(
            result
                .cuts
                .iter()
                .map(|cut| DatasetRecord::Cut(CutRecord::from_cut(cut))),
        );
        self.records
            .extend(metric_records(&result.metrics).map(DatasetRecord::Metric));
    }

    /// Returns extend observations.
    pub fn extend_observations(&mut self, observations: impl IntoIterator<Item = Observation>) {
        self.records
            .extend(observations.into_iter().map(|observation| {
                DatasetRecord::Observation(ObservationRecord::from_observation(observation))
            }));
    }

    /// Returns extend events.
    pub fn extend_events(&mut self, events: impl IntoIterator<Item = AnalysisEvent>) {
        self.records.extend(
            events
                .into_iter()
                .map(|event| DatasetRecord::Event(AnalysisEventRecord::from_event(event))),
        );
    }

    /// Returns records.
    pub fn records(&self) -> impl Iterator<Item = &DatasetRecord> {
        self.records.iter()
    }

    /// Returns scenes.
    pub fn scenes(&self) -> impl Iterator<Item = &SceneRecord> {
        self.records.iter().filter_map(|record| match record {
            DatasetRecord::Scene(scene) => Some(scene),
            _ => None,
        })
    }

    /// Returns observations.
    pub fn observations(&self) -> impl Iterator<Item = &ObservationRecord> {
        self.records.iter().filter_map(|record| match record {
            DatasetRecord::Observation(observation) => Some(observation),
            _ => None,
        })
    }

    /// Returns events.
    pub fn events(&self) -> impl Iterator<Item = &AnalysisEventRecord> {
        self.records.iter().filter_map(|record| match record {
            DatasetRecord::Event(event) => Some(event),
            _ => None,
        })
    }

    /// Returns features.
    pub fn features(&self) -> impl Iterator<Item = &FeatureRecord> {
        self.records.iter().filter_map(|record| match record {
            DatasetRecord::Feature(feature) => Some(feature),
            _ => None,
        })
    }

    /// Returns tracks.
    pub fn tracks(&self) -> impl Iterator<Item = &TrackRecord> {
        self.records.iter().filter_map(|record| match record {
            DatasetRecord::Track(track) => Some(track),
            _ => None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use video_analysis_core::{ObservationKind, Timebase, Timestamp};

    use crate::media_records::TimestampRecord;

    #[test]
    fn canonical_v3_roundtrip_preserves_integer_pts_without_persisted_seconds() {
        let timestamp = Timestamp::new(i64::MAX, Timebase::new(1, 90_000));
        let mut dataset = AnalysisDataset::empty();
        dataset.push(DatasetRecord::Observation(
            ObservationRecord::from_observation(
                Observation::new("ocr", ObservationKind::Text).at_timestamp(timestamp),
            ),
        ));
        dataset.promote_to_canonical_v3().unwrap();

        let wire = serde_json::to_value(&dataset).unwrap();
        assert_eq!(wire["metadata"]["schema_version"], 3);
        assert_eq!(
            wire["records"][0]["observation"]["timestamp"],
            serde_json::json!({"pts": i64::MAX.to_string(), "timebase": {"num": 1, "den": 90_000}})
        );
        assert!(wire["records"][0]["observation"]["timestamp"]
            .get("seconds")
            .is_none());
        let decoded: AnalysisDataset = serde_json::from_value(wire).unwrap();
        assert_eq!(decoded, dataset);
    }

    #[test]
    fn legacy_v2_timestamps_roundtrip_in_their_original_shape() {
        let mut dataset = AnalysisDataset::empty();
        dataset.push(DatasetRecord::Observation(
            ObservationRecord::from_observation(
                Observation::new("ocr", ObservationKind::Text)
                    .at_timestamp(Timestamp::new(15, Timebase::new(1, 10))),
            ),
        ));
        let wire = serde_json::to_value(&dataset).unwrap();
        assert_eq!(wire["metadata"]["schema_version"], 2);
        let timestamp = &wire["records"][0]["observation"]["timestamp"];
        assert_eq!(timestamp["timebase_den"], 10);
        assert_eq!(timestamp["seconds"], 1.5);
        assert_eq!(
            serde_json::from_value::<AnalysisDataset>(wire).unwrap(),
            dataset
        );
    }

    #[test]
    fn v3_migration_rejects_divergent_legacy_seconds() {
        let mut dataset = AnalysisDataset::empty();
        let mut record = TimestampRecord::from(Timestamp::new(15, Timebase::new(1, 10)));
        record.seconds = 999.0;
        dataset.push(DatasetRecord::Observation(ObservationRecord {
            timestamp: Some(record),
            ..ObservationRecord::from_observation(Observation::new("ocr", ObservationKind::Text))
        }));

        assert!(dataset.promote_to_canonical_v3().is_err());
        assert_eq!(dataset.metadata.schema_version, 2);
    }

    #[test]
    fn v3_deserialization_rejects_legacy_timestamp_shapes() {
        let mut dataset = AnalysisDataset::empty();
        dataset.push(DatasetRecord::Observation(
            ObservationRecord::from_observation(
                Observation::new("ocr", ObservationKind::Text)
                    .at_timestamp(Timestamp::new(4, Timebase::new(1, 24))),
            ),
        ));
        let mut wire = serde_json::to_value(dataset).unwrap();
        wire["metadata"]["schema_version"] = 3.into();
        assert!(serde_json::from_value::<AnalysisDataset>(wire).is_err());
    }
}
