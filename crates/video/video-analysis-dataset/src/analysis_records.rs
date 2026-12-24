//! Records of scenes, cuts, observations, events, metrics, features and tracks.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use video_analysis_core::{
    AnalysisEvent, BoundingBox, Cut, MetricsStore, Observation, ObservationKind, Scene, Timestamp,
};

use crate::media_records::{FramePositionRecord, TimestampRecord};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
/// Data type for bounding box record.
pub struct BoundingBoxRecord {
    /// The x value.
    pub x: u32,
    /// The y value.
    pub y: u32,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
}

impl From<BoundingBox> for BoundingBoxRecord {
    fn from(region: BoundingBox) -> Self {
        Self {
            x: region.x,
            y: region.y,
            width: region.width,
            height: region.height,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
/// Variants describing observation kind record.
pub enum ObservationKindRecord {
    /// The text variant.
    Text,
    /// The face variant.
    Face,
    /// The object variant.
    Object,
    /// The scene variant.
    Scene,
    /// The custom variant.
    Custom(String),
}

impl From<ObservationKind> for ObservationKindRecord {
    fn from(kind: ObservationKind) -> Self {
        match kind {
            ObservationKind::Text => Self::Text,
            ObservationKind::Face => Self::Face,
            ObservationKind::Object => Self::Object,
            ObservationKind::Scene => Self::Scene,
            ObservationKind::Custom(value) => Self::Custom(value),
        }
    }
}

impl From<&ObservationKind> for ObservationKindRecord {
    fn from(kind: &ObservationKind) -> Self {
        kind.clone().into()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
/// Data type for scene record.
pub struct SceneRecord {
    /// The scene index value.
    pub scene_index: u64,
    /// The start value.
    pub start: FramePositionRecord,
    /// The end value.
    pub end: FramePositionRecord,
    /// Duration in seconds.
    pub duration_seconds: f64,
}

impl SceneRecord {
    /// Builds this value from scene.
    pub fn from_scene(scene_index: u64, scene: &Scene) -> Self {
        let duration_seconds =
            (scene.end.timestamp.seconds() - scene.start.timestamp.seconds()).max(0.0);
        Self {
            scene_index,
            start: scene.start.into(),
            end: scene.end.into(),
            duration_seconds,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
/// Data type for cut record.
pub struct CutRecord {
    /// The position value.
    pub position: FramePositionRecord,
    /// The detector value.
    pub detector: String,
    /// Score assigned to this value.
    pub score: Option<f32>,
}

impl CutRecord {
    /// Builds this value from cut.
    pub fn from_cut(cut: &Cut) -> Self {
        Self {
            position: cut.position.into(),
            detector: cut.detector.to_string(),
            score: cut.score,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
/// Data type for observation record.
pub struct ObservationRecord {
    /// Timestamp associated with this value.
    pub timestamp: Option<TimestampRecord>,
    /// The frame value.
    pub frame: Option<FramePositionRecord>,
    /// The scene index value.
    pub scene_index: Option<u64>,
    /// The analyzer value.
    pub analyzer: String,
    /// The kind value.
    pub kind: ObservationKindRecord,
    /// Label assigned to this value.
    pub label: Option<String>,
    /// Text content for this value.
    pub text: Option<String>,
    /// Score assigned to this value.
    pub score: Option<f32>,
    /// The region value.
    pub region: Option<BoundingBoxRecord>,
    /// The track identifier value.
    pub track_id: Option<String>,
    /// The attributes value.
    pub attributes: BTreeMap<String, String>,
}

impl ObservationRecord {
    /// Builds this value from observation.
    pub fn from_observation(observation: Observation) -> Self {
        Self {
            timestamp: observation.timestamp.map(Into::into),
            frame: observation.frame.map(Into::into),
            scene_index: observation.scene_index,
            analyzer: observation.analyzer,
            kind: observation.kind.into(),
            label: observation.label,
            text: observation.text,
            score: observation.score,
            region: observation.region.map(Into::into),
            track_id: observation.track_id,
            attributes: observation.attributes,
        }
    }

    /// Builds this value from observation ref.
    pub fn from_observation_ref(observation: &Observation) -> Self {
        Self {
            timestamp: observation.timestamp.map(Into::into),
            frame: observation.frame.map(Into::into),
            scene_index: observation.scene_index,
            analyzer: observation.analyzer.clone(),
            kind: (&observation.kind).into(),
            label: observation.label.clone(),
            text: observation.text.clone(),
            score: observation.score,
            region: observation.region.map(Into::into),
            track_id: observation.track_id.clone(),
            attributes: observation.attributes.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
/// Data type for analysis event record.
pub struct AnalysisEventRecord {
    /// Timestamp associated with this value.
    pub timestamp: Option<TimestampRecord>,
    /// The analyzer value.
    pub analyzer: String,
    /// Label assigned to this value.
    pub label: String,
    /// Score assigned to this value.
    pub score: Option<f32>,
}

impl AnalysisEventRecord {
    /// Builds this value from event.
    pub fn from_event(event: AnalysisEvent) -> Self {
        Self {
            timestamp: event.timestamp.map(Into::into),
            analyzer: event.analyzer,
            label: event.label,
            score: event.score,
        }
    }

    /// Builds this value from event ref.
    pub fn from_event_ref(event: &AnalysisEvent) -> Self {
        Self {
            timestamp: event.timestamp.map(Into::into),
            analyzer: event.analyzer.clone(),
            label: event.label.clone(),
            score: event.score,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
/// Data type for metric record.
pub struct MetricRecord {
    /// The frame index value.
    pub frame_index: u64,
    /// The key value.
    pub key: String,
    /// The value value.
    pub value: f64,
}

impl MetricRecord {
    /// Creates a new value.
    pub fn new(frame_index: u64, key: impl Into<String>, value: f64) -> Self {
        Self {
            frame_index,
            key: key.into(),
            value,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
/// Data type for feature record.
pub struct FeatureRecord {
    /// Human-readable name for this value.
    pub name: String,
    /// The scope value.
    pub scope: Option<String>,
    /// Timestamp associated with this value.
    pub timestamp: Option<TimestampRecord>,
    /// The frame index value.
    pub frame_index: Option<u64>,
    /// The scene index value.
    pub scene_index: Option<u64>,
    /// The track identifier value.
    pub track_id: Option<String>,
    /// The value value.
    pub value: FeatureValue,
    /// The attributes value.
    pub attributes: BTreeMap<String, String>,
}

impl FeatureRecord {
    /// Creates a new value.
    pub fn new(name: impl Into<String>, value: FeatureValue) -> Self {
        Self {
            name: name.into(),
            scope: None,
            timestamp: None,
            frame_index: None,
            scene_index: None,
            track_id: None,
            value,
            attributes: BTreeMap::new(),
        }
    }

    /// Returns number.
    pub fn number(name: impl Into<String>, value: f64) -> Self {
        Self::new(name, FeatureValue::Number(value))
    }

    /// Returns integer.
    pub fn integer(name: impl Into<String>, value: i64) -> Self {
        Self::new(name, FeatureValue::Integer(value))
    }

    /// Returns histogram.
    pub fn histogram(name: impl Into<String>, value: BTreeMap<String, u64>) -> Self {
        Self::new(name, FeatureValue::Histogram(value))
    }

    /// Returns scope.
    pub fn scope(mut self, scope: impl Into<String>) -> Self {
        self.scope = Some(scope.into());
        self
    }

    /// Returns timestamp.
    pub fn timestamp(mut self, timestamp: Timestamp) -> Self {
        self.timestamp = Some(timestamp.into());
        self
    }

    /// Returns frame index.
    pub fn frame_index(mut self, frame_index: u64) -> Self {
        self.frame_index = Some(frame_index);
        self
    }

    /// Returns scene index.
    pub fn scene_index(mut self, scene_index: u64) -> Self {
        self.scene_index = Some(scene_index);
        self
    }

    /// Returns track identifier.
    pub fn track_id(mut self, track_id: impl Into<String>) -> Self {
        self.track_id = Some(track_id.into());
        self
    }

    /// Returns attribute.
    pub fn attribute(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.attributes.insert(key.into(), value.into());
        self
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
/// Data type for track record.
pub struct TrackRecord {
    /// The track identifier value.
    pub track_id: String,
    /// The kind value.
    pub kind: Option<ObservationKindRecord>,
    /// Label assigned to this value.
    pub label: Option<String>,
    /// The first frame value.
    pub first_frame: Option<u64>,
    /// The last frame value.
    pub last_frame: Option<u64>,
    /// The first timestamp value.
    pub first_timestamp: Option<TimestampRecord>,
    /// The last timestamp value.
    pub last_timestamp: Option<TimestampRecord>,
    /// The observations value.
    pub observations: u64,
    /// The attributes value.
    pub attributes: BTreeMap<String, String>,
}

impl TrackRecord {
    /// Creates a new value.
    pub fn new(track_id: impl Into<String>) -> Self {
        Self {
            track_id: track_id.into(),
            kind: None,
            label: None,
            first_frame: None,
            last_frame: None,
            first_timestamp: None,
            last_timestamp: None,
            observations: 0,
            attributes: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
/// Variants describing feature value.
pub enum FeatureValue {
    /// The number variant.
    Number(f64),
    /// The integer variant.
    Integer(i64),
    /// The boolean variant.
    Boolean(bool),
    /// The text variant.
    Text(String),
    /// The vector variant.
    Vector(Vec<f32>),
    /// The histogram variant.
    Histogram(BTreeMap<String, u64>),
}

/// Returns metric records.
pub fn metric_records(metrics: &MetricsStore) -> impl Iterator<Item = MetricRecord> + '_ {
    metrics.rows().iter().flat_map(|(frame_index, row)| {
        row.iter()
            .map(move |(key, value)| MetricRecord::new(*frame_index, key.clone(), *value))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use video_analysis_core::Timebase;

    use crate::dataset::AnalysisDataset;
    use crate::test_support::position;

    #[test]
    fn observations_and_events_keep_fields() {
        let observation = Observation::new("objects", ObservationKind::Object)
            .at_frame(position(3))
            .in_scene(1)
            .label("person")
            .score(0.8)
            .region(BoundingBox::new(1, 2, 3, 4).unwrap())
            .track_id("t1")
            .attribute("source", "test");
        let event = AnalysisEvent::new("audio", "speech")
            .at_timestamp(Timestamp::new(2, Timebase::new(1, 1)))
            .score(0.7);

        let mut dataset = AnalysisDataset::empty();
        dataset.extend_observations([observation]);
        dataset.extend_events([event]);

        let observation = dataset.observations().next().unwrap();
        assert_eq!(observation.label.as_deref(), Some("person"));
        assert_eq!(observation.track_id.as_deref(), Some("t1"));
        assert_eq!(observation.attributes["source"], "test");
        assert_eq!(dataset.events().next().unwrap().label, "speech");
    }
}
