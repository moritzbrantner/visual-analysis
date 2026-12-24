#![doc = include_str!("../README.md")]

mod canonical_wire;
pub mod surface;
use std::collections::BTreeMap;
use std::mem;

use serde::{de::Error as _, ser::Error as _, Deserialize, Serialize};
use video_analysis_core::{
    AnalysisEvent, AudioBuffer, AudioFrame, AudioSampleFormat, BoundingBox, Cut, DetectionResult,
    FramePosition, MetricsStore, Observation, ObservationKind, PixelFormat, Scene, TextSegment,
    Timestamp, VideoFrame,
};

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
struct AnalysisDatasetBorrowed<'a> {
    metadata: &'a DatasetMetadata,
    records: &'a [DatasetRecord],
}

#[derive(Deserialize)]
struct AnalysisDatasetOwned {
    metadata: DatasetMetadata,
    records: Vec<DatasetRecord>,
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

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
/// Data type for timestamp record.
pub struct TimestampRecord {
    /// The PTS value.
    pub pts: i64,
    /// The timebase num value.
    pub timebase_num: i32,
    /// The timebase den value.
    pub timebase_den: i32,
    /// The seconds value.
    pub seconds: f64,
}

impl From<Timestamp> for TimestampRecord {
    fn from(timestamp: Timestamp) -> Self {
        Self {
            pts: timestamp.pts,
            timebase_num: timestamp.timebase.num,
            timebase_den: timestamp.timebase.den,
            seconds: timestamp.seconds(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
/// Data type for frame position record.
pub struct FramePositionRecord {
    /// The frame index value.
    pub frame_index: u64,
    /// Timestamp associated with this value.
    pub timestamp: TimestampRecord,
}

impl From<FramePosition> for FramePositionRecord {
    fn from(position: FramePosition) -> Self {
        Self {
            frame_index: position.frame_index,
            timestamp: position.timestamp.into(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
/// Variants describing pixel format record.
pub enum PixelFormatRecord {
    /// The rgb24 variant.
    Rgb24,
    /// The bgr24 variant.
    Bgr24,
}

impl From<PixelFormat> for PixelFormatRecord {
    fn from(format: PixelFormat) -> Self {
        match format {
            PixelFormat::Rgb24 => Self::Rgb24,
            PixelFormat::Bgr24 => Self::Bgr24,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
/// Variants describing audio sample format record.
pub enum AudioSampleFormatRecord {
    /// The u8 variant.
    U8,
    /// The i16 variant.
    I16,
    /// The i32 variant.
    I32,
    /// The f32 variant.
    F32,
}

impl From<AudioSampleFormat> for AudioSampleFormatRecord {
    fn from(format: AudioSampleFormat) -> Self {
        match format {
            AudioSampleFormat::U8 => Self::U8,
            AudioSampleFormat::I16 => Self::I16,
            AudioSampleFormat::I32 => Self::I32,
            AudioSampleFormat::F32 => Self::F32,
        }
    }
}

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
/// Data type for video frame record.
pub struct VideoFrameRecord {
    /// The stream identifier value.
    pub stream_id: String,
    /// The sequence value.
    pub sequence: u64,
    /// The position value.
    pub position: FramePositionRecord,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// The pixel format value.
    pub pixel_format: PixelFormatRecord,
    /// The stride value.
    pub stride: usize,
    /// The bytes value.
    pub bytes: usize,
}

impl VideoFrameRecord {
    /// Builds this value from frame.
    pub fn from_frame(stream_id: impl Into<String>, sequence: u64, frame: &VideoFrame<'_>) -> Self {
        Self {
            stream_id: stream_id.into(),
            sequence,
            position: frame.position.into(),
            width: frame.width,
            height: frame.height,
            pixel_format: frame.pixel_format.into(),
            stride: frame.stride,
            bytes: frame.stride * frame.height as usize,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
/// Data type for audio frame record.
pub struct AudioFrameRecord {
    /// The stream identifier value.
    pub stream_id: String,
    /// The sequence value.
    pub sequence: u64,
    /// Timestamp associated with this value.
    pub timestamp: TimestampRecord,
    /// Sample rate in hertz.
    pub sample_rate: u32,
    /// Number of audio channels.
    pub channels: u16,
    /// The sample format value.
    pub sample_format: AudioSampleFormatRecord,
    /// The samples per channel value.
    pub samples_per_channel: usize,
    /// The samples value.
    pub samples: usize,
    /// The bytes value.
    pub bytes: usize,
    /// Duration in seconds.
    pub duration_seconds: f64,
}

impl AudioFrameRecord {
    /// Builds this value from frame.
    pub fn from_frame(stream_id: impl Into<String>, sequence: u64, frame: &AudioFrame<'_>) -> Self {
        Self {
            stream_id: stream_id.into(),
            sequence,
            timestamp: frame.timestamp.into(),
            sample_rate: frame.sample_rate,
            channels: frame.channels,
            sample_format: frame.sample_format().into(),
            samples_per_channel: frame.samples_per_channel(),
            samples: frame.sample_count(),
            bytes: audio_buffer_bytes(frame.data),
            duration_seconds: frame.duration_seconds(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
/// Data type for text segment record.
pub struct TextSegmentRecord {
    /// The stream identifier value.
    pub stream_id: String,
    /// The segment index value.
    pub segment_index: u64,
    /// Timestamp associated with this value.
    pub timestamp: Option<TimestampRecord>,
    /// Text content for this value.
    pub text: String,
    /// Language tag for this value.
    pub language: Option<String>,
    /// The is final value.
    pub is_final: bool,
}

impl TextSegmentRecord {
    /// Builds this value from segment.
    pub fn from_segment(stream_id: impl Into<String>, segment: &TextSegment<'_>) -> Self {
        Self {
            stream_id: stream_id.into(),
            segment_index: segment.segment_index,
            // text-core 0.1.x retains media-core 0.1 timestamps. Convert the
            // exact integer coordinates into our media-core 0.2 representation.
            timestamp: segment.timestamp.map(|timestamp| {
                Timestamp::new(
                    timestamp.pts,
                    video_analysis_core::Timebase::new(
                        timestamp.timebase.num,
                        timestamp.timebase.den,
                    ),
                )
                .into()
            }),
            text: segment.text.to_string(),
            language: segment.language.map(str::to_string),
            is_final: segment.is_final,
        }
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

fn audio_buffer_bytes(data: &AudioBuffer) -> usize {
    match data {
        AudioBuffer::U8(values) => mem::size_of_val(values.as_slice()),
        AudioBuffer::I16(values) => mem::size_of_val(values.as_slice()),
        AudioBuffer::I32(values) => mem::size_of_val(values.as_slice()),
        AudioBuffer::F32(values) => mem::size_of_val(values.as_slice()),
    }
}

#[cfg(test)]
mod tests {
    use num_rational::Rational64;
    use video_analysis_core::{
        AudioBuffer, AudioFrame, BoundingBox, Cut, DetectionResult, FramePosition, MetricsSink,
        MetricsStore, Observation, ObservationKind, PixelFormat, Scene, Timebase, Timestamp,
        VideoFrame,
    };

    use super::*;

    fn position(frame_index: u64) -> FramePosition {
        FramePosition::from_frame_index(frame_index, Rational64::new(30, 1))
    }

    #[test]
    fn converts_core_mirror_types() {
        let timestamp = Timestamp::new(3, Timebase::new(1, 2));
        let timestamp_record = TimestampRecord::from(timestamp);
        assert_eq!(timestamp_record.pts, 3);
        assert_eq!(timestamp_record.seconds, 1.5);

        let observation = Observation::new("ocr", ObservationKind::Text)
            .at_timestamp(Timestamp::new(
                9_007_199_254_740_993,
                Timebase::new(1, 90_000),
            ))
            .text("caption");
        let owned_segment = observation.to_text_segment(0).unwrap();
        let record = TextSegmentRecord::from_segment("stream", &owned_segment.as_segment());
        let recorded_timestamp = record.timestamp.unwrap();
        assert_eq!(recorded_timestamp.pts, 9_007_199_254_740_993);
        assert_eq!(recorded_timestamp.timebase_num, 1);
        assert_eq!(recorded_timestamp.timebase_den, 90_000);

        let frame = FramePositionRecord::from(position(9));
        assert_eq!(frame.frame_index, 9);
        assert_eq!(
            PixelFormatRecord::from(PixelFormat::Rgb24),
            PixelFormatRecord::Rgb24
        );
        assert_eq!(
            AudioSampleFormatRecord::from(AudioSampleFormat::F32),
            AudioSampleFormatRecord::F32
        );
        assert_eq!(
            BoundingBoxRecord::from(BoundingBox::new(1, 2, 3, 4).unwrap()).width,
            3
        );
        assert_eq!(
            ObservationKindRecord::from(ObservationKind::Custom("pose".to_string())),
            ObservationKindRecord::Custom("pose".to_string())
        );
    }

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

    #[test]
    fn records_media_without_payload_bytes() {
        let pixels = [1_u8; 12];
        let frame = VideoFrame::packed(position(1), 2, 2, PixelFormat::Rgb24, &pixels, 6).unwrap();
        let record = VideoFrameRecord::from_frame("video:0", 1, &frame);
        assert_eq!(record.bytes, 12);
        assert_eq!(record.width, 2);

        let audio_buffer = AudioBuffer::F32(vec![0.0, 1.0, 0.5, -0.5]);
        let audio = AudioFrame::new(
            Timestamp::new(0, Timebase::new(1, 48_000)),
            48_000,
            2,
            &audio_buffer,
        )
        .unwrap();
        let record = AudioFrameRecord::from_frame("audio:0", 0, &audio);
        assert_eq!(record.samples_per_channel, 2);
        assert_eq!(record.bytes, 16);
    }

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
