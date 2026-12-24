//! A detection in one frame, and the backend trait that produces detections.

use std::collections::BTreeMap;

use video_analysis_core::{BoundingBox, DetectError, ObservationKind, Result, VideoFrame};
use vision_core::{VisualDetection, VisualDetectionKind, VisualRegion};

#[derive(Debug, Clone, PartialEq)]
/// Data type for tracked detection.
pub struct TrackedDetection {
    /// The kind value.
    pub kind: ObservationKind,
    /// The region value.
    pub region: BoundingBox,
    /// Label assigned to this value.
    pub label: Option<String>,
    /// Score assigned to this value.
    pub score: Option<f32>,
    /// The track hint value.
    pub track_hint: Option<String>,
    /// The attributes value.
    pub attributes: BTreeMap<String, String>,
}

impl TrackedDetection {
    /// Creates a new value.
    pub fn new(region: BoundingBox) -> Self {
        Self {
            kind: ObservationKind::Object,
            region,
            label: None,
            score: None,
            track_hint: None,
            attributes: BTreeMap::new(),
        }
    }

    /// Returns kind.
    pub fn kind(mut self, kind: ObservationKind) -> Self {
        self.kind = kind;
        self
    }

    /// Returns label.
    pub fn label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }

    /// Returns score.
    pub fn score(mut self, score: f32) -> Self {
        self.score = Some(score);
        self
    }

    /// Returns track hint.
    pub fn track_hint(mut self, track_hint: impl Into<String>) -> Self {
        self.track_hint = Some(track_hint.into());
        self
    }

    /// Returns attribute.
    pub fn attribute(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.attributes.insert(key.into(), value.into());
        self
    }

    /// Converts this tracked detection into a shared visual detection.
    pub fn to_visual_detection(&self) -> Result<VisualDetection> {
        let kind = if self
            .label
            .as_deref()
            .is_some_and(|label| label.eq_ignore_ascii_case("person"))
        {
            VisualDetectionKind::Person
        } else {
            visual_kind_from_observation(&self.kind)
        };
        let mut visual =
            VisualDetection::new(kind, VisualRegion::from(self.region)).map_err(vision_error)?;
        if let Some(label) = &self.label {
            visual = visual.label(label.clone()).map_err(vision_error)?;
        }
        if let Some(score) = self.score {
            visual = visual.score(score).map_err(vision_error)?;
        }
        if let Some(track_hint) = &self.track_hint {
            visual = visual.id(track_hint.clone()).map_err(vision_error)?;
        }
        visual.attributes = self.attributes.clone();
        Ok(visual)
    }
}

impl TryFrom<TrackedDetection> for VisualDetection {
    type Error = DetectError;

    fn try_from(value: TrackedDetection) -> std::result::Result<Self, Self::Error> {
        value.to_visual_detection()
    }
}

impl TryFrom<&TrackedDetection> for VisualDetection {
    type Error = DetectError;

    fn try_from(value: &TrackedDetection) -> std::result::Result<Self, Self::Error> {
        value.to_visual_detection()
    }
}

/// Trait for object detection backend implementations.
pub trait ObjectDetectionBackend {
    /// Returns detect frame.
    fn detect_frame(&mut self, frame: &VideoFrame<'_>) -> Result<Vec<TrackedDetection>>;
}

fn visual_kind_from_observation(kind: &ObservationKind) -> VisualDetectionKind {
    match kind {
        ObservationKind::Face => VisualDetectionKind::Face,
        ObservationKind::Object => VisualDetectionKind::Object,
        ObservationKind::Text => VisualDetectionKind::TextRegion,
        ObservationKind::Custom(value) => {
            if value.trim().is_empty() {
                VisualDetectionKind::Object
            } else {
                VisualDetectionKind::Custom(value.clone())
            }
        }
        _ => VisualDetectionKind::Custom(format!("{kind:?}")),
    }
}

fn vision_error(error: vision_core::VisionError) -> DetectError {
    DetectError::InvalidArgument(error.to_string())
}
