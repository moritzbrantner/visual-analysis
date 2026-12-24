//! Observations analyzers report about a frame, and their image region.

use std::collections::BTreeMap;

use media_core::{DetectError, Result, Timestamp};
use text_core::OwnedTextSegment;

use crate::timecode::FramePosition;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
/// Data type for bounding box.
pub struct BoundingBox {
    /// The x value.
    pub x: u32,
    /// The y value.
    pub y: u32,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
}

impl BoundingBox {
    /// Creates a new value.
    pub fn new(x: u32, y: u32, width: u32, height: u32) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(DetectError::InvalidArgument(
                "bounding box must have non-zero width and height".to_string(),
            ));
        }
        Ok(Self {
            x,
            y,
            width,
            height,
        })
    }
}

impl From<BoundingBox> for math_geometry_2d::RectU32 {
    fn from(value: BoundingBox) -> Self {
        Self {
            x: value.x,
            y: value.y,
            width: value.width,
            height: value.height,
        }
    }
}

impl TryFrom<math_geometry_2d::RectU32> for BoundingBox {
    type Error = DetectError;

    fn try_from(value: math_geometry_2d::RectU32) -> std::result::Result<Self, Self::Error> {
        value.validate()?;
        Self::new(value.x, value.y, value.width, value.height)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
/// Variants describing observation kind.
pub enum ObservationKind {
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

#[derive(Debug, Clone, PartialEq)]
/// Data type for observation.
pub struct Observation {
    /// Timestamp associated with this value.
    pub timestamp: Option<Timestamp>,
    /// The frame value.
    pub frame: Option<FramePosition>,
    /// The scene index value.
    pub scene_index: Option<u64>,
    /// The analyzer value.
    pub analyzer: String,
    /// The kind value.
    pub kind: ObservationKind,
    /// Label assigned to this value.
    pub label: Option<String>,
    /// Text content for this value.
    pub text: Option<String>,
    /// Score assigned to this value.
    pub score: Option<f32>,
    /// The region value.
    pub region: Option<BoundingBox>,
    /// The track identifier value.
    pub track_id: Option<String>,
    /// The attributes value.
    pub attributes: BTreeMap<String, String>,
}

impl Observation {
    /// Creates a new value.
    pub fn new(analyzer: impl Into<String>, kind: ObservationKind) -> Self {
        Self {
            timestamp: None,
            frame: None,
            scene_index: None,
            analyzer: analyzer.into(),
            kind,
            label: None,
            text: None,
            score: None,
            region: None,
            track_id: None,
            attributes: BTreeMap::new(),
        }
    }

    /// Returns at frame.
    pub fn at_frame(mut self, position: FramePosition) -> Self {
        self.timestamp = Some(position.timestamp);
        self.frame = Some(position);
        self
    }

    /// Returns at timestamp.
    pub fn at_timestamp(mut self, timestamp: Timestamp) -> Self {
        self.timestamp = Some(timestamp);
        self
    }

    /// Returns in scene.
    pub fn in_scene(mut self, scene_index: u64) -> Self {
        self.scene_index = Some(scene_index);
        self
    }

    /// Returns label.
    pub fn label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }

    /// Returns text.
    pub fn text(mut self, text: impl Into<String>) -> Self {
        self.text = Some(text.into());
        self
    }

    /// Returns score.
    pub fn score(mut self, score: f32) -> Self {
        self.score = Some(score);
        self
    }

    /// Returns region.
    pub fn region(mut self, region: BoundingBox) -> Self {
        self.region = Some(region);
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

    /// Converts this value to text segment.
    pub fn to_text_segment(&self, segment_index: u64) -> Option<OwnedTextSegment> {
        let text = self.text.as_ref()?;
        let mut segment = OwnedTextSegment::new(segment_index, text.clone());
        if let Some(timestamp) = self.timestamp {
            // text-core 0.1.x still re-exports media-core 0.1's Timestamp.
            // Preserve the exact PTS and timebase at this compatibility edge.
            segment = segment.timestamp(text_core::Timestamp::new(
                timestamp.pts,
                text_core::Timebase::new(timestamp.timebase.num, timestamp.timebase.den),
            ));
        }
        if let Some(language) = self.attributes.get("language") {
            segment = segment.language(language.clone());
        }
        Some(segment)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use media_core::Timebase;

    #[test]
    fn text_segment_preserves_pts_beyond_f64_integer_precision() {
        // A seconds-based roundtrip cannot retain every PTS above 2^53.
        let source_timestamp = Timestamp::new(9_007_199_254_740_993, Timebase::new(1, 90_000));
        let observation = Observation::new("ocr", ObservationKind::Text)
            .at_timestamp(source_timestamp)
            .text("subtitle");
        let segment = observation.to_text_segment(7).unwrap();
        let timestamp = segment.timestamp.unwrap();

        assert_eq!(timestamp.pts, source_timestamp.pts);
        assert_eq!(timestamp.timebase.num, 1);
        assert_eq!(timestamp.timebase.den, 90_000);
    }
}
