//! 2D and 3D pose estimates, stick figures and pose sequences.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use video_analysis_core::{BoundingBox, Result};

use crate::geometry::LineSegment3;
use crate::invalid_argument;
use crate::keypoint::{Keypoint, Keypoint3d};
use crate::skeleton::Skeleton;

#[derive(Debug, Clone, PartialEq)]
/// Data type for pose estimate.
pub struct PoseEstimate {
    /// Identifier for this value.
    pub id: Option<String>,
    /// Label assigned to this value.
    pub label: Option<String>,
    /// Score assigned to this value.
    pub score: Option<f32>,
    /// The region value.
    pub region: Option<BoundingBox>,
    /// The keypoints value.
    pub keypoints: Vec<Keypoint>,
    /// The attributes value.
    pub attributes: BTreeMap<String, String>,
}

impl PoseEstimate {
    /// Creates a new value.
    pub fn new(keypoints: impl IntoIterator<Item = Keypoint>) -> Result<Self> {
        let estimate = Self {
            id: None,
            label: None,
            score: None,
            region: None,
            keypoints: keypoints.into_iter().collect(),
            attributes: BTreeMap::new(),
        };
        estimate.validate()?;
        Ok(estimate)
    }

    /// Returns identifier.
    pub fn id(mut self, id: impl Into<String>) -> Self {
        self.id = Some(id.into());
        self
    }

    /// Returns label.
    pub fn label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }

    /// Returns score.
    pub fn score(mut self, score: f32) -> Result<Self> {
        self.score = Some(score);
        self.validate()?;
        Ok(self)
    }

    /// Returns region.
    pub fn region(mut self, region: BoundingBox) -> Self {
        self.region = Some(region);
        self
    }

    /// Returns attribute.
    pub fn attribute(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.attributes.insert(key.into(), value.into());
        self
    }

    /// Returns keypoint.
    pub fn keypoint(&self, name: &str) -> Option<&Keypoint> {
        self.keypoints.iter().find(|keypoint| keypoint.name == name)
    }

    /// Validates this value.
    pub fn validate(&self) -> Result<()> {
        if self.keypoints.is_empty() {
            return Err(invalid_argument(
                "pose estimate must contain at least one keypoint",
            ));
        }
        if let Some(score) = self.score {
            if !score.is_finite() {
                return Err(invalid_argument("pose score must be finite"));
            }
        }
        for keypoint in &self.keypoints {
            keypoint.validate()?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
/// Data type for pose3d estimate.
pub struct Pose3dEstimate {
    /// Identifier for this value.
    pub id: Option<String>,
    /// Label assigned to this value.
    pub label: Option<String>,
    /// Score assigned to this value.
    pub score: Option<f32>,
    /// The keypoints value.
    pub keypoints: Vec<Keypoint3d>,
    /// The attributes value.
    pub attributes: BTreeMap<String, String>,
}

impl Pose3dEstimate {
    /// Creates a new value.
    pub fn new(keypoints: impl IntoIterator<Item = Keypoint3d>) -> Result<Self> {
        let estimate = Self {
            id: None,
            label: None,
            score: None,
            keypoints: keypoints.into_iter().collect(),
            attributes: BTreeMap::new(),
        };
        estimate.validate()?;
        Ok(estimate)
    }

    /// Returns identifier.
    pub fn id(mut self, id: impl Into<String>) -> Self {
        self.id = Some(id.into());
        self
    }

    /// Returns label.
    pub fn label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }

    /// Returns score.
    pub fn score(mut self, score: f32) -> Result<Self> {
        self.score = Some(score);
        self.validate()?;
        Ok(self)
    }

    /// Returns attribute.
    pub fn attribute(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.attributes.insert(key.into(), value.into());
        self
    }

    /// Returns keypoint.
    pub fn keypoint(&self, name: &str) -> Option<&Keypoint3d> {
        self.keypoints.iter().find(|keypoint| keypoint.name == name)
    }

    /// Validates this value.
    pub fn validate(&self) -> Result<()> {
        if self.keypoints.is_empty() {
            return Err(invalid_argument(
                "3D pose estimate must contain at least one keypoint",
            ));
        }
        if let Some(score) = self.score {
            if !score.is_finite() {
                return Err(invalid_argument("3D pose score must be finite"));
            }
        }
        for keypoint in &self.keypoints {
            keypoint.validate()?;
        }
        Ok(())
    }

    /// Converts this value to stick figure.
    pub fn to_stick_figure(&self, skeleton: Skeleton) -> Result<StickFigure3d> {
        StickFigure3d::new(skeleton, self.keypoints.clone())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
/// Data type for stick figure3d.
pub struct StickFigure3d {
    /// The skeleton value.
    pub skeleton: Skeleton,
    /// The keypoints value.
    pub keypoints: Vec<Keypoint3d>,
}

impl StickFigure3d {
    /// Creates a new value.
    pub fn new(skeleton: Skeleton, keypoints: impl Into<Vec<Keypoint3d>>) -> Result<Self> {
        let figure = Self {
            skeleton,
            keypoints: keypoints.into(),
        };
        figure.validate()?;
        Ok(figure)
    }

    /// Validates this value.
    pub fn validate(&self) -> Result<()> {
        for keypoint in &self.keypoints {
            keypoint.validate()?;
        }
        Ok(())
    }

    /// Returns keypoint.
    pub fn keypoint(&self, name: &str) -> Option<&Keypoint3d> {
        self.keypoints.iter().find(|keypoint| keypoint.name == name)
    }

    /// Returns segments.
    pub fn segments(&self) -> Result<Vec<LineSegment3>> {
        self.validate()?;
        let mut segments = Vec::new();
        for edge in &self.skeleton.edges {
            let Some(from) = self.keypoint(&edge.from) else {
                continue;
            };
            let Some(to) = self.keypoint(&edge.to) else {
                continue;
            };
            segments.push(LineSegment3::new(from.position, to.position)?);
        }
        Ok(segments)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
/// Data type for pose sequence.
pub struct PoseSequence<T> {
    /// The frames value.
    pub frames: Vec<T>,
}

impl<T> PoseSequence<T> {
    /// Creates a new value.
    pub fn new(frames: impl Into<Vec<T>>) -> Self {
        Self {
            frames: frames.into(),
        }
    }

    /// Returns len.
    pub fn len(&self) -> usize {
        self.frames.len()
    }

    /// Returns whether is empty.
    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    /// Returns frames.
    pub fn frames(&self) -> &[T] {
        &self.frames
    }
}
