//! Named 2D and 3D joints and the space their coordinates live in.

use math_geometry_2d::{NormalizedPoint2, Point2f, Size2u};
use serde::{Deserialize, Serialize};
use video_analysis_core::Result;

use crate::geometry::Point3;
use crate::invalid_argument;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
/// Data type for keypoint.
pub struct Keypoint {
    /// Human-readable name for this value.
    pub name: String,
    /// The x value.
    pub x: f32,
    /// The y value.
    pub y: f32,
    /// Score assigned to this value.
    pub score: Option<f32>,
    /// The visible value.
    pub visible: Option<bool>,
}

impl Keypoint {
    /// Creates a new value.
    pub fn new(name: impl Into<String>, x: f32, y: f32) -> Result<Self> {
        let keypoint = Self {
            name: name.into(),
            x,
            y,
            score: None,
            visible: None,
        };
        keypoint.validate()?;
        Ok(keypoint)
    }

    /// Returns score.
    pub fn score(mut self, score: f32) -> Result<Self> {
        self.score = Some(score);
        self.validate()?;
        Ok(self)
    }

    /// Returns visible.
    pub fn visible(mut self, visible: bool) -> Self {
        self.visible = Some(visible);
        self
    }

    /// Validates this value.
    pub fn validate(&self) -> Result<()> {
        if self.name.is_empty() {
            return Err(invalid_argument("keypoint name must not be empty"));
        }
        if !self.x.is_finite() || !self.y.is_finite() {
            return Err(invalid_argument("keypoint coordinates must be finite"));
        }
        if let Some(score) = self.score {
            if !score.is_finite() {
                return Err(invalid_argument("keypoint score must be finite"));
            }
        }
        Ok(())
    }

    /// Converts this value to point2f.
    pub fn to_point2f(&self) -> Result<Point2f> {
        Ok(Point2f::new(self.x, self.y)?)
    }

    /// Builds this value from point2f.
    pub fn from_point2f(name: impl Into<String>, point: Point2f) -> Result<Self> {
        Self::new(name, point.x, point.y)
    }

    /// Converts this value to normalized point2.
    pub fn to_normalized_point2(&self, image_size: Size2u) -> Result<NormalizedPoint2> {
        Ok(self.to_point2f()?.to_normalized(image_size)?)
    }

    /// Builds this value from normalized point2.
    pub fn from_normalized_point2(
        name: impl Into<String>,
        point: NormalizedPoint2,
        image_size: Size2u,
    ) -> Result<Self> {
        let point = point.to_pixel_point_f32(image_size);
        Self::new(name, point.x, point.y)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
/// Data type for keypoint3d.
pub struct Keypoint3d {
    /// Human-readable name for this value.
    pub name: String,
    /// The position value.
    pub position: Point3,
    /// Score assigned to this value.
    pub score: Option<f32>,
    /// The visible value.
    pub visible: Option<bool>,
}

impl Keypoint3d {
    /// Creates a new value.
    pub fn new(name: impl Into<String>, position: Point3) -> Result<Self> {
        let keypoint = Self {
            name: name.into(),
            position,
            score: None,
            visible: None,
        };
        keypoint.validate()?;
        Ok(keypoint)
    }

    /// Returns score.
    pub fn score(mut self, score: f32) -> Result<Self> {
        self.score = Some(score);
        self.validate()?;
        Ok(self)
    }

    /// Returns visible.
    pub fn visible(mut self, visible: bool) -> Self {
        self.visible = Some(visible);
        self
    }

    /// Validates this value.
    pub fn validate(&self) -> Result<()> {
        if self.name.is_empty() {
            return Err(invalid_argument("3D keypoint name must not be empty"));
        }
        if !self.position.is_finite() {
            return Err(invalid_argument("3D keypoint coordinates must be finite"));
        }
        if let Some(score) = self.score {
            if !score.is_finite() {
                return Err(invalid_argument("3D keypoint score must be finite"));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
/// Variants describing keypoint space.
pub enum KeypointSpace {
    /// The pixel variant.
    Pixel,
    /// The normalized variant.
    Normalized,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keypoints_convert_through_shared_geometry() {
        let keypoint = Keypoint::new("nose", 32.0, 24.0).unwrap();
        let size = Size2u::new(64, 48).unwrap();
        let normalized = keypoint.to_normalized_point2(size).unwrap();
        let round_trip = Keypoint::from_normalized_point2("nose", normalized, size).unwrap();
        assert!((round_trip.x - keypoint.x).abs() < 1.0e-6);
        assert!((round_trip.y - keypoint.y).abs() < 1.0e-6);
    }
}
