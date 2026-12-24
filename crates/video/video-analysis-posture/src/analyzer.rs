//! Runs a posture backend over video frames and reports observations.

use video_analysis_core::{
    BoundingBox, Observation, ObservationKind, Result, VideoAnalyzer, VideoFrame,
};

use crate::invalid_argument;
use crate::keypoint::{Keypoint, KeypointSpace};
use crate::pose::{Pose3dEstimate, PoseEstimate, PoseSequence};

#[derive(Debug, Clone, Copy, PartialEq)]
/// Data type for posture options.
pub struct PostureOptions {
    /// The keypoint space value.
    pub keypoint_space: KeypointSpace,
    /// The min pose score value.
    pub min_pose_score: Option<f32>,
    /// The min keypoint score value.
    pub min_keypoint_score: Option<f32>,
    /// The infer region value.
    pub infer_region: bool,
}

impl Default for PostureOptions {
    fn default() -> Self {
        Self {
            keypoint_space: KeypointSpace::Pixel,
            min_pose_score: None,
            min_keypoint_score: None,
            infer_region: true,
        }
    }
}

impl PostureOptions {
    /// Validates this value.
    pub fn validate(self) -> Result<()> {
        if let Some(score) = self.min_pose_score {
            if !score.is_finite() {
                return Err(invalid_argument("minimum pose score must be finite"));
            }
        }
        if let Some(score) = self.min_keypoint_score {
            if !score.is_finite() {
                return Err(invalid_argument("minimum keypoint score must be finite"));
            }
        }
        Ok(())
    }
}

/// Trait for posture backend implementations.
pub trait PostureBackend {
    /// Returns estimate frame.
    fn estimate_frame(&mut self, frame: &VideoFrame<'_>) -> Result<Vec<PoseEstimate>>;
}

/// Trait for posture lift backend implementations.
pub trait PostureLiftBackend {
    /// Returns lift sequence.
    fn lift_sequence(
        &mut self,
        sequence: &PoseSequence<PoseEstimate>,
    ) -> Result<PoseSequence<Pose3dEstimate>>;
}

/// Data type for posture analyzer.
pub struct PostureAnalyzer<B> {
    name: String,
    backend: B,
    options: PostureOptions,
}

impl<B> PostureAnalyzer<B> {
    /// Creates a new value.
    pub fn new(name: impl Into<String>, backend: B) -> Self {
        Self {
            name: name.into(),
            backend,
            options: PostureOptions::default(),
        }
    }

    /// Returns options.
    pub fn options(mut self, options: PostureOptions) -> Result<Self> {
        options.validate()?;
        self.options = options;
        Ok(self)
    }

    /// Returns backend.
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// Returns backend mut.
    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }
}

impl<B: PostureBackend> VideoAnalyzer for PostureAnalyzer<B> {
    fn name(&self) -> &str {
        &self.name
    }

    fn process_frame(&mut self, frame: &VideoFrame<'_>) -> Result<Vec<Observation>> {
        self.options.validate()?;
        let estimates = self.backend.estimate_frame(frame)?;
        let mut observations = Vec::new();
        for estimate in estimates {
            estimate.validate()?;
            if self
                .options
                .min_pose_score
                .zip(estimate.score)
                .map(|(minimum, score)| score < minimum)
                .unwrap_or(false)
            {
                continue;
            }
            let keypoints = filtered_keypoints(&estimate, self.options.min_keypoint_score);
            if keypoints.is_empty() {
                continue;
            }
            observations.push(observation_for_pose(
                self.name(),
                frame,
                estimate,
                keypoints,
                self.options,
            ));
        }
        Ok(observations)
    }
}

fn filtered_keypoints(estimate: &PoseEstimate, min_score: Option<f32>) -> Vec<Keypoint> {
    estimate
        .keypoints
        .iter()
        .filter(|keypoint| {
            min_score
                .zip(keypoint.score)
                .map(|(minimum, score)| score >= minimum)
                .unwrap_or(true)
        })
        .cloned()
        .collect()
}

fn observation_for_pose(
    analyzer: &str,
    frame: &VideoFrame<'_>,
    estimate: PoseEstimate,
    keypoints: Vec<Keypoint>,
    options: PostureOptions,
) -> Observation {
    let mut observation =
        Observation::new(analyzer, ObservationKind::Custom("posture".to_string()))
            .at_frame(frame.position)
            .label(estimate.label.unwrap_or_else(|| "pose".to_string()))
            .attribute("keypoint_count", keypoints.len().to_string())
            .attribute("keypoints", encode_keypoints(&keypoints));
    if let Some(score) = estimate.score {
        observation = observation.score(score);
    }
    if let Some(id) = estimate.id {
        observation = observation.track_id(id);
    }
    let region = estimate.region.or_else(|| {
        options
            .infer_region
            .then(|| {
                infer_region(frame, &keypoints, options.keypoint_space)
                    .ok()
                    .flatten()
            })
            .flatten()
    });
    if let Some(region) = region {
        observation = observation.region(region);
    }
    for (key, value) in estimate.attributes {
        observation = observation.attribute(key, value);
    }
    observation
}

fn infer_region(
    frame: &VideoFrame<'_>,
    keypoints: &[Keypoint],
    keypoint_space: KeypointSpace,
) -> Result<Option<BoundingBox>> {
    let visible = keypoints
        .iter()
        .filter(|keypoint| keypoint.visible.unwrap_or(true))
        .collect::<Vec<_>>();
    if visible.is_empty() {
        return Ok(None);
    }

    let scale_x = if keypoint_space == KeypointSpace::Normalized {
        frame.width as f32
    } else {
        1.0
    };
    let scale_y = if keypoint_space == KeypointSpace::Normalized {
        frame.height as f32
    } else {
        1.0
    };

    let min_x = visible
        .iter()
        .map(|keypoint| keypoint.x * scale_x)
        .fold(f32::INFINITY, f32::min)
        .floor()
        .max(0.0) as u32;
    let min_y = visible
        .iter()
        .map(|keypoint| keypoint.y * scale_y)
        .fold(f32::INFINITY, f32::min)
        .floor()
        .max(0.0) as u32;
    let mut max_x = visible
        .iter()
        .map(|keypoint| keypoint.x * scale_x)
        .fold(f32::NEG_INFINITY, f32::max)
        .ceil()
        .min(frame.width as f32) as u32;
    let mut max_y = visible
        .iter()
        .map(|keypoint| keypoint.y * scale_y)
        .fold(f32::NEG_INFINITY, f32::max)
        .ceil()
        .min(frame.height as f32) as u32;
    if max_x <= min_x {
        max_x = (min_x + 1).min(frame.width);
    }
    if max_y <= min_y {
        max_y = (min_y + 1).min(frame.height);
    }
    if max_x <= min_x || max_y <= min_y {
        return Ok(None);
    }
    BoundingBox::new(min_x, min_y, max_x - min_x, max_y - min_y).map(Some)
}

fn encode_keypoints(keypoints: &[Keypoint]) -> String {
    keypoints
        .iter()
        .map(|keypoint| {
            let score = keypoint
                .score
                .map(|score| score.to_string())
                .unwrap_or_default();
            let visible = keypoint
                .visible
                .map(|visible| visible.to_string())
                .unwrap_or_default();
            format!(
                "{}:{:.3}:{:.3}:{score}:{visible}",
                keypoint.name, keypoint.x, keypoint.y
            )
        })
        .collect::<Vec<_>>()
        .join("|")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::frame;

    #[test]
    fn analyzer_emits_pose_observation() {
        struct Backend;

        impl PostureBackend for Backend {
            fn estimate_frame(&mut self, _frame: &VideoFrame<'_>) -> Result<Vec<PoseEstimate>> {
                Ok(vec![PoseEstimate::new([
                    Keypoint::new("left_shoulder", 10.0, 20.0)?.score(0.9)?,
                    Keypoint::new("right_shoulder", 30.0, 20.0)?.score(0.8)?,
                ])?
                .id("pose-1")
                .score(0.95)?])
            }
        }

        let owned = frame();
        let frame = owned.as_frame();
        let mut analyzer = PostureAnalyzer::new("posture", Backend);
        let observations = analyzer.process_frame(&frame).unwrap();
        assert_eq!(observations.len(), 1);
        assert_eq!(observations[0].track_id.as_deref(), Some("pose-1"));
        assert_eq!(observations[0].attributes["keypoint_count"], "2");
    }

    #[test]
    fn analyzer_filters_low_score_keypoints() {
        struct Backend;

        impl PostureBackend for Backend {
            fn estimate_frame(&mut self, _frame: &VideoFrame<'_>) -> Result<Vec<PoseEstimate>> {
                Ok(vec![PoseEstimate::new([
                    Keypoint::new("left_shoulder", 10.0, 20.0)?.score(0.2)?,
                    Keypoint::new("right_shoulder", 30.0, 20.0)?.score(0.3)?,
                ])?
                .score(0.95)?])
            }
        }

        let owned = frame();
        let frame = owned.as_frame();
        let mut analyzer = PostureAnalyzer::new("posture", Backend)
            .options(PostureOptions {
                min_keypoint_score: Some(0.5),
                ..PostureOptions::default()
            })
            .unwrap();
        let observations = analyzer.process_frame(&frame).unwrap();
        assert!(observations.is_empty());
    }
}
