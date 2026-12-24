//! Results of scene detection and of recorded and realtime video analysis.

use crate::metrics::MetricsStore;
use crate::observation::Observation;
use crate::scene::{Cut, Scene};
use crate::timecode::FramePosition;

#[derive(Debug, Default, Clone, PartialEq)]
/// Data type for detection result.
pub struct DetectionResult {
    /// The scenes value.
    pub scenes: Vec<Scene>,
    /// The cuts value.
    pub cuts: Vec<Cut>,
    /// The metrics value.
    pub metrics: MetricsStore,
    /// The frames processed value.
    pub frames_processed: u64,
}

#[derive(Debug, Clone, PartialEq)]
/// Data type for frame analysis.
pub struct FrameAnalysis {
    /// The position value.
    pub position: FramePosition,
    /// The cuts value.
    pub cuts: Vec<Cut>,
    /// The frames processed value.
    pub frames_processed: u64,
}

#[derive(Debug, Default, Clone, PartialEq)]
/// Data type for video analysis result.
pub struct VideoAnalysisResult {
    /// The observations value.
    pub observations: Vec<Observation>,
    /// The frames processed value.
    pub frames_processed: u64,
}

#[derive(Debug, Clone, PartialEq)]
/// Data type for video frame analysis.
pub struct VideoFrameAnalysis {
    /// The position value.
    pub position: FramePosition,
    /// The observations value.
    pub observations: Vec<Observation>,
    /// The frames processed value.
    pub frames_processed: u64,
}

#[derive(Debug, Clone, PartialEq)]
/// Data type for scene analysis.
pub struct SceneAnalysis {
    /// The scene index value.
    pub scene_index: u64,
    /// The scene value.
    pub scene: Scene,
    /// The observations value.
    pub observations: Vec<Observation>,
}

#[derive(Debug, Clone, PartialEq)]
/// Data type for realtime video frame analysis.
pub struct RealtimeVideoFrameAnalysis {
    /// The position value.
    pub position: FramePosition,
    /// The scene value.
    pub scene: FrameAnalysis,
    /// The observations value.
    pub observations: Vec<Observation>,
    /// The completed scenes value.
    pub completed_scenes: Vec<SceneAnalysis>,
    /// The frames processed value.
    pub frames_processed: u64,
}

#[derive(Debug, Default, Clone, PartialEq)]
/// Data type for realtime video analysis result.
pub struct RealtimeVideoAnalysisResult {
    /// The detection value.
    pub detection: DetectionResult,
    /// The observations value.
    pub observations: Vec<Observation>,
    /// The scenes value.
    pub scenes: Vec<SceneAnalysis>,
    /// The frames processed value.
    pub frames_processed: u64,
}
