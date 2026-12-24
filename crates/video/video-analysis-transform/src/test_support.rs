//! Fixtures shared by the unit tests of several modules.

use num_rational::Rational64;
use video_analysis_core::{FramePosition, Observation, ObservationKind, Scene};
use video_analysis_dataset::{DatasetRecord, SceneRecord};

pub(crate) fn position(frame_index: u64) -> FramePosition {
    FramePosition::from_frame_index(frame_index, Rational64::new(10, 1))
}

pub(crate) fn scene(index: u64, start: u64, end: u64) -> DatasetRecord {
    DatasetRecord::Scene(SceneRecord::from_scene(
        index,
        &Scene {
            start: position(start),
            end: position(end),
        },
    ))
}

pub(crate) fn observation(frame: u64, scene_index: Option<u64>, label: &str) -> DatasetRecord {
    let mut observation = Observation::new("objects", ObservationKind::Object)
        .at_frame(position(frame))
        .label(label);
    if let Some(scene_index) = scene_index {
        observation = observation.in_scene(scene_index);
    }
    DatasetRecord::Observation(video_analysis_dataset::ObservationRecord::from_observation(
        observation,
    ))
}
