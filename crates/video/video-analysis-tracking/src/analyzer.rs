//! Runs a detection backend and the tracker over video frames.

use video_analysis_core::{Observation, Result, VideoAnalyzer, VideoFrame};

use crate::detection::ObjectDetectionBackend;
use crate::tracker::{IouTracker, ObjectTrack, TrackingOptions};

/// Data type for object tracking analyzer.
pub struct ObjectTrackingAnalyzer<B> {
    name: String,
    backend: B,
    tracker: IouTracker,
}

impl<B> ObjectTrackingAnalyzer<B> {
    /// Creates a new value.
    pub fn new(name: impl Into<String>, backend: B, options: TrackingOptions) -> Result<Self> {
        Ok(Self {
            name: name.into(),
            backend,
            tracker: IouTracker::new(options)?,
        })
    }

    /// Returns backend.
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// Returns backend mut.
    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    /// Returns tracker.
    pub fn tracker(&self) -> &IouTracker {
        &self.tracker
    }

    /// Returns tracker mut.
    pub fn tracker_mut(&mut self) -> &mut IouTracker {
        &mut self.tracker
    }
}

impl<B: ObjectDetectionBackend> VideoAnalyzer for ObjectTrackingAnalyzer<B> {
    fn name(&self) -> &str {
        &self.name
    }

    fn process_frame(&mut self, frame: &VideoFrame<'_>) -> Result<Vec<Observation>> {
        let detections = self.backend.detect_frame(frame)?;
        let tracks = self.tracker.update(frame.position, detections)?;
        Ok(tracks
            .into_iter()
            .map(|track| observation_for_track(self.name(), track))
            .collect())
    }
}

fn observation_for_track(analyzer: &str, track: ObjectTrack) -> Observation {
    let mut observation = Observation::new(analyzer, track.kind)
        .at_frame(track.last_position)
        .region(track.region)
        .track_id(track.id)
        .attribute("track_age_frames", track.age_frames.to_string())
        .attribute("track_missed_frames", track.missed_frames.to_string())
        .attribute(
            "track_first_frame",
            track.first_position.frame_index.to_string(),
        );
    if let Some(label) = track.label {
        observation = observation.label(label);
    }
    if let Some(score) = track.score {
        observation = observation.score(score);
    }
    for (key, value) in track.attributes {
        observation = observation.attribute(key, value);
    }
    observation
}

#[cfg(test)]
mod tests {
    use super::*;
    use video_analysis_core::{BoundingBox, ObservationKind, OwnedVideoFrame, PixelFormat};

    use crate::detection::TrackedDetection;
    use crate::test_support::position;

    fn frame(frame_index: u64) -> OwnedVideoFrame {
        OwnedVideoFrame {
            position: position(frame_index),
            width: 64,
            height: 64,
            pixel_format: PixelFormat::Rgb24,
            data: vec![0; 64 * 64 * 3],
            stride: 64 * 3,
        }
    }

    #[test]
    fn analyzer_emits_track_observations() {
        struct Backend;

        impl ObjectDetectionBackend for Backend {
            fn detect_frame(&mut self, _frame: &VideoFrame<'_>) -> Result<Vec<TrackedDetection>> {
                Ok(vec![TrackedDetection::new(
                    BoundingBox::new(1, 2, 10, 12).unwrap(),
                )
                .label("person")
                .score(0.9)])
            }
        }

        let mut analyzer =
            ObjectTrackingAnalyzer::new("tracker", Backend, TrackingOptions::default()).unwrap();
        let observations = analyzer.process_frame(&frame(0).as_frame()).unwrap();

        assert_eq!(observations.len(), 1);
        assert_eq!(observations[0].kind, ObservationKind::Object);
        assert_eq!(observations[0].track_id.as_deref(), Some("track-1"));
        assert_eq!(observations[0].label.as_deref(), Some("person"));
    }
}
