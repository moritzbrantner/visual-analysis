//! Runs a recognition backend over video frames and reports matches.

use std::collections::BTreeMap;

use video_analysis_core::{
    BoundingBox, DetectError, FramePosition, Observation, ObservationKind, Result, VideoAnalyzer,
    VideoFrame,
};
use vision_core::{VisualDetectionKind, VisualEmbedding, VisualRegion};

use crate::embedding::Embedding;
use crate::reference_library::{MatchOptions, RecognitionMatch, ReferenceLibrary};
use crate::temporal::{TemporalRecognitionAggregator, TemporalRecognitionOptions};

#[derive(Debug, Clone, PartialEq)]
/// Data type for recognition candidate.
pub struct RecognitionCandidate {
    /// The kind value.
    pub kind: ObservationKind,
    /// The embedding value.
    pub embedding: Embedding,
    /// The region value.
    pub region: Option<BoundingBox>,
    /// The detector label value.
    pub detector_label: Option<String>,
    /// The detection score value.
    pub detection_score: Option<f32>,
    /// The track identifier value.
    pub track_id: Option<String>,
    /// The attributes value.
    pub attributes: BTreeMap<String, String>,
}

impl RecognitionCandidate {
    /// Creates a new value.
    pub fn new(kind: ObservationKind, embedding: impl Into<Vec<f32>>) -> Result<Self> {
        Ok(Self {
            kind,
            embedding: Embedding::new(embedding)?,
            region: None,
            detector_label: None,
            detection_score: None,
            track_id: None,
            attributes: BTreeMap::new(),
        })
    }

    /// Returns region.
    pub fn region(mut self, region: BoundingBox) -> Self {
        self.region = Some(region);
        self
    }

    /// Returns detector label.
    pub fn detector_label(mut self, label: impl Into<String>) -> Self {
        self.detector_label = Some(label.into());
        self
    }

    /// Returns detection score.
    pub fn detection_score(mut self, score: f32) -> Self {
        self.detection_score = Some(score);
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

    /// Converts this recognition candidate into a shared visual embedding.
    pub fn to_visual_embedding(&self) -> Result<VisualEmbedding> {
        let mut visual = VisualEmbedding::new(self.embedding.values().to_vec())
            .map_err(vision_error)?
            .kind(visual_kind_from_observation(&self.kind))
            .map_err(vision_error)?;
        if let Some(region) = self.region {
            visual = visual
                .region(VisualRegion::from(region))
                .map_err(vision_error)?;
        }
        if let Some(track_id) = &self.track_id {
            visual = visual
                .source_detection_id(track_id.clone())
                .map_err(vision_error)?;
        }
        visual.attributes = self.attributes.clone();
        Ok(visual)
    }
}

impl TryFrom<RecognitionCandidate> for VisualEmbedding {
    type Error = DetectError;

    fn try_from(value: RecognitionCandidate) -> std::result::Result<Self, Self::Error> {
        value.to_visual_embedding()
    }
}

impl TryFrom<&RecognitionCandidate> for VisualEmbedding {
    type Error = DetectError;

    fn try_from(value: &RecognitionCandidate) -> std::result::Result<Self, Self::Error> {
        value.to_visual_embedding()
    }
}

/// Trait for recognition backend implementations.
pub trait RecognitionBackend {
    /// Returns process frame.
    fn process_frame(&mut self, frame: &VideoFrame<'_>) -> Result<Vec<RecognitionCandidate>>;
}

/// Data type for recognition video analyzer.
pub struct RecognitionVideoAnalyzer<B> {
    name: String,
    backend: B,
    library: ReferenceLibrary,
    match_options: MatchOptions,
    temporal_options: TemporalRecognitionOptions,
    aggregator: TemporalRecognitionAggregator,
}

impl<B> RecognitionVideoAnalyzer<B> {
    /// Creates a new value.
    pub fn new(name: impl Into<String>, backend: B, library: ReferenceLibrary) -> Self {
        Self {
            name: name.into(),
            backend,
            library,
            match_options: MatchOptions::default(),
            temporal_options: TemporalRecognitionOptions::immediate(),
            aggregator: TemporalRecognitionAggregator::new(TemporalRecognitionOptions::immediate()),
        }
    }

    /// Returns match options.
    pub fn match_options(mut self, value: MatchOptions) -> Self {
        self.match_options = value;
        self
    }

    /// Returns temporal options.
    pub fn temporal_options(mut self, value: TemporalRecognitionOptions) -> Self {
        self.temporal_options = value;
        self.aggregator = TemporalRecognitionAggregator::new(value);
        self
    }

    /// Returns backend.
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// Returns backend mut.
    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    /// Returns library.
    pub fn library(&self) -> &ReferenceLibrary {
        &self.library
    }
}

impl<B: RecognitionBackend> VideoAnalyzer for RecognitionVideoAnalyzer<B> {
    fn name(&self) -> &str {
        &self.name
    }

    fn process_frame(&mut self, frame: &VideoFrame<'_>) -> Result<Vec<Observation>> {
        let candidates = self.backend.process_frame(frame)?;
        let mut observations = Vec::new();
        let analyzer_name = self.name.clone();
        self.aggregator.prune(frame.position);

        for (candidate_index, candidate) in candidates.into_iter().enumerate() {
            let matches = self.library.search(
                &candidate.embedding,
                Some(&candidate.kind),
                &self.match_options,
            )?;
            if self.temporal_options.min_hits <= 1 {
                observations.extend(matches.into_iter().map(|recognition_match| {
                    observation_for_match(
                        &analyzer_name,
                        frame.position,
                        &candidate,
                        recognition_match,
                    )
                }));
                continue;
            }
            for recognition_match in matches {
                if let Some(observation) = self.aggregator.accept(
                    &analyzer_name,
                    frame.position,
                    candidate_index,
                    &candidate,
                    recognition_match,
                ) {
                    observations.push(observation);
                }
            }
        }

        Ok(observations)
    }
}

pub(crate) fn visual_kind_from_observation(kind: &ObservationKind) -> VisualDetectionKind {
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

pub(crate) fn vision_error(error: vision_core::VisionError) -> DetectError {
    DetectError::InvalidArgument(error.to_string())
}

pub(crate) fn observation_for_match(
    analyzer: &str,
    position: FramePosition,
    candidate: &RecognitionCandidate,
    recognition_match: RecognitionMatch,
) -> Observation {
    let mut observation = Observation::new(analyzer, recognition_match.kind)
        .at_frame(position)
        .label(recognition_match.label)
        .score(recognition_match.score)
        .attribute("reference_id", recognition_match.reference_id);
    if let Some(region) = candidate.region {
        observation = observation.region(region);
    }
    if let Some(track_id) = &candidate.track_id {
        observation = observation.track_id(track_id.clone());
    }
    if let Some(label) = &candidate.detector_label {
        observation = observation.attribute("detector_label", label.clone());
    }
    if let Some(score) = candidate.detection_score {
        observation = observation.attribute("detection_score", score.to_string());
    }
    for (key, value) in &candidate.attributes {
        observation = observation.attribute(key.clone(), value.clone());
    }
    for (key, value) in recognition_match.attributes {
        observation = observation.attribute(format!("reference.{key}"), value);
    }
    observation
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_rational::Rational64;
    use video_analysis_core::{OwnedVideoFrame, PixelFormat};

    use crate::test_support::library;

    fn position(frame_index: u64) -> FramePosition {
        FramePosition::from_frame_index(frame_index, Rational64::new(30, 1))
    }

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
    fn analyzer_emits_recognized_observation() {
        struct StaticBackend;

        impl RecognitionBackend for StaticBackend {
            fn process_frame(
                &mut self,
                _frame: &VideoFrame<'_>,
            ) -> Result<Vec<RecognitionCandidate>> {
                Ok(vec![RecognitionCandidate::new(
                    ObservationKind::Face,
                    [1.0, 0.0],
                )?
                .region(BoundingBox::new(1, 2, 10, 12)?)
                .track_id("face-1")
                .detector_label("face")
                .detection_score(0.9)])
            }
        }

        let frame = frame(0);
        let mut analyzer = RecognitionVideoAnalyzer::new("identity", StaticBackend, library());
        let observations = analyzer.process_frame(&frame.as_frame()).unwrap();

        assert_eq!(observations.len(), 1);
        assert_eq!(observations[0].label.as_deref(), Some("Albert Einstein"));
        assert_eq!(observations[0].kind, ObservationKind::Face);
        assert_eq!(observations[0].track_id.as_deref(), Some("face-1"));
        assert_eq!(
            observations[0]
                .attributes
                .get("reference_id")
                .map(String::as_str),
            Some("einstein")
        );
    }

    #[test]
    fn temporal_analyzer_waits_for_minimum_hits() {
        struct StaticBackend;

        impl RecognitionBackend for StaticBackend {
            fn process_frame(
                &mut self,
                _frame: &VideoFrame<'_>,
            ) -> Result<Vec<RecognitionCandidate>> {
                Ok(vec![RecognitionCandidate::new(
                    ObservationKind::Face,
                    [1.0, 0.0],
                )?
                .track_id("face-1")])
            }
        }

        let mut analyzer = RecognitionVideoAnalyzer::new("identity", StaticBackend, library())
            .temporal_options(TemporalRecognitionOptions::track_window(2, 5, 0.8).unwrap());

        let first = analyzer.process_frame(&frame(0).as_frame()).unwrap();
        let second = analyzer.process_frame(&frame(1).as_frame()).unwrap();
        let third = analyzer.process_frame(&frame(2).as_frame()).unwrap();

        assert!(first.is_empty());
        assert_eq!(second.len(), 1);
        assert!(third.is_empty());
        assert_eq!(
            second[0]
                .attributes
                .get("temporal_hits")
                .map(String::as_str),
            Some("2")
        );
    }
}
