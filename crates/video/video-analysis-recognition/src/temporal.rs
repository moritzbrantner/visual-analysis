//! Joins recognition matches of neighboring frames into identity events.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use video_analysis_core::{DetectError, FramePosition, Observation, Result};

use crate::recognition_analyzer::{observation_for_match, RecognitionCandidate};
use crate::reference_library::RecognitionMatch;

#[derive(Debug, Clone, Copy, PartialEq)]
/// Data type for temporal recognition options.
pub struct TemporalRecognitionOptions {
    /// The min hits value.
    pub min_hits: usize,
    /// The max gap frames value.
    pub max_gap_frames: u64,
    /// The min average score value.
    pub min_average_score: f32,
}

impl TemporalRecognitionOptions {
    /// Returns immediate.
    pub fn immediate() -> Self {
        Self {
            min_hits: 1,
            max_gap_frames: 0,
            min_average_score: 0.0,
        }
    }

    /// Returns track window.
    pub fn track_window(
        min_hits: usize,
        max_gap_frames: u64,
        min_average_score: f32,
    ) -> Result<Self> {
        let options = Self {
            min_hits,
            max_gap_frames,
            min_average_score,
        };
        options.validate()?;
        Ok(options)
    }

    fn validate(&self) -> Result<()> {
        if self.min_hits == 0 {
            return Err(DetectError::InvalidArgument(
                "temporal recognition min_hits must be greater than zero".to_string(),
            ));
        }
        if !self.min_average_score.is_finite() || !(-1.0..=1.0).contains(&self.min_average_score) {
            return Err(DetectError::InvalidArgument(
                "temporal recognition minimum average score must be finite and between -1.0 and 1.0"
                    .to_string(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
/// Data type for temporal recognition aggregator.
pub struct TemporalRecognitionAggregator {
    options: TemporalRecognitionOptions,
    tracks: BTreeMap<String, TrackState>,
}

impl TemporalRecognitionAggregator {
    /// Creates a new value.
    pub fn new(options: TemporalRecognitionOptions) -> Self {
        Self {
            options,
            tracks: BTreeMap::new(),
        }
    }

    /// Returns accept.
    pub fn accept(
        &mut self,
        analyzer: &str,
        position: FramePosition,
        candidate_index: usize,
        candidate: &RecognitionCandidate,
        recognition_match: RecognitionMatch,
    ) -> Option<Observation> {
        let key = track_key(position, candidate_index, candidate);
        let state = self.tracks.entry(key).or_default();
        state.last_frame = position.frame_index;
        state.evidence.push_back(TrackEvidence {
            position,
            candidate: candidate.clone(),
            recognition_match,
        });

        let latest = state.evidence.back()?;
        let reference_id = latest.recognition_match.reference_id.clone();
        if state.emitted_reference_ids.contains(&reference_id) {
            return None;
        }

        let mut hits = 0usize;
        let mut score_sum = 0.0f32;
        let mut latest_matching = None;
        for evidence in state.evidence.iter().rev() {
            if evidence.recognition_match.reference_id == reference_id {
                hits += 1;
                score_sum += evidence.recognition_match.score;
                latest_matching = Some(evidence);
            }
        }

        if hits < self.options.min_hits {
            return None;
        }
        let average = score_sum / hits as f32;
        if average < self.options.min_average_score {
            return None;
        }

        state.emitted_reference_ids.insert(reference_id);
        latest_matching.map(|evidence| {
            let mut observation = observation_for_match(
                analyzer,
                evidence.position,
                &evidence.candidate,
                evidence.recognition_match.clone(),
            );
            observation.score = Some(average);
            observation = observation
                .attribute("temporal_hits", hits.to_string())
                .attribute("temporal_average_score", average.to_string());
            observation
        })
    }

    /// Returns prune.
    pub fn prune(&mut self, position: FramePosition) {
        let max_gap = self.options.max_gap_frames;
        self.tracks
            .retain(|_, state| position.frame_index.saturating_sub(state.last_frame) <= max_gap);
    }

    /// Returns reset.
    pub fn reset(&mut self) {
        self.tracks.clear();
    }
}

#[derive(Debug, Clone, Default)]
struct TrackState {
    last_frame: u64,
    evidence: VecDeque<TrackEvidence>,
    emitted_reference_ids: BTreeSet<String>,
}

#[derive(Debug, Clone)]
struct TrackEvidence {
    position: FramePosition,
    candidate: RecognitionCandidate,
    recognition_match: RecognitionMatch,
}

fn track_key(
    position: FramePosition,
    candidate_index: usize,
    candidate: &RecognitionCandidate,
) -> String {
    if let Some(track_id) = &candidate.track_id {
        return format!("track:{track_id}");
    }
    if let Some(region) = candidate.region {
        return format!(
            "region:{:?}:{}:{}:{}:{}",
            candidate.kind,
            region.x / 16,
            region.y / 16,
            region.width / 16,
            region.height / 16
        );
    }
    format!("frame:{}:{candidate_index}", position.frame_index)
}
