//! Runs analyzers over the frames of a recorded video.

use media_core::{DetectError, Result};

use crate::analysis_result::{VideoAnalysisResult, VideoFrameAnalysis};
use crate::frame::{OwnedVideoFrame, VideoFrame};
use crate::observation::Observation;
use crate::timecode::FramePosition;

/// Trait for video analyzer implementations.
pub trait VideoAnalyzer {
    /// Returns name.
    fn name(&self) -> &str;

    /// Returns process frame.
    fn process_frame(&mut self, frame: &VideoFrame<'_>) -> Result<Vec<Observation>>;

    /// Returns finish.
    fn finish(&mut self, _last_position: Option<FramePosition>) -> Result<Vec<Observation>> {
        Ok(Vec::new())
    }
}

#[derive(Debug, Clone, PartialEq)]
/// Data type for sampled video analyzer.
pub struct SampledVideoAnalyzer<A> {
    inner: A,
    every: u64,
}

impl<A> SampledVideoAnalyzer<A> {
    /// Creates a new value.
    pub fn new(inner: A, every: u64) -> Self {
        Self {
            inner,
            every: every.max(1),
        }
    }

    /// Returns inner.
    pub fn inner(&self) -> &A {
        &self.inner
    }

    /// Returns inner mut.
    pub fn inner_mut(&mut self) -> &mut A {
        &mut self.inner
    }

    /// Returns every.
    pub fn every(&self) -> u64 {
        self.every
    }
}

impl<A: VideoAnalyzer> VideoAnalyzer for SampledVideoAnalyzer<A> {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn process_frame(&mut self, frame: &VideoFrame<'_>) -> Result<Vec<Observation>> {
        if frame.position.frame_index.is_multiple_of(self.every) {
            self.inner.process_frame(frame)
        } else {
            Ok(Vec::new())
        }
    }

    fn finish(&mut self, last_position: Option<FramePosition>) -> Result<Vec<Observation>> {
        self.inner.finish(last_position)
    }
}

/// Data type for video analysis pipeline.
pub struct VideoAnalysisPipeline {
    pub(crate) analyzers: Vec<Box<dyn VideoAnalyzer>>,
    pub(crate) state: VideoAnalysisPipelineState,
}

#[derive(Debug, Default, Clone)]
pub(crate) struct VideoAnalysisPipelineState {
    observations: Vec<Observation>,
    last_position: Option<FramePosition>,
    frames_processed: u64,
    finished: bool,
}

impl VideoAnalysisPipeline {
    /// Returns builder.
    pub fn builder() -> VideoAnalysisPipelineBuilder {
        VideoAnalysisPipelineBuilder::default()
    }

    /// Returns process frame.
    pub fn process_frame(&mut self, frame: OwnedVideoFrame) -> Result<VideoFrameAnalysis> {
        self.process_frame_ref(&frame.as_frame())
    }

    /// Returns process frame ref.
    pub fn process_frame_ref(&mut self, frame: &VideoFrame<'_>) -> Result<VideoFrameAnalysis> {
        if self.state.finished {
            return Err(DetectError::InvalidArgument(
                "cannot process video frames after finish_analysis; call reset first".to_string(),
            ));
        }
        self.state.last_position = Some(frame.position);

        let mut observations = Vec::new();
        for analyzer in &mut self.analyzers {
            let mut new_observations = analyzer.process_frame(frame)?;
            for observation in &mut new_observations {
                if observation.timestamp.is_none() {
                    observation.timestamp = Some(frame.position.timestamp);
                }
                if observation.frame.is_none() {
                    observation.frame = Some(frame.position);
                }
            }
            observations.append(&mut new_observations);
        }
        self.state.observations.extend(observations.iter().cloned());
        self.state.frames_processed += 1;

        Ok(VideoFrameAnalysis {
            position: frame.position,
            observations,
            frames_processed: self.state.frames_processed,
        })
    }

    /// Returns finish analysis.
    pub fn finish_analysis(&mut self) -> Result<VideoAnalysisResult> {
        if !self.state.finished {
            let mut observations = Vec::new();
            for analyzer in &mut self.analyzers {
                let mut new_observations = analyzer.finish(self.state.last_position)?;
                observations.append(&mut new_observations);
            }
            self.state.observations.extend(observations);
            self.state.finished = true;
        }
        Ok(VideoAnalysisResult {
            observations: self.state.observations.clone(),
            frames_processed: self.state.frames_processed,
        })
    }

    /// Returns reset.
    pub fn reset(&mut self) {
        self.state = VideoAnalysisPipelineState::default();
    }

    /// Returns observations.
    pub fn observations(&self) -> &[Observation] {
        &self.state.observations
    }

    /// Returns frames processed.
    pub fn frames_processed(&self) -> u64 {
        self.state.frames_processed
    }
}

#[derive(Default)]
/// Data type for video analysis pipeline builder.
pub struct VideoAnalysisPipelineBuilder {
    analyzers: Vec<Box<dyn VideoAnalyzer>>,
}

impl VideoAnalysisPipelineBuilder {
    /// Returns analyzer.
    pub fn analyzer<A: VideoAnalyzer + 'static>(mut self, analyzer: A) -> Self {
        self.analyzers.push(Box::new(analyzer));
        self
    }

    /// Returns build.
    pub fn build(self) -> Result<VideoAnalysisPipeline> {
        if self.analyzers.is_empty() {
            return Err(DetectError::InvalidArgument(
                "at least one video analyzer is required".to_string(),
            ));
        }
        Ok(VideoAnalysisPipeline {
            analyzers: self.analyzers,
            state: VideoAnalysisPipelineState::default(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use audio_contracts::{AudioAnalyzer, AudioBuffer, AudioFrame, AudioPipeline, OwnedAudioFrame};
    use media_core::{AnalysisEvent, Timebase, Timestamp};

    use crate::observation::ObservationKind;
    use crate::test_support::owned_frame;

    #[test]
    fn video_pipeline_emits_frame_observations() {
        struct OcrAnalyzer;

        impl VideoAnalyzer for OcrAnalyzer {
            fn name(&self) -> &str {
                "ocr"
            }

            fn process_frame(&mut self, frame: &VideoFrame<'_>) -> Result<Vec<Observation>> {
                Ok(vec![Observation::new(self.name(), ObservationKind::Text)
                    .at_frame(frame.position)
                    .text("EXIT")
                    .score(0.9)])
            }
        }

        let mut pipeline = VideoAnalysisPipeline::builder()
            .analyzer(OcrAnalyzer)
            .build()
            .unwrap();

        let analysis = pipeline.process_frame(owned_frame(3)).unwrap();
        assert_eq!(analysis.frames_processed, 1);
        assert_eq!(analysis.observations[0].text.as_deref(), Some("EXIT"));
        assert_eq!(
            analysis.observations[0].to_text_segment(0).unwrap().text,
            "EXIT"
        );
        let source_timestamp = analysis.observations[0].timestamp.unwrap();
        let text_timestamp = analysis.observations[0]
            .to_text_segment(0)
            .unwrap()
            .timestamp
            .unwrap();
        assert_eq!(text_timestamp.pts, source_timestamp.pts);
        assert_eq!(text_timestamp.timebase.num, source_timestamp.timebase.num);
        assert_eq!(text_timestamp.timebase.den, source_timestamp.timebase.den);
        assert_eq!(pipeline.finish_analysis().unwrap().observations.len(), 1);
    }

    #[test]
    fn sampled_video_analyzer_skips_unsampled_frames() {
        struct CountingVideoAnalyzer {
            frames: Vec<u64>,
        }

        impl VideoAnalyzer for CountingVideoAnalyzer {
            fn name(&self) -> &str {
                "counting"
            }

            fn process_frame(&mut self, frame: &VideoFrame<'_>) -> Result<Vec<Observation>> {
                self.frames.push(frame.position.frame_index);
                Ok(Vec::new())
            }
        }

        let mut analyzer =
            SampledVideoAnalyzer::new(CountingVideoAnalyzer { frames: Vec::new() }, 3);
        for index in 0..7 {
            analyzer
                .process_frame(&owned_frame(index).as_frame())
                .unwrap();
        }

        assert_eq!(analyzer.inner().frames, vec![0, 3, 6]);
    }

    #[test]
    fn audio_pipeline_processes_frames_incrementally() {
        struct LoudnessAnalyzer;

        impl AudioAnalyzer for LoudnessAnalyzer {
            fn name(&self) -> &str {
                "loudness"
            }

            fn process_frame(&mut self, frame: &AudioFrame<'_>) -> Result<Vec<AnalysisEvent>> {
                let AudioBuffer::F32(samples) = frame.data else {
                    return Ok(Vec::new());
                };
                let mean = samples.iter().map(|sample| sample.abs()).sum::<f32>()
                    / samples.len().max(1) as f32;
                Ok((mean > 0.5)
                    .then(|| {
                        AnalysisEvent::new(self.name(), "loud")
                            .at_timestamp(frame.timestamp)
                            .score(mean)
                    })
                    .into_iter()
                    .collect())
            }
        }

        let mut pipeline = AudioPipeline::builder()
            .analyzer(LoudnessAnalyzer)
            .build()
            .unwrap();
        let frame = OwnedAudioFrame::new(
            Timestamp::new(0, Timebase::new(1, 48_000)),
            48_000,
            1,
            AudioBuffer::F32(vec![1.0, 0.5]),
        )
        .unwrap();

        let analysis = pipeline.process_frame(frame).unwrap();
        assert_eq!(analysis.frames_processed, 1);
        assert_eq!(analysis.events[0].label, "loud");
        assert_eq!(pipeline.finish_analysis().unwrap().events.len(), 1);
    }
}
