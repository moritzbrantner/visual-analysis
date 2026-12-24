//! Runs detectors and analyzers frame by frame on a live source.

use media_core::{DetectError, Result};

use crate::analysis_result::{
    RealtimeVideoAnalysisResult, RealtimeVideoFrameAnalysis, SceneAnalysis,
};
use crate::frame::{OwnedVideoFrame, VideoFrame};
use crate::observation::Observation;
use crate::scene::{Cut, Scene, SceneDetector};
use crate::scene_pipeline::{CropRegion, ScenePipeline, ScenePipelineBuilder};
use crate::timecode::FramePosition;
use crate::video_analysis_pipeline::{
    VideoAnalysisPipeline, VideoAnalysisPipelineState, VideoAnalyzer,
};

/// Data type for realtime video pipeline.
pub struct RealtimeVideoPipeline {
    scene_pipeline: ScenePipeline,
    video_pipeline: Option<VideoAnalysisPipeline>,
    state: RealtimeVideoPipelineState,
}

#[derive(Debug, Default, Clone)]
struct RealtimeVideoPipelineState {
    observations: Vec<Observation>,
    completed_scenes: Vec<SceneAnalysis>,
    open_scene_observations: Vec<Observation>,
    active_scene_start: Option<FramePosition>,
    active_scene_index: u64,
    first_position: Option<FramePosition>,
    last_position: Option<FramePosition>,
    frames_processed: u64,
    finished: bool,
}

impl RealtimeVideoPipeline {
    /// Returns builder.
    pub fn builder() -> RealtimeVideoPipelineBuilder {
        RealtimeVideoPipelineBuilder::default()
    }

    /// Creates a new value.
    pub fn new(
        scene_pipeline: ScenePipeline,
        video_pipeline: Option<VideoAnalysisPipeline>,
    ) -> Self {
        Self {
            scene_pipeline,
            video_pipeline,
            state: RealtimeVideoPipelineState::default(),
        }
    }

    /// Returns process frame.
    pub fn process_frame(&mut self, frame: OwnedVideoFrame) -> Result<RealtimeVideoFrameAnalysis> {
        self.process_frame_ref(&frame.as_frame())
    }

    /// Returns process frame ref.
    pub fn process_frame_ref(
        &mut self,
        frame: &VideoFrame<'_>,
    ) -> Result<RealtimeVideoFrameAnalysis> {
        if self.state.finished {
            return Err(DetectError::InvalidArgument(
                "cannot process video frames after finish_analysis; call reset first".to_string(),
            ));
        }

        self.state.first_position.get_or_insert(frame.position);
        self.state.last_position = Some(frame.position);
        self.state.active_scene_start.get_or_insert(frame.position);

        let scene = self.scene_pipeline.process_frame_ref(frame)?;
        let completed_scenes = self.close_scenes(&scene.cuts);
        let mut observations = if let Some(pipeline) = &mut self.video_pipeline {
            pipeline.process_frame_ref(frame)?.observations
        } else {
            Vec::new()
        };
        self.annotate_observations(&mut observations, frame.position);
        self.state
            .open_scene_observations
            .extend(observations.iter().cloned());
        self.state.observations.extend(observations.iter().cloned());
        self.state.frames_processed += 1;

        Ok(RealtimeVideoFrameAnalysis {
            position: frame.position,
            scene,
            observations,
            completed_scenes,
            frames_processed: self.state.frames_processed,
        })
    }

    /// Returns finish analysis.
    pub fn finish_analysis(&mut self) -> Result<RealtimeVideoAnalysisResult> {
        let detection = self.scene_pipeline.finish_detection()?;
        if !self.state.finished {
            let pending_cuts = detection
                .cuts
                .iter()
                .filter(|cut| {
                    self.state
                        .active_scene_start
                        .map(|start| cut.position.frame_index > start.frame_index)
                        .unwrap_or(false)
                })
                .cloned()
                .collect::<Vec<_>>();
            self.close_scenes(&pending_cuts);

            if let Some(pipeline) = &mut self.video_pipeline {
                let already_observed = self.state.observations.len();
                let result = pipeline.finish_analysis()?;
                let mut final_observations = result
                    .observations
                    .into_iter()
                    .skip(already_observed)
                    .collect::<Vec<_>>();
                self.annotate_observations_without_frame(&mut final_observations);
                self.state
                    .open_scene_observations
                    .extend(final_observations.iter().cloned());
                self.state
                    .observations
                    .extend(final_observations.iter().cloned());
            }
            self.state.finished = true;
        }

        let scenes = self.scene_analyses_for(&detection.scenes);
        Ok(RealtimeVideoAnalysisResult {
            detection,
            observations: self.state.observations.clone(),
            scenes,
            frames_processed: self.state.frames_processed,
        })
    }

    /// Returns reset.
    pub fn reset(&mut self) {
        self.scene_pipeline.reset();
        if let Some(pipeline) = &mut self.video_pipeline {
            pipeline.reset();
        }
        self.state = RealtimeVideoPipelineState::default();
    }

    /// Returns observations.
    pub fn observations(&self) -> &[Observation] {
        &self.state.observations
    }

    /// Returns completed scenes.
    pub fn completed_scenes(&self) -> &[SceneAnalysis] {
        &self.state.completed_scenes
    }

    /// Returns frames processed.
    pub fn frames_processed(&self) -> u64 {
        self.state.frames_processed
    }

    fn close_scenes(&mut self, cuts: &[Cut]) -> Vec<SceneAnalysis> {
        let mut completed = Vec::new();
        for cut in cuts {
            let Some(start) = self.state.active_scene_start else {
                continue;
            };
            if cut.position.frame_index <= start.frame_index {
                continue;
            }
            let scene = Scene {
                start,
                end: cut.position,
            };
            let observations = std::mem::take(&mut self.state.open_scene_observations);
            let analysis = SceneAnalysis {
                scene_index: self.state.active_scene_index,
                scene,
                observations,
            };
            self.state.completed_scenes.push(analysis.clone());
            completed.push(analysis);
            self.state.active_scene_index += 1;
            self.state.active_scene_start = Some(cut.position);
        }
        completed
    }

    fn annotate_observations(&self, observations: &mut [Observation], position: FramePosition) {
        for observation in observations {
            if observation.timestamp.is_none() {
                observation.timestamp = Some(position.timestamp);
            }
            if observation.frame.is_none() {
                observation.frame = Some(position);
            }
            if observation.scene_index.is_none() {
                observation.scene_index = Some(self.state.active_scene_index);
            }
        }
    }

    fn annotate_observations_without_frame(&self, observations: &mut [Observation]) {
        for observation in observations {
            if observation.scene_index.is_none() {
                observation.scene_index = Some(self.state.active_scene_index);
            }
        }
    }

    fn scene_analyses_for(&self, scenes: &[Scene]) -> Vec<SceneAnalysis> {
        scenes
            .iter()
            .enumerate()
            .map(|(index, scene)| {
                let scene_index = index as u64;
                let observations = self
                    .state
                    .observations
                    .iter()
                    .filter(|observation| observation.scene_index == Some(scene_index))
                    .cloned()
                    .collect();
                SceneAnalysis {
                    scene_index,
                    scene: scene.clone(),
                    observations,
                }
            })
            .collect()
    }
}

#[derive(Default)]
/// Data type for realtime video pipeline builder.
pub struct RealtimeVideoPipelineBuilder {
    scene_pipeline: Option<ScenePipeline>,
    scene_builder: ScenePipelineBuilder,
    video_analyzers: Vec<Box<dyn VideoAnalyzer>>,
}

impl RealtimeVideoPipelineBuilder {
    /// Returns scene pipeline.
    pub fn scene_pipeline(mut self, pipeline: ScenePipeline) -> Self {
        self.scene_pipeline = Some(pipeline);
        self
    }

    /// Returns scene detector.
    pub fn scene_detector<D: SceneDetector + 'static>(mut self, detector: D) -> Self {
        self.scene_builder = self.scene_builder.detector(detector);
        self
    }

    /// Returns video analyzer.
    pub fn video_analyzer<A: VideoAnalyzer + 'static>(mut self, analyzer: A) -> Self {
        self.video_analyzers.push(Box::new(analyzer));
        self
    }

    /// Returns start in scene.
    pub fn start_in_scene(mut self, value: bool) -> Self {
        self.scene_builder = self.scene_builder.start_in_scene(value);
        self
    }

    /// Returns crop.
    pub fn crop(mut self, value: Option<CropRegion>) -> Self {
        self.scene_builder = self.scene_builder.crop(value);
        self
    }

    /// Returns auto downscale min width.
    pub fn auto_downscale_min_width(mut self, value: u32) -> Self {
        self.scene_builder = self.scene_builder.auto_downscale_min_width(value);
        self
    }

    /// Returns build.
    pub fn build(self) -> Result<RealtimeVideoPipeline> {
        let scene_pipeline = match self.scene_pipeline {
            Some(pipeline) => pipeline,
            None => self.scene_builder.build()?,
        };
        let video_pipeline = if self.video_analyzers.is_empty() {
            None
        } else {
            Some(VideoAnalysisPipeline {
                analyzers: self.video_analyzers,
                state: VideoAnalysisPipelineState::default(),
            })
        };
        Ok(RealtimeVideoPipeline::new(scene_pipeline, video_pipeline))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::MetricsSink;
    use crate::observation::ObservationKind;
    use crate::test_support::owned_frame;

    #[test]
    fn realtime_video_pipeline_groups_observations_by_completed_scene() {
        struct CutOnFrame(u64);

        impl SceneDetector for CutOnFrame {
            fn name(&self) -> &'static str {
                "test"
            }

            fn metric_keys(&self) -> &'static [&'static str] {
                &[]
            }

            fn process_frame(
                &mut self,
                frame: &VideoFrame<'_>,
                _metrics: Option<&mut dyn MetricsSink>,
            ) -> Result<Vec<Cut>> {
                Ok((frame.position.frame_index == self.0)
                    .then(|| Cut {
                        position: frame.position,
                        detector: self.name(),
                        score: Some(1.0),
                    })
                    .into_iter()
                    .collect())
            }
        }

        struct ObjectAnalyzer;

        impl VideoAnalyzer for ObjectAnalyzer {
            fn name(&self) -> &str {
                "objects"
            }

            fn process_frame(&mut self, frame: &VideoFrame<'_>) -> Result<Vec<Observation>> {
                Ok(vec![Observation::new(self.name(), ObservationKind::Object)
                    .at_frame(frame.position)
                    .label(format!("frame-{}", frame.position.frame_index))])
            }
        }

        let mut pipeline = RealtimeVideoPipeline::builder()
            .scene_detector(CutOnFrame(2))
            .video_analyzer(ObjectAnalyzer)
            .start_in_scene(true)
            .build()
            .unwrap();

        assert!(pipeline
            .process_frame(owned_frame(0))
            .unwrap()
            .completed_scenes
            .is_empty());
        pipeline.process_frame(owned_frame(1)).unwrap();
        let analysis = pipeline.process_frame(owned_frame(2)).unwrap();

        assert_eq!(analysis.completed_scenes.len(), 1);
        assert_eq!(analysis.completed_scenes[0].scene.start.frame_index, 0);
        assert_eq!(analysis.completed_scenes[0].scene.end.frame_index, 2);
        assert_eq!(analysis.completed_scenes[0].observations.len(), 2);
        assert_eq!(analysis.observations[0].scene_index, Some(1));

        let result = pipeline.finish_analysis().unwrap();
        assert_eq!(result.detection.scenes.len(), 2);
        assert_eq!(result.scenes[0].observations.len(), 2);
        assert_eq!(result.scenes[1].observations.len(), 1);
    }
}
