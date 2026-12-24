//! Runs scene detectors over a video source.

use media_core::{DetectError, Result};

use crate::analysis_result::{DetectionResult, FrameAnalysis};
use crate::frame::{OwnedVideoFrame, VideoFrame, VideoSource};
use crate::frame_preparation;
use crate::metrics::MetricsStore;
use crate::scene::{scenes_from_cuts, Cut, SceneDetector};
use crate::timecode::FramePosition;

/// Data type for scene pipeline.
pub struct ScenePipeline {
    detectors: Vec<Box<dyn SceneDetector>>,
    start_in_scene: bool,
    crop: Option<CropRegion>,
    auto_downscale_min_width: Option<u32>,
    state: ScenePipelineState,
}

#[derive(Debug, Default, Clone)]
struct ScenePipelineState {
    cuts: Vec<Cut>,
    metrics: MetricsStore,
    first_position: Option<FramePosition>,
    last_position: Option<FramePosition>,
    frames_processed: u64,
    finished: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Data type for crop region.
pub struct CropRegion {
    /// The x0 value.
    pub x0: u32,
    /// The y0 value.
    pub y0: u32,
    /// The x1 value.
    pub x1: u32,
    /// The y1 value.
    pub y1: u32,
}

impl CropRegion {
    /// Creates a new value.
    pub fn new(x0: u32, y0: u32, x1: u32, y1: u32) -> Result<Self> {
        if x0 >= x1 || y0 >= y1 {
            return Err(DetectError::InvalidArgument(
                "crop region must have non-zero width and height".to_string(),
            ));
        }
        Ok(Self { x0, y0, x1, y1 })
    }
}

impl ScenePipeline {
    /// Returns builder.
    pub fn builder() -> ScenePipelineBuilder {
        ScenePipelineBuilder::default()
    }

    /// Returns detect.
    pub fn detect<S: VideoSource>(&mut self, source: &mut S) -> Result<DetectionResult> {
        self.reset();
        while let Some(frame) = source.next_frame()? {
            self.process_frame(frame)?;
        }
        self.finish_detection()
    }

    /// Returns process frame.
    pub fn process_frame(&mut self, frame: OwnedVideoFrame) -> Result<FrameAnalysis> {
        self.process_frame_ref(&frame.as_frame())
    }

    /// Returns process frame ref.
    pub fn process_frame_ref(&mut self, frame: &VideoFrame<'_>) -> Result<FrameAnalysis> {
        if self.state.finished {
            return Err(DetectError::InvalidArgument(
                "cannot process frames after finish_detection; call reset first".to_string(),
            ));
        }
        let prepared = frame_preparation::prepare(frame, self.crop, self.auto_downscale_min_width)?;
        let prepared_view = prepared.as_ref().map(OwnedVideoFrame::as_frame);
        let frame = prepared_view.as_ref().unwrap_or(frame);
        self.state.first_position.get_or_insert(frame.position);
        self.state.last_position = Some(frame.position);

        let mut cuts = Vec::new();
        for detector in &mut self.detectors {
            let mut new_cuts = detector.process_frame(frame, Some(&mut self.state.metrics))?;
            cuts.append(&mut new_cuts);
        }
        let cuts = self.record_cuts(cuts);
        self.state.frames_processed += 1;

        Ok(FrameAnalysis {
            position: frame.position,
            cuts,
            frames_processed: self.state.frames_processed,
        })
    }

    /// Returns finish detection.
    pub fn finish_detection(&mut self) -> Result<DetectionResult> {
        if !self.state.finished {
            if let Some(last) = self.state.last_position {
                let mut cuts = Vec::new();
                for detector in &mut self.detectors {
                    let mut new_cuts = detector.finish(last, Some(&mut self.state.metrics))?;
                    cuts.append(&mut new_cuts);
                }
                self.record_cuts(cuts);
            }
            self.state.finished = true;
        }

        let scenes = if let (Some(start), Some(end)) =
            (self.state.first_position, self.state.last_position)
        {
            scenes_from_cuts(&self.state.cuts, start, end, self.start_in_scene)
        } else {
            Vec::new()
        };

        Ok(DetectionResult {
            scenes,
            cuts: self.state.cuts.clone(),
            metrics: self.state.metrics.clone(),
            frames_processed: self.state.frames_processed,
        })
    }

    /// Returns reset.
    pub fn reset(&mut self) {
        for detector in &mut self.detectors {
            detector.reset();
        }
        self.state = ScenePipelineState::default();
    }

    /// Returns metrics.
    pub fn metrics(&self) -> &MetricsStore {
        &self.state.metrics
    }

    /// Returns cuts.
    pub fn cuts(&self) -> &[Cut] {
        &self.state.cuts
    }

    /// Returns frames processed.
    pub fn frames_processed(&self) -> u64 {
        self.state.frames_processed
    }

    fn record_cuts(&mut self, mut cuts: Vec<Cut>) -> Vec<Cut> {
        cuts.sort_by_key(|cut| cut.position.frame_index);
        cuts.dedup_by_key(|cut| cut.position.frame_index);
        let mut accepted = Vec::new();
        for cut in cuts {
            if self
                .state
                .cuts
                .iter()
                .any(|existing| existing.position.frame_index == cut.position.frame_index)
            {
                continue;
            }
            self.state.cuts.push(cut.clone());
            accepted.push(cut);
        }
        self.state.cuts.sort_by_key(|cut| cut.position.frame_index);
        accepted
    }
}

#[derive(Default)]
/// Data type for scene pipeline builder.
pub struct ScenePipelineBuilder {
    detectors: Vec<Box<dyn SceneDetector>>,
    start_in_scene: bool,
    crop: Option<CropRegion>,
    auto_downscale_min_width: Option<u32>,
}

impl ScenePipelineBuilder {
    /// Returns detector.
    pub fn detector<D: SceneDetector + 'static>(mut self, detector: D) -> Self {
        self.detectors.push(Box::new(detector));
        self
    }

    /// Returns start in scene.
    pub fn start_in_scene(mut self, value: bool) -> Self {
        self.start_in_scene = value;
        self
    }

    /// Returns crop.
    pub fn crop(mut self, value: Option<CropRegion>) -> Self {
        self.crop = value;
        self
    }

    /// Returns auto downscale min width.
    pub fn auto_downscale_min_width(mut self, value: u32) -> Self {
        self.auto_downscale_min_width = Some(value);
        self
    }

    /// Returns build.
    pub fn build(self) -> Result<ScenePipeline> {
        if self.detectors.is_empty() {
            return Err(DetectError::InvalidArgument(
                "at least one detector is required".to_string(),
            ));
        }
        Ok(ScenePipeline {
            detectors: self.detectors,
            start_in_scene: self.start_in_scene,
            crop: self.crop,
            auto_downscale_min_width: self.auto_downscale_min_width,
            state: ScenePipelineState::default(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::MetricsSink;
    use crate::test_support::owned_frame;

    #[test]
    fn pipeline_processes_frames_incrementally() {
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

        let mut pipeline = ScenePipeline::builder()
            .detector(CutOnFrame(1))
            .start_in_scene(true)
            .build()
            .unwrap();

        assert!(pipeline
            .process_frame(owned_frame(0))
            .unwrap()
            .cuts
            .is_empty());
        let analysis = pipeline.process_frame(owned_frame(1)).unwrap();
        assert_eq!(analysis.frames_processed, 2);
        assert_eq!(analysis.cuts[0].position.frame_index, 1);

        let result = pipeline.finish_detection().unwrap();
        assert_eq!(result.frames_processed, 2);
        assert_eq!(result.cuts.len(), 1);
        assert_eq!(result.scenes.len(), 2);
    }

    #[test]
    fn crop_rejects_empty_regions() {
        assert!(CropRegion::new(0, 0, 0, 10).is_err());
    }
}
