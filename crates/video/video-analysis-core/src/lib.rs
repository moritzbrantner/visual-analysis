#![doc = include_str!("../README.md")]

mod analysis_result;
mod content_detector;
mod frame;
mod frame_preparation;
mod metrics;
mod observation;
mod realtime_pipeline;
pub mod runtime;
mod scene;
mod scene_pipeline;
pub mod surface;
#[cfg(test)]
mod test_support;
mod timecode;
mod video_analysis_pipeline;

pub use audio_contracts::{
    AudioAnalysis, AudioAnalysisResult, AudioAnalyzer, AudioBuffer, AudioFrame, AudioPipeline,
    AudioPipelineBuilder, OwnedAudioFrame,
};
pub use media_core::{
    AnalysisEvent, AudioSampleFormat, DetectError, PixelFormat, Result, Timebase, Timestamp,
};
pub use text_core::{OwnedTextSegment, TextSegment};

pub use analysis_result::{
    DetectionResult, FrameAnalysis, RealtimeVideoAnalysisResult, RealtimeVideoFrameAnalysis,
    SceneAnalysis, VideoAnalysisResult, VideoFrameAnalysis,
};
pub use content_detector::{ContentDetector, ContentWeights, FlashFilterMode};
pub use frame::{OwnedVideoFrame, VideoFrame, VideoSource};
pub use metrics::{MetricsSink, MetricsStore};
pub use observation::{BoundingBox, Observation, ObservationKind};
pub use realtime_pipeline::{RealtimeVideoPipeline, RealtimeVideoPipelineBuilder};
pub use scene::{scenes_from_cuts, scenes_from_cuts_with_end, Cut, Scene, SceneDetector};
pub use scene_pipeline::{CropRegion, ScenePipeline, ScenePipelineBuilder};
pub use timecode::{FramePosition, FrameTimecode, TimestampedFrameTimecode};
pub use video_analysis_pipeline::{
    SampledVideoAnalyzer, VideoAnalysisPipeline, VideoAnalysisPipelineBuilder, VideoAnalyzer,
};
