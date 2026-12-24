//! Incremental content detector over the canonical `scenedetect-core` scoring.

use std::collections::BTreeSet;

use media_core::{DetectError, Result, Timestamp};

use crate::frame::VideoFrame;
use crate::metrics::MetricsSink;
use crate::scene::{Cut, SceneDetector};
use crate::timecode::FramePosition;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Variants describing flash filter mode.
pub enum FlashFilterMode {
    /// The merge variant.
    Merge,
    /// The suppress variant.
    Suppress,
}

#[derive(Debug, Clone, Copy)]
/// Compatibility weights converted explicitly into the canonical scene contract.
pub struct ContentWeights {
    /// Hue contribution.
    pub delta_hue: f32,
    /// Saturation contribution.
    pub delta_sat: f32,
    /// Luminance contribution.
    pub delta_lum: f32,
    /// Edge contribution.
    pub delta_edges: f32,
}

impl Default for ContentWeights {
    fn default() -> Self {
        Self {
            delta_hue: 1.0,
            delta_sat: 1.0,
            delta_lum: 1.0,
            delta_edges: 0.0,
        }
    }
}

impl ContentWeights {
    /// Compatibility preset for luminance-only scoring.
    pub const LUMA_ONLY: Self = Self {
        delta_hue: 0.0,
        delta_sat: 0.0,
        delta_lum: 1.0,
        delta_edges: 0.0,
    };

    fn canonical(self) -> scenedetect_core::ContentWeights {
        scenedetect_core::ContentWeights {
            hue: self.delta_hue as f64,
            saturation: self.delta_sat as f64,
            luminance: self.delta_lum as f64,
            edges: self.delta_edges as f64,
        }
    }
}

#[derive(Debug, Clone)]
/// Compatibility adapter backed by the canonical `scenedetect-core` detector.
pub struct ContentDetector {
    threshold: f32,
    weights: ContentWeights,
    luma_only: bool,
    min_scene_len: u64,
    filter_mode: FlashFilterMode,
    frames: Vec<scenedetect_core::Frame>,
    emitted: BTreeSet<u64>,
}

impl Default for ContentDetector {
    fn default() -> Self {
        Self::new(27.0, 15)
    }
}

impl ContentDetector {
    /// Metric keys retained by the visual compatibility surface.
    pub const METRIC_KEYS: &'static [&'static str] = &[
        "content_val",
        "delta_hue",
        "delta_sat",
        "delta_lum",
        "delta_edges",
    ];

    /// Creates a canonical-detector compatibility adapter.
    pub fn new(threshold: f32, min_scene_len: u64) -> Self {
        Self {
            threshold,
            weights: ContentWeights::default(),
            luma_only: false,
            min_scene_len,
            filter_mode: FlashFilterMode::Merge,
            frames: Vec::new(),
            emitted: BTreeSet::new(),
        }
    }

    /// Sets compatibility weights before conversion to canonical weights.
    pub fn with_weights(mut self, weights: ContentWeights) -> Self {
        self.weights = weights;
        self
    }

    /// Selects canonical luminance-only scoring.
    pub fn luma_only(mut self, value: bool) -> Self {
        self.luma_only = value;
        self
    }

    /// Retains the legacy validation seam; kernel policy belongs to the canonical owner.
    pub fn kernel_size(self, value: Option<usize>) -> Result<Self> {
        if let Some(size) = value {
            if size < 3 || size % 2 == 0 {
                return Err(DetectError::InvalidArgument(
                    "kernel_size must be an odd integer >= 3".to_string(),
                ));
            }
        }
        Ok(self)
    }

    /// Maps the visual flash-filter choice to canonical minimum-length policy.
    pub fn filter_mode(mut self, mode: FlashFilterMode, min_scene_len: u64) -> Self {
        self.filter_mode = mode;
        self.min_scene_len = min_scene_len;
        self
    }

    fn canonical_config(&self) -> scenedetect_core::DetectorConfig {
        scenedetect_core::DetectorConfig::Content(scenedetect_core::ContentDetectorConfig {
            threshold: self.threshold as f64,
            weights: self.weights.canonical(),
            luma_only: self.luma_only,
        })
    }

    fn canonical_options(&self) -> scenedetect_core::DetectionOptions {
        scenedetect_core::DetectionOptions {
            min_scene_len: self.min_scene_len,
            min_scene_len_policy: match self.filter_mode {
                FlashFilterMode::Merge => scenedetect_core::MinSceneLenPolicy::MergeLast,
                FlashFilterMode::Suppress => scenedetect_core::MinSceneLenPolicy::Suppress,
            },
        }
    }
}

impl SceneDetector for ContentDetector {
    fn reset(&mut self) {
        self.frames.clear();
        self.emitted.clear();
    }

    fn name(&self) -> &'static str {
        "content"
    }

    fn metric_keys(&self) -> &'static [&'static str] {
        Self::METRIC_KEYS
    }

    fn process_frame(
        &mut self,
        frame: &VideoFrame<'_>,
        mut metrics: Option<&mut dyn MetricsSink>,
    ) -> Result<Vec<Cut>> {
        let rgb = (0..frame.height)
            .flat_map(|y| (0..frame.width).flat_map(move |x| frame.pixel_rgb(x, y)))
            .collect();
        self.frames.push(scenedetect_core::Frame {
            index: scenedetect_core::FrameIndex(frame.position.frame_index),
            width: frame.width,
            height: frame.height,
            rgb,
        });
        let timebase = frame.position.timestamp.timebase;
        let fps = if timebase.num == 0 {
            1.0
        } else {
            timebase.den as f64 / timebase.num as f64
        };
        let detected = scenedetect_core::detect_frames(
            self.canonical_config(),
            scenedetect_core::FrameRate(fps),
            &self.frames,
            self.canonical_options(),
        )
        .map_err(|error| DetectError::Source(error.to_string()))?;
        if let Some(sink) = metrics.as_mut() {
            if let Some(row) = detected.stats.rows.last() {
                for (key, value) in &row.metrics {
                    sink.set_metric(row.frame.0, key, *value);
                }
            }
        }
        let detector = self.name();
        Ok(detected
            .scene_list
            .scenes
            .into_iter()
            .map(|scene| scene.start.0)
            .filter(|start| *start != 0 && self.emitted.insert(*start))
            .map(|frame_index| Cut {
                position: position_like(frame.position, frame_index),
                detector,
                score: None,
            })
            .collect())
    }
}

fn position_like(current: FramePosition, frame_index: u64) -> FramePosition {
    let delta = frame_index as i64 - current.frame_index as i64;
    FramePosition {
        frame_index,
        timestamp: Timestamp::new(current.timestamp.pts + delta, current.timestamp.timebase),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use media_core::PixelFormat;

    use crate::frame::OwnedVideoFrame;
    use crate::metrics::MetricsStore;
    use crate::test_support::pos;

    fn content_frame(frame_index: u64, rgb: [u8; 3]) -> OwnedVideoFrame {
        let mut data = Vec::new();
        for _ in 0..16 {
            data.extend_from_slice(&rgb);
        }
        OwnedVideoFrame {
            position: pos(frame_index),
            width: 4,
            height: 4,
            pixel_format: PixelFormat::Rgb24,
            data,
            stride: 12,
        }
    }

    fn content_bgr_frame(frame_index: u64, rgb: [u8; 3]) -> OwnedVideoFrame {
        let mut data = Vec::new();
        for _ in 0..16 {
            data.extend_from_slice(&[rgb[2], rgb[1], rgb[0]]);
        }
        OwnedVideoFrame {
            position: pos(frame_index),
            width: 4,
            height: 4,
            pixel_format: PixelFormat::Bgr24,
            data,
            stride: 12,
        }
    }

    #[test]
    fn content_detector_finds_hard_cut() {
        let mut detector = ContentDetector::new(10.0, 1);
        let mut metrics = MetricsStore::default();
        let first = content_frame(0, [0, 0, 0]);
        let second = content_frame(1, [255, 255, 255]);
        assert!(detector
            .process_frame(&first.as_frame(), Some(&mut metrics))
            .unwrap()
            .is_empty());
        let cuts = detector
            .process_frame(&second.as_frame(), Some(&mut metrics))
            .unwrap();
        assert_eq!(cuts.len(), 1);
        assert!(metrics.get(1, "content_val").unwrap() > 10.0);
    }

    #[test]
    fn content_detector_scores_rgb24_and_bgr24_equivalent_frames_equally() {
        let mut rgb_detector = ContentDetector::new(10.0, 1);
        let mut bgr_detector = ContentDetector::new(10.0, 1);
        let mut rgb_metrics = MetricsStore::default();
        let mut bgr_metrics = MetricsStore::default();
        let rgb_first = content_frame(0, [24, 48, 96]);
        let rgb_second = content_frame(1, [160, 32, 224]);
        let bgr_first = content_bgr_frame(0, [24, 48, 96]);
        let bgr_second = content_bgr_frame(1, [160, 32, 224]);

        rgb_detector
            .process_frame(&rgb_first.as_frame(), Some(&mut rgb_metrics))
            .unwrap();
        rgb_detector
            .process_frame(&rgb_second.as_frame(), Some(&mut rgb_metrics))
            .unwrap();
        bgr_detector
            .process_frame(&bgr_first.as_frame(), Some(&mut bgr_metrics))
            .unwrap();
        bgr_detector
            .process_frame(&bgr_second.as_frame(), Some(&mut bgr_metrics))
            .unwrap();

        for key in ["content_val", "delta_hue", "delta_sat", "delta_lum"] {
            assert_eq!(rgb_metrics.get(1, key), bgr_metrics.get(1, key), "{key}");
        }
    }

    #[test]
    fn content_detector_suppresses_flash() {
        let mut detector = ContentDetector::new(10.0, 3).filter_mode(FlashFilterMode::Suppress, 3);
        let frames = [
            content_frame(0, [0, 0, 0]),
            content_frame(1, [255, 255, 255]),
            content_frame(2, [0, 0, 0]),
        ];
        let mut cuts = Vec::new();
        for frame in frames {
            cuts.extend(detector.process_frame(&frame.as_frame(), None).unwrap());
        }

        assert!(cuts.is_empty());
    }
}
