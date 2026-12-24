//! Scenes, cuts, the detector trait and the conversion of cuts into scenes.

use media_core::{Result, Timestamp};

use crate::frame::VideoFrame;
use crate::metrics::MetricsSink;
use crate::timecode::FramePosition;

#[derive(Debug, Clone, PartialEq)]
/// Data type for scene.
pub struct Scene {
    /// The start value.
    pub start: FramePosition,
    /// The end value.
    pub end: FramePosition,
}

#[derive(Debug, Clone, PartialEq)]
/// Data type for cut.
pub struct Cut {
    /// The position value.
    pub position: FramePosition,
    /// The detector value.
    pub detector: &'static str,
    /// Score assigned to this value.
    pub score: Option<f32>,
}

/// Trait for scene detector implementations.
pub trait SceneDetector {
    /// Clears all per-source history while preserving detector configuration.
    /// Stateful implementations must override this before pipeline reuse.
    fn reset(&mut self) {}
    /// Returns name.
    fn name(&self) -> &'static str;
    /// Returns metric keys.
    fn metric_keys(&self) -> &'static [&'static str];
    /// Returns event buffer len.
    fn event_buffer_len(&self) -> usize {
        0
    }
    /// Returns process frame.
    fn process_frame(
        &mut self,
        frame: &VideoFrame<'_>,
        metrics: Option<&mut dyn MetricsSink>,
    ) -> Result<Vec<Cut>>;
    /// Returns finish.
    fn finish(
        &mut self,
        _last_position: FramePosition,
        _metrics: Option<&mut dyn MetricsSink>,
    ) -> Result<Vec<Cut>> {
        Ok(Vec::new())
    }
}

/// Returns scenes from cuts.
pub fn scenes_from_cuts(
    cuts: &[Cut],
    start: FramePosition,
    last_frame: FramePosition,
    start_in_scene: bool,
) -> Vec<Scene> {
    scenes_from_cuts_with_end(
        cuts,
        start,
        FramePosition {
            frame_index: last_frame.frame_index + 1,
            timestamp: Timestamp::new(last_frame.timestamp.pts + 1, last_frame.timestamp.timebase),
        },
        start_in_scene,
    )
}

/// Assembles half-open scenes with a caller-supplied *exact* exclusive end.
/// Variable-frame-rate media must not assume a final frame lasts one PTS tick.
pub fn scenes_from_cuts_with_end(
    cuts: &[Cut],
    start: FramePosition,
    end_exclusive: FramePosition,
    start_in_scene: bool,
) -> Vec<Scene> {
    if cuts.is_empty() && !start_in_scene {
        return Vec::new();
    }
    let mut scenes = Vec::new();
    let mut scene_start = start;
    for cut in cuts {
        if cut.position.frame_index <= scene_start.frame_index {
            continue;
        }
        scenes.push(Scene {
            start: scene_start,
            end: cut.position,
        });
        scene_start = cut.position;
    }
    scenes.push(Scene {
        start: scene_start,
        end: end_exclusive,
    });
    scenes
}

#[cfg(test)]
mod tests {
    use super::*;
    use media_core::Timebase;

    use crate::test_support::pos;

    #[test]
    fn scenes_are_empty_without_cuts_unless_start_in_scene() {
        assert!(scenes_from_cuts(&[], pos(0), pos(9), false).is_empty());
        let scenes = scenes_from_cuts(&[], pos(0), pos(9), true);
        assert_eq!(scenes.len(), 1);
        assert_eq!(scenes[0].end.frame_index, 10);
    }

    #[test]
    fn scenes_are_contiguous_from_unique_cuts() {
        let cuts = vec![Cut {
            position: pos(5),
            detector: "test",
            score: None,
        }];
        let scenes = scenes_from_cuts(&cuts, pos(0), pos(9), true);
        assert_eq!(scenes.len(), 2);
        assert_eq!(scenes[0].start.frame_index, 0);
        assert_eq!(scenes[0].end.frame_index, 5);
        assert_eq!(scenes[1].start.frame_index, 5);
        assert_eq!(scenes[1].end.frame_index, 10);
    }

    #[test]
    fn exact_scene_end_uses_last_frame_duration_not_one_pts_tick() {
        let first = FramePosition {
            frame_index: 0,
            timestamp: Timestamp::new(9_000, Timebase::new(1, 90_000)),
        };
        let cut = FramePosition {
            frame_index: 4,
            timestamp: Timestamp::new(18_000, Timebase::new(1, 90_000)),
        };
        let end = FramePosition {
            frame_index: 7,
            timestamp: Timestamp::new(45_000, Timebase::new(1, 90_000)),
        };
        let scenes = scenes_from_cuts_with_end(
            &[Cut {
                position: cut,
                detector: "content",
                score: None,
            }],
            first,
            end,
            true,
        );
        assert_eq!(scenes.len(), 2);
        assert_eq!(scenes[0].end, cut);
        assert_eq!(scenes[1].start, cut);
        assert_eq!(scenes[1].end, end);
    }
}
