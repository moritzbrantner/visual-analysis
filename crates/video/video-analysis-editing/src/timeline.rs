//! Clips, transitions and subtitles of an edit, and their edit decision lists.

use video_analysis_core::{DetectError, Result};

/// Source timeline span in seconds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimeSpan {
    /// Inclusive start in seconds.
    pub start_seconds: f64,
    /// Exclusive end in seconds.
    pub end_seconds: f64,
}

impl TimeSpan {
    /// Creates a validated time span.
    pub fn new(start_seconds: f64, end_seconds: f64) -> Result<Self> {
        let span = Self {
            start_seconds,
            end_seconds,
        };
        span.validate()?;
        Ok(span)
    }

    /// Returns duration seconds.
    pub fn duration_seconds(self) -> f64 {
        self.end_seconds - self.start_seconds
    }

    fn validate(self) -> Result<()> {
        if !self.start_seconds.is_finite()
            || !self.end_seconds.is_finite()
            || self.start_seconds < 0.0
            || self.end_seconds <= self.start_seconds
        {
            return Err(DetectError::InvalidArgument(
                "time span must be finite, non-negative, and have end greater than start"
                    .to_string(),
            ));
        }
        Ok(())
    }
}

/// Timeline clip placement.
#[derive(Debug, Clone, PartialEq)]
pub struct TimelineClip {
    /// Source media identifier.
    pub source_id: String,
    /// Source start in seconds.
    pub source_start_seconds: f64,
    /// Source end in seconds.
    pub source_end_seconds: f64,
    /// Timeline start in seconds.
    pub timeline_start_seconds: f64,
}

impl TimelineClip {
    /// Creates a validated timeline clip.
    pub fn new(
        source_id: impl Into<String>,
        source_start_seconds: f64,
        source_end_seconds: f64,
        timeline_start_seconds: f64,
    ) -> Result<Self> {
        let clip = Self {
            source_id: source_id.into(),
            source_start_seconds,
            source_end_seconds,
            timeline_start_seconds,
        };
        clip.validate()?;
        Ok(clip)
    }

    /// Returns duration seconds.
    pub fn duration_seconds(&self) -> f64 {
        self.source_end_seconds - self.source_start_seconds
    }

    /// Returns timeline end seconds.
    pub fn timeline_end_seconds(&self) -> f64 {
        self.timeline_start_seconds + self.duration_seconds()
    }

    fn validate(&self) -> Result<()> {
        if self.source_id.trim().is_empty() {
            return Err(DetectError::InvalidArgument(
                "timeline clip source_id must not be empty".to_string(),
            ));
        }
        TimeSpan::new(self.source_start_seconds, self.source_end_seconds)?;
        if !self.timeline_start_seconds.is_finite() || self.timeline_start_seconds < 0.0 {
            return Err(DetectError::InvalidArgument(
                "timeline_start_seconds must be finite and non-negative".to_string(),
            ));
        }
        Ok(())
    }
}

/// Timeline transition kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransitionKind {
    /// Hard cut.
    Cut,
    /// Crossfade.
    CrossFade,
}

/// Timeline transition.
#[derive(Debug, Clone, PartialEq)]
pub struct TransitionSpec {
    /// Source clip index.
    pub from_clip: usize,
    /// Destination clip index.
    pub to_clip: usize,
    /// Transition duration in seconds.
    pub duration_seconds: f64,
    /// Transition kind.
    pub kind: TransitionKind,
}

impl TransitionSpec {
    /// Creates a validated transition.
    pub fn new(
        from_clip: usize,
        to_clip: usize,
        duration_seconds: f64,
        kind: TransitionKind,
    ) -> Result<Self> {
        let transition = Self {
            from_clip,
            to_clip,
            duration_seconds,
            kind,
        };
        transition.validate_for_clip_count(usize::MAX)?;
        Ok(transition)
    }

    fn validate_for_clip_count(&self, clip_count: usize) -> Result<()> {
        if self.from_clip == self.to_clip
            || self.from_clip >= clip_count
            || self.to_clip >= clip_count
        {
            return Err(DetectError::InvalidArgument(
                "transition clip indexes must refer to two different clips".to_string(),
            ));
        }
        if !self.duration_seconds.is_finite() || self.duration_seconds < 0.0 {
            return Err(DetectError::InvalidArgument(
                "transition duration must be finite and non-negative".to_string(),
            ));
        }
        if matches!(self.kind, TransitionKind::CrossFade) && self.duration_seconds == 0.0 {
            return Err(DetectError::InvalidArgument(
                "crossfade transition duration must be greater than zero".to_string(),
            ));
        }
        Ok(())
    }
}

/// Subtitle overlay timed text.
#[derive(Debug, Clone, PartialEq)]
pub struct SubtitleOverlay {
    /// Subtitle start in seconds.
    pub start_seconds: f64,
    /// Subtitle end in seconds.
    pub end_seconds: f64,
    /// Subtitle text.
    pub text: String,
}

impl SubtitleOverlay {
    /// Creates a validated subtitle overlay.
    pub fn new(start_seconds: f64, end_seconds: f64, text: impl Into<String>) -> Result<Self> {
        let subtitle = Self {
            start_seconds,
            end_seconds,
            text: text.into(),
        };
        subtitle.validate()?;
        Ok(subtitle)
    }

    fn validate(&self) -> Result<()> {
        TimeSpan::new(self.start_seconds, self.end_seconds)?;
        if self.text.trim().is_empty() {
            return Err(DetectError::InvalidArgument(
                "subtitle text must not be empty".to_string(),
            ));
        }
        Ok(())
    }
}

/// Deterministic edit decision list.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EditDecisionList {
    /// Timeline clips.
    pub clips: Vec<TimelineClip>,
    /// Timeline transitions.
    pub transitions: Vec<TransitionSpec>,
    /// Subtitle overlays.
    pub subtitles: Vec<SubtitleOverlay>,
}

impl EditDecisionList {
    /// Returns total timeline duration.
    pub fn duration_seconds(&self) -> f64 {
        self.clips
            .iter()
            .map(TimelineClip::timeline_end_seconds)
            .fold(0.0, f64::max)
    }
}

/// Builds a deterministic cut plan from ordered source intervals.
pub fn build_cut_plan(
    source_id: impl Into<String>,
    intervals: &[TimeSpan],
) -> Result<EditDecisionList> {
    let source_id = source_id.into();
    let mut clips = Vec::with_capacity(intervals.len());
    let mut timeline_start = 0.0;
    let mut previous_source_end = 0.0;
    for interval in intervals {
        interval.validate()?;
        if interval.start_seconds < previous_source_end {
            return Err(DetectError::InvalidArgument(
                "cut intervals must be ordered by source time".to_string(),
            ));
        }
        clips.push(TimelineClip::new(
            source_id.clone(),
            interval.start_seconds,
            interval.end_seconds,
            timeline_start,
        )?);
        timeline_start += interval.duration_seconds();
        previous_source_end = interval.end_seconds;
    }
    Ok(EditDecisionList {
        clips,
        transitions: Vec::new(),
        subtitles: Vec::new(),
    })
}

/// Builds a deterministic concat plan from clips and transitions.
pub fn build_concat_plan(
    clips: Vec<TimelineClip>,
    transitions: Vec<TransitionSpec>,
) -> Result<EditDecisionList> {
    validate_clips(&clips)?;
    for transition in &transitions {
        transition.validate_for_clip_count(clips.len())?;
    }
    Ok(EditDecisionList {
        clips,
        transitions,
        subtitles: Vec::new(),
    })
}

/// Builds a deterministic subtitle plan.
pub fn build_subtitle_plan(
    clips: Vec<TimelineClip>,
    subtitles: Vec<SubtitleOverlay>,
) -> Result<EditDecisionList> {
    validate_clips(&clips)?;
    for subtitle in &subtitles {
        subtitle.validate()?;
    }
    Ok(EditDecisionList {
        clips,
        transitions: Vec::new(),
        subtitles,
    })
}

fn validate_clips(clips: &[TimelineClip]) -> Result<()> {
    let mut previous_start = None;
    for clip in clips {
        clip.validate()?;
        if let Some(previous) = previous_start {
            if clip.timeline_start_seconds < previous {
                return Err(DetectError::InvalidArgument(
                    "timeline clips must have monotonic timeline starts".to_string(),
                ));
            }
        }
        previous_start = Some(clip.timeline_start_seconds);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edit_decision_builders_validate_timeline_data() {
        let cut = build_cut_plan(
            "source",
            &[
                TimeSpan::new(0.0, 1.0).unwrap(),
                TimeSpan::new(2.0, 4.0).unwrap(),
            ],
        )
        .unwrap();
        assert_eq!(cut.clips.len(), 2);
        assert_eq!(cut.clips[1].timeline_start_seconds, 1.0);
        assert_eq!(cut.duration_seconds(), 3.0);

        let clips = vec![
            TimelineClip::new("a", 0.0, 1.0, 0.0).unwrap(),
            TimelineClip::new("b", 0.0, 1.0, 1.0).unwrap(),
        ];
        let concat = build_concat_plan(
            clips.clone(),
            vec![TransitionSpec::new(0, 1, 0.25, TransitionKind::CrossFade).unwrap()],
        )
        .unwrap();
        assert_eq!(concat.transitions.len(), 1);

        let subtitles = build_subtitle_plan(
            clips,
            vec![SubtitleOverlay::new(0.0, 1.0, "hello").unwrap()],
        )
        .unwrap();
        assert_eq!(subtitles.subtitles.len(), 1);

        assert!(build_cut_plan(
            "source",
            &[
                TimeSpan::new(2.0, 3.0).unwrap(),
                TimeSpan::new(1.0, 2.0).unwrap(),
            ],
        )
        .is_err());
    }
}
