//! The joints and bones a pose is drawn and measured with.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
/// Data type for skeleton edge.
pub struct SkeletonEdge {
    /// The from value.
    pub from: String,
    /// The to value.
    pub to: String,
    /// Label assigned to this value.
    pub label: Option<String>,
}

impl SkeletonEdge {
    /// Creates a new value.
    pub fn new(from: impl Into<String>, to: impl Into<String>) -> Self {
        Self {
            from: from.into(),
            to: to.into(),
            label: None,
        }
    }

    /// Returns label.
    pub fn label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
/// Data type for skeleton.
pub struct Skeleton {
    /// The keypoints value.
    pub keypoints: Vec<String>,
    /// The edges value.
    pub edges: Vec<SkeletonEdge>,
}

impl Skeleton {
    /// Creates a new value.
    pub fn new(keypoints: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self {
            keypoints: keypoints.into_iter().map(Into::into).collect(),
            edges: Vec::new(),
        }
    }

    /// Returns edge.
    pub fn edge(mut self, from: impl Into<String>, to: impl Into<String>) -> Self {
        self.edges.push(SkeletonEdge::new(from, to));
        self
    }

    /// Returns edge label.
    pub fn edge_label(
        mut self,
        from: impl Into<String>,
        to: impl Into<String>,
        label: impl Into<String>,
    ) -> Self {
        self.edges.push(SkeletonEdge::new(from, to).label(label));
        self
    }

    /// Returns coco 17.
    pub fn coco_17() -> Self {
        Self::new([
            "nose",
            "left_eye",
            "right_eye",
            "left_ear",
            "right_ear",
            "left_shoulder",
            "right_shoulder",
            "left_elbow",
            "right_elbow",
            "left_wrist",
            "right_wrist",
            "left_hip",
            "right_hip",
            "left_knee",
            "right_knee",
            "left_ankle",
            "right_ankle",
        ])
        .edge("left_shoulder", "right_shoulder")
        .edge("left_shoulder", "left_elbow")
        .edge("left_elbow", "left_wrist")
        .edge("right_shoulder", "right_elbow")
        .edge("right_elbow", "right_wrist")
        .edge("left_shoulder", "left_hip")
        .edge("right_shoulder", "right_hip")
        .edge("left_hip", "right_hip")
        .edge("left_hip", "left_knee")
        .edge("left_knee", "left_ankle")
        .edge("right_hip", "right_knee")
        .edge("right_knee", "right_ankle")
    }
}
