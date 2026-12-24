//! Joint angles, bone lengths, normalization, interpolation and smoothing of poses.

use std::collections::BTreeMap;

use video_analysis_core::Result;

use crate::geometry::{Point3, Vector3};
use crate::invalid_argument;
use crate::keypoint::{Keypoint, Keypoint3d};
use crate::pose::{Pose3dEstimate, PoseSequence};
use crate::skeleton::Skeleton;

/// Returns joint angle degrees.
pub fn joint_angle_degrees(a: &Keypoint, b: &Keypoint, c: &Keypoint) -> Result<f32> {
    a.validate()?;
    b.validate()?;
    c.validate()?;
    let ab = (a.x - b.x, a.y - b.y);
    let cb = (c.x - b.x, c.y - b.y);
    angle_from_vectors(Vector3::new(ab.0, ab.1, 0.0), Vector3::new(cb.0, cb.1, 0.0))
}

/// Returns joint angle 3d degrees.
pub fn joint_angle_3d_degrees(a: &Keypoint3d, b: &Keypoint3d, c: &Keypoint3d) -> Result<f32> {
    a.validate()?;
    b.validate()?;
    c.validate()?;
    angle_from_vectors(a.position - b.position, c.position - b.position)
}

/// Returns bone lengths.
pub fn bone_lengths(pose: &Pose3dEstimate, skeleton: &Skeleton) -> Result<BTreeMap<String, f32>> {
    pose.validate()?;
    let mut lengths = BTreeMap::new();
    for edge in &skeleton.edges {
        let Some(from) = pose.keypoint(&edge.from) else {
            continue;
        };
        let Some(to) = pose.keypoint(&edge.to) else {
            continue;
        };
        lengths.insert(
            edge.label
                .clone()
                .unwrap_or_else(|| format!("{}-{}", edge.from, edge.to)),
            from.position.distance(to.position),
        );
    }
    Ok(lengths)
}

/// Returns normalize pose3d.
pub fn normalize_pose3d(pose: &Pose3dEstimate, root_name: &str) -> Result<Pose3dEstimate> {
    pose.validate()?;
    let root = pose
        .keypoint(root_name)
        .ok_or_else(|| invalid_argument(format!("pose has no root keypoint `{root_name}`")))?;
    let max_radius = pose
        .keypoints
        .iter()
        .map(|keypoint| keypoint.position.distance(root.position))
        .fold(0.0_f32, f32::max)
        .max(1.0);
    let keypoints = pose
        .keypoints
        .iter()
        .map(|keypoint| {
            let relative = keypoint.position - root.position;
            let mut normalized = keypoint.clone();
            normalized.position = Point3::new(
                relative.x / max_radius,
                relative.y / max_radius,
                relative.z / max_radius,
            );
            normalized
        })
        .collect::<Vec<_>>();
    let mut normalized = Pose3dEstimate::new(keypoints)?;
    normalized.id = pose.id.clone();
    normalized.label = pose.label.clone();
    normalized.score = pose.score;
    normalized.attributes = pose.attributes.clone();
    Ok(normalized)
}

/// Returns interpolate missing joints.
pub fn interpolate_missing_joints(
    pose: &Pose3dEstimate,
    skeleton: &Skeleton,
) -> Result<Pose3dEstimate> {
    pose.validate()?;
    let mut keypoints = pose.keypoints.clone();
    for name in &skeleton.keypoints {
        if keypoints.iter().any(|keypoint| &keypoint.name == name) {
            continue;
        }
        let neighbors = skeleton
            .edges
            .iter()
            .filter_map(|edge| {
                if &edge.from == name {
                    pose.keypoint(&edge.to)
                } else if &edge.to == name {
                    pose.keypoint(&edge.from)
                } else {
                    None
                }
            })
            .collect::<Vec<_>>();
        if neighbors.is_empty() {
            continue;
        }
        let mean = neighbors.iter().fold(Vector3::ZERO, |sum, neighbor| {
            sum + Vector3::new(
                neighbor.position.x,
                neighbor.position.y,
                neighbor.position.z,
            )
        }) / neighbors.len() as f32;
        keypoints.push(Keypoint3d::new(
            name.clone(),
            Point3::new(mean.x, mean.y, mean.z),
        )?);
    }
    let mut interpolated = Pose3dEstimate::new(keypoints)?;
    interpolated.id = pose.id.clone();
    interpolated.label = pose.label.clone();
    interpolated.score = pose.score;
    interpolated.attributes = pose.attributes.clone();
    Ok(interpolated)
}

/// Returns smooth pose sequence.
pub fn smooth_pose_sequence(
    sequence: &PoseSequence<Pose3dEstimate>,
    window_radius: usize,
) -> Result<PoseSequence<Pose3dEstimate>> {
    if sequence.is_empty() {
        return Ok(PoseSequence::new(Vec::<Pose3dEstimate>::new()));
    }
    for pose in &sequence.frames {
        pose.validate()?;
    }
    let mut smoothed = Vec::with_capacity(sequence.frames.len());
    for frame_index in 0..sequence.frames.len() {
        let start = frame_index.saturating_sub(window_radius);
        let end = (frame_index + window_radius + 1).min(sequence.frames.len());
        let window = &sequence.frames[start..end];
        let current = &sequence.frames[frame_index];
        let mut keypoints = Vec::new();
        for keypoint in &current.keypoints {
            let matches = window
                .iter()
                .filter_map(|pose| pose.keypoint(&keypoint.name))
                .collect::<Vec<_>>();
            let mean = matches.iter().fold(Vector3::ZERO, |sum, item| {
                sum + Vector3::new(item.position.x, item.position.y, item.position.z)
            }) / matches.len() as f32;
            let mut smoothed_keypoint = keypoint.clone();
            smoothed_keypoint.position = Point3::new(mean.x, mean.y, mean.z);
            keypoints.push(smoothed_keypoint);
        }
        let mut pose = Pose3dEstimate::new(keypoints)?;
        pose.id = current.id.clone();
        pose.label = current.label.clone();
        pose.score = current.score;
        pose.attributes = current.attributes.clone();
        smoothed.push(pose);
    }
    Ok(PoseSequence::new(smoothed))
}

fn angle_from_vectors(ab: Vector3, cb: Vector3) -> Result<f32> {
    let ab_len = ab.length();
    let cb_len = cb.length();
    if ab_len <= f32::EPSILON || cb_len <= f32::EPSILON {
        return Err(invalid_argument(
            "joint angle requires non-overlapping keypoints",
        ));
    }
    let cosine = (ab.dot(cb) / (ab_len * cb_len)).clamp(-1.0, 1.0);
    Ok(cosine.acos().to_degrees())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn joint_angle_reports_right_angle() {
        let a = Keypoint::new("a", 0.0, 0.0).unwrap();
        let b = Keypoint::new("b", 0.0, 1.0).unwrap();
        let c = Keypoint::new("c", 1.0, 1.0).unwrap();

        let angle = joint_angle_degrees(&a, &b, &c).unwrap();

        assert!((angle - 90.0).abs() < 0.001);
    }

    #[test]
    fn three_d_posture_helpers_cover_normalization_interpolation_and_smoothing() {
        let skeleton = Skeleton::coco_17();
        let pose = Pose3dEstimate::new([
            Keypoint3d::new("left_shoulder", Point3::new(0.0, 0.0, 0.0)).unwrap(),
            Keypoint3d::new("right_shoulder", Point3::new(1.0, 0.0, 0.0)).unwrap(),
            Keypoint3d::new("left_elbow", Point3::new(0.0, -1.0, 0.0)).unwrap(),
        ])
        .unwrap();
        let normalized = normalize_pose3d(&pose, "left_shoulder").unwrap();
        assert_eq!(
            normalized.keypoint("left_shoulder").unwrap().position,
            Point3::new(0.0, 0.0, 0.0)
        );

        let interpolated = interpolate_missing_joints(&pose, &skeleton).unwrap();
        assert!(interpolated.keypoint("right_elbow").is_some());

        let sequence = PoseSequence::new([pose.clone(), normalized.clone()]);
        let smoothed = smooth_pose_sequence(&sequence, 1).unwrap();
        assert_eq!(smoothed.len(), 2);

        let figure = pose.to_stick_figure(skeleton).unwrap();
        assert!(!figure.segments().unwrap().is_empty());
    }

    #[test]
    fn three_d_joint_angle_and_bone_lengths_are_reported() {
        let a = Keypoint3d::new("a", Point3::new(0.0, 0.0, 0.0)).unwrap();
        let b = Keypoint3d::new("b", Point3::new(0.0, 1.0, 0.0)).unwrap();
        let c = Keypoint3d::new("c", Point3::new(1.0, 1.0, 0.0)).unwrap();
        let angle = joint_angle_3d_degrees(&a, &b, &c).unwrap();
        assert!((angle - 90.0).abs() < 0.001);

        let skeleton = Skeleton::new(["a", "b", "c"]).edge("a", "b").edge("b", "c");
        let pose = Pose3dEstimate::new([a, b, c]).unwrap();
        let lengths = bone_lengths(&pose, &skeleton).unwrap();
        assert_eq!(lengths.len(), 2);
    }
}
