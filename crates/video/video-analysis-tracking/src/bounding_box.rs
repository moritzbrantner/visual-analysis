//! Intersection and overlap of bounding boxes.

use video_analysis_core::BoundingBox;

/// Returns bounding box intersection.
pub fn bbox_intersection(left: BoundingBox, right: BoundingBox) -> Option<BoundingBox> {
    let left_x1 = left.x.saturating_add(left.width);
    let left_y1 = left.y.saturating_add(left.height);
    let right_x1 = right.x.saturating_add(right.width);
    let right_y1 = right.y.saturating_add(right.height);

    let ix0 = left.x.max(right.x);
    let iy0 = left.y.max(right.y);
    let ix1 = left_x1.min(right_x1);
    let iy1 = left_y1.min(right_y1);
    if ix1 <= ix0 || iy1 <= iy0 {
        return None;
    }

    BoundingBox::new(ix0, iy0, ix1 - ix0, iy1 - iy0).ok()
}

/// Returns whether two bounding boxes overlap.
pub fn bbox_intersects(left: BoundingBox, right: BoundingBox) -> bool {
    bbox_intersection(left, right).is_some()
}

/// Returns bbox IoU.
pub fn bbox_iou(left: BoundingBox, right: BoundingBox) -> f32 {
    let Some(intersection) = bbox_intersection(left, right) else {
        return 0.0;
    };
    let intersection = intersection.width as f32 * intersection.height as f32;
    let left_area = left.width as f32 * left.height as f32;
    let right_area = right.width as f32 * right.height as f32;
    intersection / (left_area + right_area - intersection)
}

pub(crate) fn bbox_iou_with_intersection(
    left: BoundingBox,
    right: BoundingBox,
    intersection: BoundingBox,
) -> f32 {
    let intersection = intersection.width as f32 * intersection.height as f32;
    let left_area = left.width as f32 * left.height as f32;
    let right_area = right.width as f32 * right.height as f32;
    intersection / (left_area + right_area - intersection)
}
