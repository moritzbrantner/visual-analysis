#![doc = include_str!("../README.md")]

mod color;
pub mod contracts;
mod filter;
mod frame_editor;
mod geometry;
pub mod operations;
mod pixels;
pub mod surface;
#[cfg(test)]
mod test_support;
mod timeline;

pub use color::{brightness_contrast_frame, fade_frame_to_color, grayscale_frame, invert_frame};
pub use filter::{
    box_blur_frame, edge_detect_frame, filter_3x3_frame, filter_3x3_frame_kernel, sharpen_frame,
};
pub use frame_editor::{FrameEdit, FrameEditor};
pub use geometry::{
    crop_frame, crop_frame_rect, flip_horizontal_frame, flip_vertical_frame, resize_nearest_frame,
    rotate_frame_90,
};
pub use timeline::{
    build_concat_plan, build_cut_plan, build_subtitle_plan, EditDecisionList, SubtitleOverlay,
    TimeSpan, TimelineClip, TransitionKind, TransitionSpec,
};
