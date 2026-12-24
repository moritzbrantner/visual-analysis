#![doc = include_str!("../README.md")]

mod color;
mod composite;
pub mod contracts;
mod filter;
mod geometry;
mod model_input;
mod noise;
pub mod operations;
mod perceptual_hash;
mod pixels;
mod processor;
pub mod surface;
#[cfg(test)]
mod test_support;

pub use color::{
    brightness_contrast_image, grayscale_image, invert_image, saturation_image, threshold_image,
};
pub use composite::{composite_image, BlendMode, CompositeSpec};
pub use filter::{box_blur_image, convolve_3x3, convolve_3x3_kernel, sharpen_image};
pub use geometry::{
    crop_image, crop_image_rect, flip_horizontal_image, flip_vertical_image, resize_nearest,
    rotate_image_90, ImageRegion,
};
pub use model_input::{
    image_batch_to_model_tensor, image_model_preprocessing_from_config, image_to_model_tensor,
    preprocess_image_batch_for_model, preprocess_image_for_model, preprocessing_from_config,
    validate_image_model_preprocessing, ChannelOrder, ImageModelBatchTensor,
    ImageModelPreprocessing, ImageModelTensor, OnnxImageBatchTensor, OnnxImagePreprocessing,
    OnnxImageTensor,
};
pub use noise::{add_blue_noise, add_poisson_noise};
pub use perceptual_hash::{
    hash_distance, is_near_duplicate, perceptual_hash_luma, perceptual_hash_rgb,
    PERCEPTUAL_HASH_HIGHFREQ_FACTOR, PERCEPTUAL_HASH_SIZE,
};
pub use processor::{apply_operation, ImageOperation, ImageProcessor};
