//! Fixtures shared by the unit tests of several modules.

use image_analysis_core::{ImagePixelFormat, OwnedImage};

pub(crate) fn image() -> OwnedImage {
    OwnedImage::new(
        2,
        2,
        ImagePixelFormat::Rgb24,
        vec![0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255],
        6,
    )
    .unwrap()
}
