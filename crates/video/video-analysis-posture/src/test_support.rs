//! Fixtures shared by the unit tests of several modules.

use num_rational::Rational64;
use video_analysis_core::{FramePosition, OwnedVideoFrame, PixelFormat};

pub(crate) fn frame() -> OwnedVideoFrame {
    OwnedVideoFrame {
        position: FramePosition::from_frame_index(0, Rational64::new(30, 1)),
        width: 100,
        height: 100,
        pixel_format: PixelFormat::Rgb24,
        data: vec![0; 100 * 100 * 3],
        stride: 100 * 3,
    }
}

pub(crate) fn f32_tensor(shape: Vec<usize>, values: Vec<f32>) -> runtime_onnx::OnnxF32Tensor {
    runtime_onnx::OnnxF32Tensor::new(shape, values).unwrap()
}
