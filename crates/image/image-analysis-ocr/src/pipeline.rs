//! Runs a backend over images and video frames.

use image_analysis_core::ImageView;
use video_analysis_core::{FramePosition, Result, VideoFrame};

use crate::backend::{OcrBackend, OcrRequest};
use crate::document::OcrDocument;

#[derive(Debug, Clone, PartialEq, Eq)]
/// Data type for OCR output at one video frame.
pub struct FrameOcrDocument {
    /// The position value.
    pub position: FramePosition,
    /// OCR output for this frame.
    pub document: OcrDocument,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
/// Data type for OCR output over video frames.
pub struct VideoOcrDocument {
    /// OCR output for each sampled frame.
    pub frames: Vec<FrameOcrDocument>,
}

impl VideoOcrDocument {
    /// Returns combined text.
    pub fn combined_text(&self) -> String {
        self.frames
            .iter()
            .map(|frame| frame.document.text.trim())
            .filter(|text| !text.is_empty())
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// Data type for OCR pipeline.
pub struct OcrPipeline<B> {
    backend: B,
    request: OcrRequest,
}

impl<B> OcrPipeline<B> {
    /// Creates a new value.
    pub fn new(backend: B) -> Self {
        Self {
            backend,
            request: OcrRequest::default(),
        }
    }

    /// Returns request.
    pub fn request(mut self, value: OcrRequest) -> Self {
        self.request = value;
        self
    }

    /// Returns backend.
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// Returns backend mut.
    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }
}

impl<B: OcrBackend> OcrPipeline<B> {
    /// Returns recognize image.
    pub fn recognize_image(&mut self, image: &ImageView<'_>) -> Result<OcrDocument> {
        self.backend.recognize_image(image, &self.request)
    }

    /// Returns recognize frame.
    pub fn recognize_frame(&mut self, frame: &VideoFrame<'_>) -> Result<FrameOcrDocument> {
        let image = ImageView::from_video_frame(frame)?;
        let document = self.recognize_image(&image)?;
        Ok(FrameOcrDocument {
            position: frame.position,
            document,
        })
    }

    /// Returns recognize frames.
    pub fn recognize_frames<'a>(
        &mut self,
        frames: impl IntoIterator<Item = &'a VideoFrame<'a>>,
    ) -> Result<VideoOcrDocument> {
        let mut output = VideoOcrDocument::default();
        for frame in frames {
            output.frames.push(self.recognize_frame(frame)?);
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image_analysis_core::OwnedImage;
    use video_analysis_core::{BoundingBox, PixelFormat, Timebase, Timestamp};

    use crate::document::{OcrTextBlock, OcrTextLine, OcrToken};

    struct StubOcrBackend;

    impl OcrBackend for StubOcrBackend {
        fn recognize_image(
            &mut self,
            image: &ImageView<'_>,
            request: &OcrRequest,
        ) -> Result<OcrDocument> {
            let language = request
                .languages
                .first()
                .cloned()
                .unwrap_or_else(|| "und".to_string());
            Ok(OcrDocument::new("Hello OCR", image.width, image.height)?
                .language(language)
                .confidence(96)
                .block(
                    OcrTextBlock::paragraph("Hello OCR")?
                        .region(BoundingBox::new(1, 1, image.width - 1, image.height - 1)?)
                        .line(
                            OcrTextLine::new("Hello OCR")?
                                .token(OcrToken::new("Hello")?)
                                .token(OcrToken::new("OCR")?),
                        ),
                ))
        }
    }

    #[test]
    fn pipeline_runs_ocr_on_images_and_video_frames() {
        let image = OwnedImage::new_rgb(8, 8, vec![255; 8 * 8 * 3]).unwrap();
        let mut pipeline = OcrPipeline::new(StubOcrBackend)
            .request(OcrRequest::new().languages(["en"]).include_tokens(true));

        let document = pipeline.recognize_image(&image.as_view()).unwrap();
        assert_eq!(document.text, "Hello OCR");
        assert_eq!(document.blocks[0].lines[0].tokens[0].text, "Hello");

        let frame_position = FramePosition {
            frame_index: 3,
            timestamp: Timestamp::new(3, Timebase::new(1, 30)),
        };
        let frame = VideoFrame {
            position: frame_position,
            width: 8,
            height: 8,
            pixel_format: PixelFormat::Rgb24,
            data: &image.data,
            stride: image.stride,
        };
        let frame_document = pipeline.recognize_frame(&frame).unwrap();
        assert_eq!(frame_document.position.frame_index, 3);
        assert_eq!(frame_document.document.text, "Hello OCR");
    }

    #[test]
    fn frame_positions_remain_plain_core_types() {
        let position = FramePosition {
            frame_index: 9,
            timestamp: Timestamp::new(9, Timebase::new(1, 24)),
        };
        assert_eq!(position.timestamp.seconds(), 0.375);
    }
}
