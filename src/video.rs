use anyhow::{bail, Context, Result};
use opencv::{core::Mat, prelude::*, videoio};

pub enum VideoSource {
    Webcam(i32),
    File(String),
}

pub struct VideoInput {
    capture: videoio::VideoCapture,
}

impl VideoInput {
    pub fn open(source: VideoSource) -> Result<Self> {
        let capture = match source {
            VideoSource::Webcam(index) => videoio::VideoCapture::new(index, videoio::CAP_ANY)
                .with_context(|| format!("failed to open webcam index {index}"))?,
            VideoSource::File(path) => videoio::VideoCapture::from_file(&path, videoio::CAP_ANY)
                .with_context(|| format!("failed to open video file {path}"))?,
        };

        if !capture.is_opened()? {
            bail!("video source could not be opened");
        }

        Ok(Self { capture })
    }

    pub fn read(&mut self) -> Result<Option<Mat>> {
        let mut frame = Mat::default();
        self.capture.read(&mut frame)?;

        if frame.empty() {
            Ok(None)
        } else {
            Ok(Some(frame))
        }
    }
}
