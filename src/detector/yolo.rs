use std::path::Path;

use anyhow::{Context, Result};
use ndarray::Array4;
use opencv::{core, imgproc, prelude::*};
use ort::{session::Session, value::TensorRef};

use crate::{
    config::GeneralConfig,
    detector::{
        postprocess::{parse_yolo_output, YoloOutputShape},
        Detector,
    },
    types::Detection,
};

pub struct YoloOnnxDetector {
    session: Session,
    input_width: i32,
    input_height: i32,
    classes: Vec<String>,
    conf_threshold: f32,
    nms_threshold: f32,
}

impl YoloOnnxDetector {
    pub fn new(
        model_path: impl AsRef<Path>,
        classes: Vec<String>,
        general: &GeneralConfig,
    ) -> Result<Self> {
        let model_path = model_path.as_ref();
        let session = Session::builder()?
            .commit_from_file(model_path)
            .with_context(|| format!("failed to load ONNX model {}", model_path.display()))?;

        Ok(Self {
            session,
            input_width: general.input_width,
            input_height: general.input_height,
            classes,
            conf_threshold: general.conf_threshold,
            nms_threshold: general.nms_threshold,
        })
    }

    fn preprocess(&self, frame: &Mat) -> Result<Array4<f32>> {
        let mut rgb = Mat::default();
        imgproc::cvt_color(
            frame,
            &mut rgb,
            imgproc::COLOR_BGR2RGB,
            0,
            core::AlgorithmHint::ALGO_HINT_DEFAULT,
        )?;

        let mut resized = Mat::default();
        imgproc::resize(
            &rgb,
            &mut resized,
            core::Size::new(self.input_width, self.input_height),
            0.0,
            0.0,
            imgproc::INTER_LINEAR,
        )?;

        let mut input =
            Array4::<f32>::zeros((1, 3, self.input_height as usize, self.input_width as usize));

        for y in 0..self.input_height {
            for x in 0..self.input_width {
                let pixel = resized.at_2d::<core::Vec3b>(y, x)?;
                input[[0, 0, y as usize, x as usize]] = f32::from(pixel[0]) / 255.0;
                input[[0, 1, y as usize, x as usize]] = f32::from(pixel[1]) / 255.0;
                input[[0, 2, y as usize, x as usize]] = f32::from(pixel[2]) / 255.0;
            }
        }

        Ok(input)
    }
}

impl Detector for YoloOnnxDetector {
    fn detect(&mut self, frame: &Mat) -> Result<Vec<Detection>> {
        let input = self.preprocess(frame)?;
        let input_tensor = TensorRef::from_array_view(&input)?;
        let outputs = self.session.run(ort::inputs![input_tensor])?;

        let (shape, raw) = if outputs.len() > 0 {
            let (shape, data) = outputs[0].try_extract_tensor::<f32>()?;
            (
                YoloOutputShape::from_dims(shape.as_ref()),
                data.iter().copied().collect::<Vec<_>>(),
            )
        } else {
            (YoloOutputShape::default(), Vec::new())
        };

        parse_yolo_output(
            &raw,
            shape,
            frame.cols(),
            frame.rows(),
            self.input_width,
            self.input_height,
            &self.classes,
            self.conf_threshold,
            self.nms_threshold,
        )
        .pipe(Ok)
    }
}

trait Pipe: Sized {
    fn pipe<T>(self, f: impl FnOnce(Self) -> T) -> T {
        f(self)
    }
}

impl<T> Pipe for T {}
