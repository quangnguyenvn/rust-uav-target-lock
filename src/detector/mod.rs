use anyhow::Result;
use opencv::core::Mat;

use crate::types::Detection;

pub mod mock;
pub mod postprocess;
pub mod yolo;

pub trait Detector {
    fn detect(&mut self, frame: &Mat) -> Result<Vec<Detection>>;
}
