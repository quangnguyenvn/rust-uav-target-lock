use anyhow::Result;
use opencv::{core::Mat, prelude::*};

use crate::{
    detector::Detector,
    types::{BBox, Detection},
};

pub struct MockDetector {
    frame_idx: u64,
}

impl MockDetector {
    pub fn new() -> Self {
        Self { frame_idx: 0 }
    }
}

impl Detector for MockDetector {
    fn detect(&mut self, frame: &Mat) -> Result<Vec<Detection>> {
        let width = frame.cols().max(1) as f32;
        let height = frame.rows().max(1) as f32;
        let t = self.frame_idx as f32 * 0.045;

        let box_w = (width * 0.18).clamp(48.0, 160.0);
        let box_h = (height * 0.28).clamp(64.0, 220.0);
        let cx = width * 0.5 + t.sin() * width * 0.28;
        let cy = height * 0.5 + (t * 0.7).cos() * height * 0.12;

        self.frame_idx += 1;

        Ok(vec![Detection {
            bbox: BBox {
                x: (cx - box_w * 0.5).clamp(0.0, width - box_w),
                y: (cy - box_h * 0.5).clamp(0.0, height - box_h),
                w: box_w,
                h: box_h,
            },
            class_name: "person".to_string(),
            confidence: 0.99,
        }])
    }
}
