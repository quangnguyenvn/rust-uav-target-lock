use anyhow::Result;
use opencv::{core, imgproc, prelude::*, video};

use crate::{
    config::TrackerConfig,
    types::{BBox, ColorSignature, Track},
};

#[derive(Debug, Clone, Copy)]
pub struct FlowObservation {
    pub bbox: BBox,
    pub dx: f32,
    pub dy: f32,
    pub point_count: usize,
}

#[derive(Default)]
pub struct KltTargetFlow {
    prev_gray: Option<Mat>,
    points: core::Vector<core::Point2f>,
    bbox: Option<BBox>,
}

impl KltTargetFlow {
    pub fn seed(&mut self, frame: &Mat, bbox: BBox, config: &TrackerConfig) -> Result<()> {
        if !config.optical_flow_enabled {
            return Ok(());
        }

        let gray = gray_frame(frame)?;
        let bbox = bbox.clamped(frame.cols(), frame.rows());
        let mut mask = Mat::zeros(gray.rows(), gray.cols(), core::CV_8UC1)?.to_mat()?;
        imgproc::rectangle(
            &mut mask,
            rect_from_bbox(bbox),
            core::Scalar::new(255.0, 255.0, 255.0, 0.0),
            -1,
            imgproc::LINE_8,
            0,
        )?;

        let mut points = core::Vector::<core::Point2f>::new();
        imgproc::good_features_to_track(
            &gray,
            &mut points,
            config.optical_flow_max_corners.max(8),
            0.01,
            4.0,
            &mask,
            3,
            false,
            0.04,
        )?;

        if points.len() < config.optical_flow_min_points {
            points = grid_points(bbox);
        }

        self.prev_gray = Some(gray);
        self.points = points;
        self.bbox = Some(bbox);
        Ok(())
    }

    pub fn track(
        &mut self,
        frame: &Mat,
        profile: Option<&TrackProfileView>,
        config: &TrackerConfig,
    ) -> Result<Option<FlowObservation>> {
        if !config.optical_flow_enabled {
            return Ok(None);
        }

        let gray = gray_frame(frame)?;
        let Some(prev_gray) = self.prev_gray.as_ref() else {
            self.prev_gray = Some(gray);
            return Ok(None);
        };
        let Some(prev_bbox) = self.bbox else {
            self.prev_gray = Some(gray);
            return Ok(None);
        };
        if self.points.len() < config.optical_flow_min_points {
            self.prev_gray = Some(gray);
            return Ok(None);
        }

        let mut next_points = self.points.clone();
        let mut status = core::Vector::<u8>::new();
        let mut err = core::Vector::<f32>::new();
        video::calc_optical_flow_pyr_lk_def(
            prev_gray,
            &gray,
            &self.points,
            &mut next_points,
            &mut status,
            &mut err,
        )?;

        let mut dxs = Vec::new();
        let mut dys = Vec::new();
        let mut kept = core::Vector::<core::Point2f>::new();

        for idx in 0..status.len() {
            if status.get(idx)? == 0 {
                continue;
            }
            let prev = self.points.get(idx)?;
            let next = next_points.get(idx)?;
            if !point_inside_frame(next, frame.cols(), frame.rows()) {
                continue;
            }
            dxs.push(next.x - prev.x);
            dys.push(next.y - prev.y);
            kept.push(next);
        }

        self.prev_gray = Some(gray);
        self.points = kept;

        if dxs.len() < config.optical_flow_min_points {
            return Ok(None);
        }

        let mut dx = median(&mut dxs);
        let mut dy = median(&mut dys);
        let max_step = prev_bbox.w.hypot(prev_bbox.h).clamp(10.0, 40.0) * 0.55;
        dx = dx.clamp(-max_step, max_step);
        dy = dy.clamp(-max_step, max_step);

        if let Some(profile) = profile {
            let target_dir = profile.direction;
            if vector_magnitude(target_dir) >= 1.0 && vector_magnitude((dx, dy)) >= 1.0 {
                let similarity = direction_similarity(target_dir, (dx, dy));
                if similarity < config.min_direction_similarity.min(0.62) {
                    return Ok(None);
                }
            }
        }

        let bbox = prev_bbox
            .shifted(dx, dy)
            .clamped(frame.cols(), frame.rows());
        self.bbox = Some(bbox);

        Ok(Some(FlowObservation {
            bbox,
            dx,
            dy,
            point_count: self.points.len(),
        }))
    }
}

#[derive(Debug, Clone, Copy)]
pub struct TrackProfileView {
    pub direction: (f32, f32),
}

pub fn flow_track_from_profile(
    id: u32,
    class_name: &str,
    color: ColorSignature,
    history: &[(f32, f32)],
    flow: FlowObservation,
) -> Track {
    let mut history = history.to_vec();
    history.push(flow.bbox.center());
    if history.len() > 10 {
        history.remove(0);
    }

    Track {
        id,
        bbox: flow.bbox,
        predicted_bbox: flow.bbox,
        class_name: class_name.to_string(),
        confidence: 0.35 + (flow.point_count as f32 * 0.01).min(0.35),
        lost_frames: 1,
        velocity_x: flow.dx,
        velocity_y: flow.dy,
        color,
        observed_frames: 0,
        history,
    }
}

fn gray_frame(frame: &Mat) -> Result<Mat> {
    let mut gray = Mat::default();
    imgproc::cvt_color_def(frame, &mut gray, imgproc::COLOR_BGR2GRAY)?;
    Ok(gray)
}

fn rect_from_bbox(bbox: BBox) -> core::Rect {
    core::Rect::new(
        bbox.x.round().max(0.0) as i32,
        bbox.y.round().max(0.0) as i32,
        bbox.w.round().max(1.0) as i32,
        bbox.h.round().max(1.0) as i32,
    )
}

fn grid_points(bbox: BBox) -> core::Vector<core::Point2f> {
    let mut points = core::Vector::<core::Point2f>::new();
    for row in 1..=3 {
        for col in 1..=4 {
            let x = bbox.x + bbox.w * (col as f32 / 5.0);
            let y = bbox.y + bbox.h * (row as f32 / 4.0);
            points.push(core::Point2f::new(x, y));
        }
    }
    points
}

fn point_inside_frame(point: core::Point2f, width: i32, height: i32) -> bool {
    point.x >= 0.0 && point.y >= 0.0 && point.x < width as f32 && point.y < height as f32
}

fn median(values: &mut [f32]) -> f32 {
    values.sort_by(|a, b| a.total_cmp(b));
    values[values.len() / 2]
}

fn direction_similarity(a: (f32, f32), b: (f32, f32)) -> f32 {
    let mag_a = vector_magnitude(a);
    let mag_b = vector_magnitude(b);
    if mag_a < 1.0 || mag_b < 1.0 {
        return 0.5;
    }

    ((a.0 * b.0 + a.1 * b.1) / (mag_a * mag_b)).clamp(-1.0, 1.0) * 0.5 + 0.5
}

fn vector_magnitude(v: (f32, f32)) -> f32 {
    (v.0 * v.0 + v.1 * v.1).sqrt()
}
