use std::collections::HashSet;

use anyhow::Result;
use opencv::{core, prelude::*};

use crate::{
    config::{MatchMethod, TrackerConfig},
    types::{BBox, ColorSignature, Detection, Track},
};

pub struct SimpleTracker {
    tracks: Vec<Track>,
    next_id: u32,
    config: TrackerConfig,
}

#[derive(Debug, Clone)]
struct DetectionObservation {
    detection: Detection,
    color: ColorSignature,
}

impl SimpleTracker {
    pub fn new(config: TrackerConfig) -> Self {
        Self {
            tracks: Vec::new(),
            next_id: 1,
            config,
        }
    }

    pub fn update(&mut self, detections: &[Detection], frame: &Mat) -> Result<Vec<Track>> {
        let observations = observe_detections(detections, frame)?;
        let frame_width = frame.cols();
        let frame_height = frame.rows();

        for track in &mut self.tracks {
            track.velocity_x *= 0.92;
            track.velocity_y *= 0.92;
            track.predicted_bbox =
                predict_bbox(track, &self.config).clamped(frame_width, frame_height);
        }

        let mut matched_detections = HashSet::new();

        for track in &mut self.tracks {
            if let Some((det_idx, _score)) =
                best_match(track, &observations, &matched_detections, &self.config)
            {
                let observation = &observations[det_idx];
                update_track(track, observation, frame_width, frame_height);
                matched_detections.insert(det_idx);
            } else {
                track.bbox = track.predicted_bbox;
                track.confidence *= 0.92;
                track.lost_frames += 1;
            }
        }

        self.tracks
            .retain(|track| track.lost_frames <= self.config.max_lost_frames);

        for (idx, observation) in observations.iter().enumerate() {
            if matched_detections.contains(&idx) {
                continue;
            }

            self.tracks.push(Track {
                id: self.next_id,
                bbox: observation.detection.bbox,
                predicted_bbox: observation.detection.bbox,
                class_name: observation.detection.class_name.clone(),
                confidence: observation.detection.confidence,
                lost_frames: 0,
                velocity_x: 0.0,
                velocity_y: 0.0,
                color: observation.color,
                observed_frames: 1,
                history: vec![observation.detection.bbox.center()],
            });
            self.next_id += 1;
        }

        Ok(self.tracks.clone())
    }
}

fn observe_detections(detections: &[Detection], frame: &Mat) -> Result<Vec<DetectionObservation>> {
    detections
        .iter()
        .map(|detection| {
            Ok(DetectionObservation {
                detection: detection.clone(),
                color: sample_color(frame, detection.bbox)?,
            })
        })
        .collect::<Result<Vec<_>>>()
}

fn update_track(
    track: &mut Track,
    observation: &DetectionObservation,
    frame_width: i32,
    frame_height: i32,
) {
    let old_center = track.bbox.center();
    let new_center = observation.detection.bbox.center();
    let measured_vx = new_center.0 - old_center.0;
    let measured_vy = new_center.1 - old_center.1;
    let velocity_alpha = if track.lost_frames > 0 { 0.35 } else { 0.22 };
    let max_speed = (track.bbox.w.hypot(track.bbox.h) * 0.35).clamp(3.0, 18.0);

    track.velocity_x = (track.velocity_x * (1.0 - velocity_alpha) + measured_vx * velocity_alpha)
        .clamp(-max_speed, max_speed);
    track.velocity_y = (track.velocity_y * (1.0 - velocity_alpha) + measured_vy * velocity_alpha)
        .clamp(-max_speed, max_speed);
    track.bbox = observation
        .detection
        .bbox
        .clamped(frame_width, frame_height);
    track.predicted_bbox = track.bbox.clamped(frame_width, frame_height);
    track.class_name = observation.detection.class_name.clone();
    track.confidence = observation.detection.confidence;
    track.lost_frames = 0;
    track.color = track.color.blend(observation.color, 0.2);
    track.observed_frames += 1;
    push_history(&mut track.history, new_center);
}

fn predict_bbox(track: &Track, config: &TrackerConfig) -> BBox {
    let lost_horizon = track.lost_frames as f32 * 0.03;
    let horizon = (config.prediction_horizon + lost_horizon)
        .min(config.max_prediction_horizon)
        .max(0.0);
    let max_step = (track.bbox.w.hypot(track.bbox.h) * config.max_step_bbox_ratio)
        .clamp(2.0, config.max_distance_px * 0.35);
    let dx = (track.velocity_x * horizon).clamp(-max_step, max_step);
    let dy = (track.velocity_y * horizon).clamp(-max_step, max_step);
    track.bbox.shifted(dx, dy)
}

fn push_history(history: &mut Vec<(f32, f32)>, center: (f32, f32)) {
    history.push(center);
    if history.len() > 10 {
        history.remove(0);
    }
}

fn best_match(
    track: &Track,
    observations: &[DetectionObservation],
    used: &HashSet<usize>,
    config: &TrackerConfig,
) -> Option<(usize, f32)> {
    observations
        .iter()
        .enumerate()
        .filter(|(idx, obs)| !used.contains(idx) && obs.detection.class_name == track.class_name)
        .filter_map(|(idx, obs)| {
            if !passes_track_motion_gate(track, obs, config) {
                return None;
            }

            let score = match_score(track, obs, config);
            if score <= max_score(track, config) {
                Some((idx, score))
            } else {
                None
            }
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
}

fn passes_track_motion_gate(
    track: &Track,
    observation: &DetectionObservation,
    config: &TrackerConfig,
) -> bool {
    let last_center = track.bbox.center();
    let candidate_center = observation.detection.bbox.center();
    let step = center_distance(last_center, candidate_center);
    let bbox_diag = track.bbox.w.hypot(track.bbox.h).max(1.0);
    let lost_scale = 1.0 + (track.lost_frames as f32 * 0.18).min(1.5);
    let max_step = (bbox_diag * 1.25 * lost_scale).clamp(16.0, config.max_distance_px * 0.65);

    if step > max_step && track.lost_frames <= 2 {
        return false;
    }

    if track.history.len() >= 2 && track.lost_frames <= 3 {
        let track_dir = trajectory_direction(&track.history);
        let candidate_step = (
            candidate_center.0 - last_center.0,
            candidate_center.1 - last_center.1,
        );
        let track_speed = vector_magnitude(track_dir);
        let candidate_speed = vector_magnitude(candidate_step);

        if track_speed >= 1.0 && candidate_speed >= 1.0 {
            let similarity = direction_similarity(track_dir, candidate_step);
            if similarity < config.min_direction_similarity {
                return false;
            }

            let direction = normalize(track_dir);
            let progress = dot(candidate_step, direction);
            if progress < -0.15 * bbox_diag {
                return false;
            }

            let lateral = (
                candidate_step.0 - direction.0 * progress,
                candidate_step.1 - direction.1 * progress,
            );
            if track.observed_frames >= 3 && vector_magnitude(lateral) > bbox_diag * 1.25 {
                return false;
            }
        }
    }

    true
}

fn match_score(track: &Track, observation: &DetectionObservation, config: &TrackerConfig) -> f32 {
    let predicted_center = track.predicted_bbox.center();
    let detection_center = observation.detection.bbox.center();
    let distance = center_distance(track.bbox.center(), detection_center);
    let predicted_distance = center_distance(predicted_center, detection_center);
    let distance_scale = (config.max_distance_px * (1.0 + track.lost_frames as f32 * 0.18))
        .max(config.max_distance_px);
    let distance_score = (distance / distance_scale).min(3.0);
    let predicted_score = (predicted_distance / distance_scale).min(3.0);

    let iou_score = 1.0 - track.predicted_bbox.iou(observation.detection.bbox);
    let size_score = size_difference(track.bbox, observation.detection.bbox).min(2.0);
    let color_score = track.color.distance(observation.color).min(2.0);

    match config.match_method {
        MatchMethod::CenterDistance => {
            distance_score * 0.5
                + predicted_score * 0.12
                + iou_score * 0.08
                + size_score * 0.15
                + color_score * 0.15
        }
        MatchMethod::Iou => {
            distance_score * 0.35
                + predicted_score * 0.12
                + iou_score * 0.23
                + size_score * 0.15
                + color_score * 0.15
        }
    }
}

fn trajectory_direction(history: &[(f32, f32)]) -> (f32, f32) {
    if history.len() < 2 {
        return (0.0, 0.0);
    }

    let start_idx = history.len().saturating_sub(6);
    let start = history[start_idx];
    let end = *history.last().unwrap_or(&start);
    let steps = (history.len() - start_idx).max(1) as f32;
    ((end.0 - start.0) / steps, (end.1 - start.1) / steps)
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

fn normalize(v: (f32, f32)) -> (f32, f32) {
    let mag = vector_magnitude(v);
    if mag <= f32::EPSILON {
        (0.0, 0.0)
    } else {
        (v.0 / mag, v.1 / mag)
    }
}

fn dot(a: (f32, f32), b: (f32, f32)) -> f32 {
    a.0 * b.0 + a.1 * b.1
}

fn max_score(track: &Track, config: &TrackerConfig) -> f32 {
    let lost_bonus = (track.lost_frames as f32 * 0.08).min(0.45);
    match config.match_method {
        MatchMethod::CenterDistance => 1.1 + lost_bonus,
        MatchMethod::Iou => (1.45 - config.iou_threshold * 0.65).clamp(0.95, 1.35) + lost_bonus,
    }
}

fn size_difference(a: BBox, b: BBox) -> f32 {
    let area_a = a.area().max(1.0);
    let area_b = b.area().max(1.0);
    let area_ratio = (area_a / area_b).max(area_b / area_a) - 1.0;

    let aspect_a = (a.w / a.h.max(1.0)).max(0.01);
    let aspect_b = (b.w / b.h.max(1.0)).max(0.01);
    let aspect_ratio = (aspect_a / aspect_b).max(aspect_b / aspect_a) - 1.0;

    area_ratio * 0.6 + aspect_ratio * 0.4
}

fn sample_color(frame: &Mat, bbox: BBox) -> Result<ColorSignature> {
    let cols = frame.cols().max(1);
    let rows = frame.rows().max(1);
    let x1 = bbox.x.round().clamp(0.0, (cols - 1) as f32) as i32;
    let y1 = bbox.y.round().clamp(0.0, (rows - 1) as f32) as i32;
    let x2 = (bbox.x + bbox.w).round().clamp(0.0, cols as f32) as i32;
    let y2 = (bbox.y + bbox.h).round().clamp(0.0, rows as f32) as i32;

    let step_x = ((x2 - x1).max(1) / 12).max(1);
    let step_y = ((y2 - y1).max(1) / 12).max(1);
    let mut sum_b = 0.0;
    let mut sum_g = 0.0;
    let mut sum_r = 0.0;
    let mut count = 0.0;

    let mut y = y1;
    while y < y2 {
        let mut x = x1;
        while x < x2 {
            let pixel = frame.at_2d::<core::Vec3b>(y, x)?;
            sum_b += f32::from(pixel[0]);
            sum_g += f32::from(pixel[1]);
            sum_r += f32::from(pixel[2]);
            count += 1.0;
            x += step_x;
        }
        y += step_y;
    }

    if count <= f32::EPSILON {
        return Ok(ColorSignature::default());
    }

    Ok(ColorSignature {
        b: sum_b / count,
        g: sum_g / count,
        r: sum_r / count,
    })
}

fn center_distance(a: (f32, f32), b: (f32, f32)) -> f32 {
    let dx = a.0 - b.0;
    let dy = a.1 - b.1;
    (dx * dx + dy * dy).sqrt()
}
