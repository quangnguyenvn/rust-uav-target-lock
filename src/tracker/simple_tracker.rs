use std::collections::HashSet;

use crate::{
    config::{MatchMethod, TrackerConfig},
    types::{Detection, Track},
};

pub struct SimpleTracker {
    tracks: Vec<Track>,
    next_id: u32,
    config: TrackerConfig,
}

impl SimpleTracker {
    pub fn new(config: TrackerConfig) -> Self {
        Self {
            tracks: Vec::new(),
            next_id: 1,
            config,
        }
    }

    pub fn update(&mut self, detections: &[Detection]) -> Vec<Track> {
        let mut matched_detections = HashSet::new();

        for track in &mut self.tracks {
            if let Some((det_idx, _score)) =
                best_match(track, detections, &matched_detections, &self.config)
            {
                let det = &detections[det_idx];
                track.bbox = det.bbox;
                track.class_name = det.class_name.clone();
                track.confidence = det.confidence;
                track.lost_frames = 0;
                matched_detections.insert(det_idx);
            } else {
                track.lost_frames += 1;
            }
        }

        self.tracks
            .retain(|track| track.lost_frames <= self.config.max_lost_frames);

        for (idx, det) in detections.iter().enumerate() {
            if matched_detections.contains(&idx) {
                continue;
            }

            self.tracks.push(Track {
                id: self.next_id,
                bbox: det.bbox,
                class_name: det.class_name.clone(),
                confidence: det.confidence,
                lost_frames: 0,
            });
            self.next_id += 1;
        }

        self.tracks.clone()
    }
}

fn best_match(
    track: &Track,
    detections: &[Detection],
    used: &HashSet<usize>,
    config: &TrackerConfig,
) -> Option<(usize, f32)> {
    match config.match_method {
        MatchMethod::CenterDistance => detections
            .iter()
            .enumerate()
            .filter(|(idx, det)| !used.contains(idx) && det.class_name == track.class_name)
            .map(|(idx, det)| (idx, center_distance(track.bbox.center(), det.bbox.center())))
            .filter(|(_, distance)| *distance <= config.max_distance_px)
            .min_by(|a, b| a.1.total_cmp(&b.1)),
        MatchMethod::Iou => detections
            .iter()
            .enumerate()
            .filter(|(idx, det)| !used.contains(idx) && det.class_name == track.class_name)
            .map(|(idx, det)| (idx, track.bbox.iou(det.bbox)))
            .filter(|(_, iou)| *iou >= config.iou_threshold)
            .max_by(|a, b| a.1.total_cmp(&b.1)),
    }
}

fn center_distance(a: (f32, f32), b: (f32, f32)) -> f32 {
    let dx = a.0 - b.0;
    let dy = a.1 - b.1;
    (dx * dx + dy * dy).sqrt()
}
