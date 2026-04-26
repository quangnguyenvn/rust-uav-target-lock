use std::{fs, path::Path};

use anyhow::{Context, Result};
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct AppConfig {
    pub general: GeneralConfig,
    pub model: ModelConfig,
    pub tracker: TrackerConfig,
    pub control: ControlConfig,
}

#[derive(Debug, Clone, Deserialize)]
pub struct GeneralConfig {
    pub input_width: i32,
    pub input_height: i32,
    pub conf_threshold: f32,
    pub nms_threshold: f32,
    pub log_every_n_frames: u64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModelConfig {
    pub path: String,
    pub classes: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TrackerConfig {
    pub match_method: MatchMethod,
    pub max_distance_px: f32,
    pub iou_threshold: f32,
    pub max_lost_frames: u32,
    pub prediction_horizon: f32,
    pub max_prediction_horizon: f32,
    pub max_step_bbox_ratio: f32,
    pub reacquire_radius_bbox_ratio: f32,
    pub min_direction_similarity: f32,
    pub switch_margin: f32,
    pub switch_confirm_frames: u32,
    pub min_locked_history_for_switch: usize,
    pub bootstrap_max_jump_bbox_ratio: f32,
    pub optical_flow_enabled: bool,
    pub optical_flow_max_corners: i32,
    pub optical_flow_min_points: usize,
    pub optical_flow_anchor_bbox_ratio: f32,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MatchMethod {
    CenterDistance,
    Iou,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ControlConfig {
    pub dead_zone_px: f32,
    pub yaw_gain: f32,
    pub pitch_gain: f32,
    pub forward_gain: f32,
    pub target_area_ratio: f32,
}

impl AppConfig {
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let raw = fs::read_to_string(path)
            .with_context(|| format!("failed to read config {}", path.display()))?;
        toml::from_str(&raw).with_context(|| format!("failed to parse config {}", path.display()))
    }
}
