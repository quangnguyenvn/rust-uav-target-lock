use crate::{
    config::ControlConfig,
    types::{ControlCommand, Track},
};

pub struct VisualServo {
    config: ControlConfig,
}

impl VisualServo {
    pub fn new(config: ControlConfig) -> Self {
        Self { config }
    }

    pub fn command_for_target(
        &self,
        target: Option<&Track>,
        frame_width: f32,
        frame_height: f32,
    ) -> ControlCommand {
        let Some(target) = target else {
            return ControlCommand::default();
        };

        let (cx, cy) = target.bbox.center();
        let fx = frame_width * 0.5;
        let fy = frame_height * 0.5;
        let offset_x = cx - fx;
        let offset_y = cy - fy;

        let yaw_rate = if offset_x.abs() > self.config.dead_zone_px {
            offset_x * self.config.yaw_gain
        } else {
            0.0
        };

        let pitch_rate = if offset_y.abs() > self.config.dead_zone_px {
            -offset_y * self.config.pitch_gain
        } else {
            0.0
        };

        let frame_area = frame_width * frame_height;
        let target_area_ratio = if frame_area <= f32::EPSILON {
            0.0
        } else {
            target.bbox.area() / frame_area
        };
        let area_error = self.config.target_area_ratio - target_area_ratio;
        let forward_cmd = area_error * self.config.forward_gain * frame_area.sqrt();

        ControlCommand {
            yaw_rate,
            pitch_rate,
            forward_cmd,
            offset_x,
            offset_y,
            target_id: Some(target.id),
            predicted_speed: 0.0,
            predicted_distance: 0.0,
        }
    }
}
