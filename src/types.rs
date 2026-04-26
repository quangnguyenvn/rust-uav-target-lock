#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BBox {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl BBox {
    pub fn center(self) -> (f32, f32) {
        (self.x + self.w * 0.5, self.y + self.h * 0.5)
    }

    pub fn shifted(self, dx: f32, dy: f32) -> Self {
        Self {
            x: self.x + dx,
            y: self.y + dy,
            ..self
        }
    }

    pub fn clamped(self, frame_width: i32, frame_height: i32) -> Self {
        let max_x = (frame_width as f32 - self.w.max(1.0)).max(0.0);
        let max_y = (frame_height as f32 - self.h.max(1.0)).max(0.0);
        Self {
            x: self.x.clamp(0.0, max_x),
            y: self.y.clamp(0.0, max_y),
            w: self.w.max(1.0).min(frame_width.max(1) as f32),
            h: self.h.max(1.0).min(frame_height.max(1) as f32),
        }
    }

    pub fn area(self) -> f32 {
        self.w.max(0.0) * self.h.max(0.0)
    }

    pub fn iou(self, other: Self) -> f32 {
        let x1 = self.x.max(other.x);
        let y1 = self.y.max(other.y);
        let x2 = (self.x + self.w).min(other.x + other.w);
        let y2 = (self.y + self.h).min(other.y + other.h);

        let inter_w = (x2 - x1).max(0.0);
        let inter_h = (y2 - y1).max(0.0);
        let inter = inter_w * inter_h;
        let union = self.area() + other.area() - inter;

        if union <= f32::EPSILON {
            0.0
        } else {
            inter / union
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ColorSignature {
    pub b: f32,
    pub g: f32,
    pub r: f32,
}

impl ColorSignature {
    pub fn distance(self, other: Self) -> f32 {
        let db = self.b - other.b;
        let dg = self.g - other.g;
        let dr = self.r - other.r;
        (db * db + dg * dg + dr * dr).sqrt() / 441.7
    }

    pub fn blend(self, other: Self, alpha: f32) -> Self {
        let keep = 1.0 - alpha;
        Self {
            b: self.b * keep + other.b * alpha,
            g: self.g * keep + other.g * alpha,
            r: self.r * keep + other.r * alpha,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Detection {
    pub bbox: BBox,
    pub class_name: String,
    pub confidence: f32,
}

#[derive(Debug, Clone)]
pub struct Track {
    pub id: u32,
    pub bbox: BBox,
    pub predicted_bbox: BBox,
    pub class_name: String,
    pub confidence: f32,
    pub lost_frames: u32,
    pub velocity_x: f32,
    pub velocity_y: f32,
    pub color: ColorSignature,
    pub observed_frames: u32,
    pub history: Vec<(f32, f32)>,
}

#[derive(Debug, Clone, Default)]
pub struct ControlCommand {
    pub yaw_rate: f32,
    pub pitch_rate: f32,
    pub forward_cmd: f32,
    pub offset_x: f32,
    pub offset_y: f32,
    pub target_id: Option<u32>,
    pub predicted_speed: f32,
    pub predicted_distance: f32,
}
