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
    pub class_name: String,
    pub confidence: f32,
    pub lost_frames: u32,
}

#[derive(Debug, Clone, Default)]
pub struct ControlCommand {
    pub yaw_rate: f32,
    pub pitch_rate: f32,
    pub forward_cmd: f32,
    pub offset_x: f32,
    pub offset_y: f32,
    pub target_id: Option<u32>,
}
