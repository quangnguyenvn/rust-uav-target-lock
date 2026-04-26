use crate::types::{BBox, Detection};

#[derive(Debug, Clone, Copy, Default)]
pub struct YoloOutputShape {
    dims: [usize; 4],
    len: usize,
}

impl YoloOutputShape {
    pub fn from_dims(dims: &[i64]) -> Self {
        let mut shape = Self::default();
        shape.len = dims.len().min(shape.dims.len());
        for (idx, dim) in dims.iter().take(shape.dims.len()).enumerate() {
            shape.dims[idx] = (*dim).max(0) as usize;
        }
        shape
    }

    fn as_slice(&self) -> &[usize] {
        &self.dims[..self.len]
    }
}

#[derive(Debug, Clone)]
struct Candidate {
    bbox: BBox,
    class_idx: usize,
    confidence: f32,
}

pub fn parse_yolo_output(
    raw_output: &[f32],
    shape: YoloOutputShape,
    frame_width: i32,
    frame_height: i32,
    input_width: i32,
    input_height: i32,
    classes: &[String],
    conf_threshold: f32,
    nms_threshold: f32,
) -> Vec<Detection> {
    let dims = shape.as_slice();
    let candidates = match dims {
        [1, attrs, anchors] if *attrs >= 5 => parse_yolov8_attrs_first(
            raw_output,
            *attrs,
            *anchors,
            frame_width,
            frame_height,
            input_width,
            input_height,
            classes.len(),
            conf_threshold,
        ),
        [1, anchors, attrs] if *attrs >= 5 => parse_yolo_rows(
            raw_output,
            *attrs,
            *anchors,
            frame_width,
            frame_height,
            input_width,
            input_height,
            classes.len(),
            conf_threshold,
        ),
        [anchors, attrs] if *attrs >= 5 => parse_yolo_rows(
            raw_output,
            *attrs,
            *anchors,
            frame_width,
            frame_height,
            input_width,
            input_height,
            classes.len(),
            conf_threshold,
        ),
        _ => Vec::new(),
    };

    nms(candidates, nms_threshold)
        .into_iter()
        .filter_map(|candidate| {
            classes
                .get(candidate.class_idx)
                .map(|class_name| Detection {
                    bbox: candidate.bbox,
                    class_name: class_name.clone(),
                    confidence: candidate.confidence,
                })
        })
        .collect()
}

fn parse_yolov8_attrs_first(
    raw: &[f32],
    attrs: usize,
    anchors: usize,
    frame_width: i32,
    frame_height: i32,
    input_width: i32,
    input_height: i32,
    class_count: usize,
    conf_threshold: f32,
) -> Vec<Candidate> {
    let expected = attrs.saturating_mul(anchors);
    if raw.len() < expected {
        return Vec::new();
    }

    let class_count = class_count.min(attrs.saturating_sub(4));
    let mut out = Vec::new();

    for anchor in 0..anchors {
        let cx = raw[anchor];
        let cy = raw[anchors + anchor];
        let w = raw[anchors * 2 + anchor];
        let h = raw[anchors * 3 + anchor];

        if let Some((class_idx, score)) =
            best_class_attrs_first(raw, attrs, anchors, anchor, class_count)
        {
            if score >= conf_threshold {
                out.push(Candidate {
                    bbox: scale_xywh_box(
                        cx,
                        cy,
                        w,
                        h,
                        frame_width,
                        frame_height,
                        input_width,
                        input_height,
                    ),
                    class_idx,
                    confidence: score,
                });
            }
        }
    }

    out
}

fn parse_yolo_rows(
    raw: &[f32],
    attrs: usize,
    anchors: usize,
    frame_width: i32,
    frame_height: i32,
    input_width: i32,
    input_height: i32,
    class_count: usize,
    conf_threshold: f32,
) -> Vec<Candidate> {
    let expected = attrs.saturating_mul(anchors);
    if raw.len() < expected {
        return Vec::new();
    }

    let mut out = Vec::new();
    for anchor in 0..anchors {
        let row = &raw[anchor * attrs..(anchor + 1) * attrs];
        let maybe_candidate = if attrs == 6 || attrs == 7 {
            parse_nms_row(row, frame_width, frame_height, input_width, input_height)
        } else {
            parse_raw_row(
                row,
                frame_width,
                frame_height,
                input_width,
                input_height,
                class_count,
            )
        };

        if let Some(candidate) = maybe_candidate {
            if candidate.confidence >= conf_threshold {
                out.push(candidate);
            }
        }
    }

    out
}

fn best_class_attrs_first(
    raw: &[f32],
    attrs: usize,
    anchors: usize,
    anchor: usize,
    class_count: usize,
) -> Option<(usize, f32)> {
    (0..class_count)
        .map(|class_idx| {
            (
                class_idx,
                raw[(4 + class_idx).min(attrs - 1) * anchors + anchor],
            )
        })
        .max_by(|a, b| a.1.total_cmp(&b.1))
}

fn parse_raw_row(
    row: &[f32],
    frame_width: i32,
    frame_height: i32,
    input_width: i32,
    input_height: i32,
    class_count: usize,
) -> Option<Candidate> {
    if row.len() < 5 {
        return None;
    }

    let (class_offset, objectness) = if row.len() >= class_count + 5 {
        (5, row[4].clamp(0.0, 1.0))
    } else {
        (4, 1.0)
    };

    let available_classes = class_count.min(row.len().saturating_sub(class_offset));
    let (class_idx, class_score) = row[class_offset..class_offset + available_classes]
        .iter()
        .copied()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(&b.1))?;

    Some(Candidate {
        bbox: scale_xywh_box(
            row[0],
            row[1],
            row[2],
            row[3],
            frame_width,
            frame_height,
            input_width,
            input_height,
        ),
        class_idx,
        confidence: objectness * class_score,
    })
}

fn parse_nms_row(
    row: &[f32],
    frame_width: i32,
    frame_height: i32,
    input_width: i32,
    input_height: i32,
) -> Option<Candidate> {
    if row.len() < 6 {
        return None;
    }

    let (x1, y1, x2, y2, score, class_idx) = if row[4] <= 1.0 {
        (row[0], row[1], row[2], row[3], row[4], row[5])
    } else {
        (row[1], row[2], row[3], row[4], row[5], row[0])
    };

    Some(Candidate {
        bbox: scale_xyxy_box(
            x1,
            y1,
            x2,
            y2,
            frame_width,
            frame_height,
            input_width,
            input_height,
        ),
        class_idx: class_idx.max(0.0) as usize,
        confidence: score,
    })
}

fn scale_xywh_box(
    cx: f32,
    cy: f32,
    w: f32,
    h: f32,
    frame_width: i32,
    frame_height: i32,
    input_width: i32,
    input_height: i32,
) -> BBox {
    let x1 = cx - w * 0.5;
    let y1 = cy - h * 0.5;
    let x2 = cx + w * 0.5;
    let y2 = cy + h * 0.5;
    scale_xyxy_box(
        x1,
        y1,
        x2,
        y2,
        frame_width,
        frame_height,
        input_width,
        input_height,
    )
}

fn scale_xyxy_box(
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    frame_width: i32,
    frame_height: i32,
    input_width: i32,
    input_height: i32,
) -> BBox {
    let normalized = [x1, y1, x2, y2].iter().all(|v| *v >= 0.0 && *v <= 1.5);
    let sx = if normalized {
        frame_width as f32
    } else {
        frame_width as f32 / input_width as f32
    };
    let sy = if normalized {
        frame_height as f32
    } else {
        frame_height as f32 / input_height as f32
    };

    let left = (x1 * sx).clamp(0.0, frame_width.saturating_sub(1) as f32);
    let top = (y1 * sy).clamp(0.0, frame_height.saturating_sub(1) as f32);
    let right = (x2 * sx).clamp(0.0, frame_width.saturating_sub(1) as f32);
    let bottom = (y2 * sy).clamp(0.0, frame_height.saturating_sub(1) as f32);

    BBox {
        x: left.min(right),
        y: top.min(bottom),
        w: (right - left).abs().max(1.0),
        h: (bottom - top).abs().max(1.0),
    }
}

fn nms(mut candidates: Vec<Candidate>, nms_threshold: f32) -> Vec<Candidate> {
    candidates.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));

    let mut kept = Vec::new();
    for candidate in candidates {
        let overlaps_existing = kept.iter().any(|kept_candidate: &Candidate| {
            kept_candidate.class_idx == candidate.class_idx
                && kept_candidate.bbox.iou(candidate.bbox) >= nms_threshold
        });

        if !overlaps_existing {
            kept.push(candidate);
        }
    }

    kept
}
