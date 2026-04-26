use anyhow::Result;
use opencv::{core, imgproc, prelude::*};

use crate::types::{ControlCommand, Track};

pub fn draw_selection_overlay(frame: &mut Mat, tracks: &[Track]) -> Result<()> {
    for (idx, track) in tracks
        .iter()
        .filter(|track| track.lost_frames == 0)
        .enumerate()
    {
        let rect = rect_from_track(track);
        let color = core::Scalar::new(255.0, 180.0, 0.0, 0.0);
        imgproc::rectangle(frame, rect, color, 2, imgproc::LINE_8, 0)?;

        let label = format!("{}: {} {:.2}", idx + 1, track.class_name, track.confidence);
        let origin = core::Point::new(rect.x, (rect.y - 8).max(22));
        imgproc::put_text(
            frame,
            &label,
            origin,
            imgproc::FONT_HERSHEY_SIMPLEX,
            0.75,
            core::Scalar::new(0.0, 0.0, 0.0, 0.0),
            4,
            imgproc::LINE_AA,
            false,
        )?;
        imgproc::put_text(
            frame,
            &label,
            origin,
            imgproc::FONT_HERSHEY_SIMPLEX,
            0.75,
            color,
            2,
            imgproc::LINE_AA,
            false,
        )?;
    }

    imgproc::put_text(
        frame,
        "Choose target number in terminal",
        core::Point::new(16, 32),
        imgproc::FONT_HERSHEY_SIMPLEX,
        0.8,
        core::Scalar::new(0.0, 255.0, 255.0, 0.0),
        2,
        imgproc::LINE_AA,
        false,
    )?;

    Ok(())
}

pub fn draw_overlay(
    frame: &mut Mat,
    tracks: &[Track],
    target: Option<&Track>,
    command: &ControlCommand,
) -> Result<()> {
    let frame_width = frame.cols();
    let frame_height = frame.rows();
    let frame_center = core::Point::new(frame_width / 2, frame_height / 2);

    draw_crosshair(frame, frame_center)?;

    for track in tracks.iter().filter(|track| track.lost_frames == 0) {
        if target.map(|target| target.id == track.id).unwrap_or(false) {
            continue;
        }
        draw_detection_box(frame, track)?;
    }

    if let Some(target) = target {
        draw_target_box(frame, target)?;

        let (cx, cy) = target.bbox.center();
        let target_center = core::Point::new(cx.round() as i32, cy.round() as i32);
        imgproc::line(
            frame,
            frame_center,
            target_center,
            core::Scalar::new(0.0, 255.0, 255.0, 0.0),
            2,
            imgproc::LINE_AA,
            0,
        )?;
    }

    draw_command_text(frame, command)?;
    Ok(())
}

fn draw_detection_box(frame: &mut Mat, track: &Track) -> Result<()> {
    let rect = rect_from_track(track);
    let color = core::Scalar::new(255.0, 128.0, 0.0, 0.0);
    imgproc::rectangle(frame, rect, color, 1, imgproc::LINE_8, 0)?;

    let label = format!("#{} {} {:.2}", track.id, track.class_name, track.confidence);
    imgproc::put_text(
        frame,
        &label,
        core::Point::new(rect.x, (rect.y - 5).max(14)),
        imgproc::FONT_HERSHEY_SIMPLEX,
        0.45,
        color,
        1,
        imgproc::LINE_AA,
        false,
    )?;

    Ok(())
}

fn draw_target_box(frame: &mut Mat, target: &Track) -> Result<()> {
    let color = if target.lost_frames == 0 {
        core::Scalar::new(0.0, 0.0, 255.0, 0.0)
    } else {
        core::Scalar::new(0.0, 80.0, 255.0, 0.0)
    };
    let rect = rect_from_track(target);

    if target.lost_frames == 0 {
        imgproc::rectangle(frame, rect, color, 3, imgproc::LINE_8, 0)?;
    } else {
        draw_dashed_rect(frame, rect, color)?;
    }

    let label = if target.lost_frames == 0 {
        format!(
            "LOCK #{} {} {:.2}",
            target.id, target.class_name, target.confidence
        )
    } else {
        format!(
            "PREDICTED #{} {} lost={}",
            target.id, target.class_name, target.lost_frames
        )
    };
    imgproc::put_text(
        frame,
        &label,
        core::Point::new(rect.x, (rect.y - 8).max(16)),
        imgproc::FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        2,
        imgproc::LINE_AA,
        false,
    )?;

    Ok(())
}

fn rect_from_track(track: &Track) -> core::Rect {
    core::Rect::new(
        track.bbox.x.round() as i32,
        track.bbox.y.round() as i32,
        track.bbox.w.round().max(1.0) as i32,
        track.bbox.h.round().max(1.0) as i32,
    )
}

fn draw_dashed_rect(frame: &mut Mat, rect: core::Rect, color: core::Scalar) -> Result<()> {
    let p1 = core::Point::new(rect.x, rect.y);
    let p2 = core::Point::new(rect.x + rect.width, rect.y);
    let p3 = core::Point::new(rect.x + rect.width, rect.y + rect.height);
    let p4 = core::Point::new(rect.x, rect.y + rect.height);

    draw_dashed_line(frame, p1, p2, color)?;
    draw_dashed_line(frame, p2, p3, color)?;
    draw_dashed_line(frame, p3, p4, color)?;
    draw_dashed_line(frame, p4, p1, color)?;
    Ok(())
}

fn draw_dashed_line(
    frame: &mut Mat,
    start: core::Point,
    end: core::Point,
    color: core::Scalar,
) -> Result<()> {
    let dx = (end.x - start.x) as f32;
    let dy = (end.y - start.y) as f32;
    let length = (dx * dx + dy * dy).sqrt().max(1.0);
    let dash = 12.0;
    let gap = 8.0;
    let mut offset = 0.0;

    while offset < length {
        let next = (offset + dash).min(length);
        let a = point_at(start, dx, dy, length, offset);
        let b = point_at(start, dx, dy, length, next);
        imgproc::line(frame, a, b, color, 3, imgproc::LINE_AA, 0)?;
        offset += dash + gap;
    }

    Ok(())
}

fn point_at(start: core::Point, dx: f32, dy: f32, length: f32, offset: f32) -> core::Point {
    let t = offset / length;
    core::Point::new(
        (start.x as f32 + dx * t).round() as i32,
        (start.y as f32 + dy * t).round() as i32,
    )
}

fn draw_crosshair(frame: &mut Mat, center: core::Point) -> Result<()> {
    let color = core::Scalar::new(255.0, 255.0, 255.0, 0.0);
    imgproc::line(
        frame,
        core::Point::new(center.x - 18, center.y),
        core::Point::new(center.x + 18, center.y),
        color,
        1,
        imgproc::LINE_AA,
        0,
    )?;
    imgproc::line(
        frame,
        core::Point::new(center.x, center.y - 18),
        core::Point::new(center.x, center.y + 18),
        color,
        1,
        imgproc::LINE_AA,
        0,
    )?;
    Ok(())
}

fn draw_command_text(frame: &mut Mat, command: &ControlCommand) -> Result<()> {
    let lines = [
        format!(
            "target_id: {}",
            command
                .target_id
                .map(|id| id.to_string())
                .unwrap_or_else(|| "none".to_string())
        ),
        format!("yaw_rate: {:.3}", command.yaw_rate),
        format!("pitch_rate: {:.3}", command.pitch_rate),
        format!("forward_cmd: {:.3}", command.forward_cmd),
        format!(
            "target_offset: ({:.1}, {:.1})",
            command.offset_x, command.offset_y
        ),
        format!("predicted_speed: {:.2}", command.predicted_speed),
        format!("predicted_distance: {:.1}", command.predicted_distance),
    ];

    for (idx, line) in lines.iter().enumerate() {
        imgproc::put_text(
            frame,
            line,
            core::Point::new(16, 28 + idx as i32 * 24),
            imgproc::FONT_HERSHEY_SIMPLEX,
            0.65,
            core::Scalar::new(0.0, 255.0, 255.0, 0.0),
            2,
            imgproc::LINE_AA,
            false,
        )?;
    }

    Ok(())
}
