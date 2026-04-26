use anyhow::Result;
use opencv::{core, imgproc, prelude::*};

use crate::types::{ControlCommand, Track};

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

    for track in tracks {
        let is_target = target.map(|target| target.id == track.id).unwrap_or(false);
        let color = if is_target {
            core::Scalar::new(0.0, 255.0, 0.0, 0.0)
        } else {
            core::Scalar::new(255.0, 160.0, 0.0, 0.0)
        };

        let rect = core::Rect::new(
            track.bbox.x.round() as i32,
            track.bbox.y.round() as i32,
            track.bbox.w.round().max(1.0) as i32,
            track.bbox.h.round().max(1.0) as i32,
        );
        imgproc::rectangle(frame, rect, color, 2, imgproc::LINE_8, 0)?;

        let label = format!("#{} {} {:.2}", track.id, track.class_name, track.confidence);
        imgproc::put_text(
            frame,
            &label,
            core::Point::new(rect.x, (rect.y - 8).max(16)),
            imgproc::FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            1,
            imgproc::LINE_AA,
            false,
        )?;
    }

    if let Some(target) = target {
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
