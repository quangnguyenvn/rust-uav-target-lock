use std::io::{self, Write};

mod config;
mod control;
mod detector;
mod overlay;
mod tracker;
mod types;
mod video;

use anyhow::{bail, Result};
use clap::Parser;
use opencv::{core::Mat, highgui, prelude::*};

use crate::{
    config::AppConfig,
    control::visual_servo::VisualServo,
    detector::{mock::MockDetector, yolo::YoloOnnxDetector, Detector},
    tracker::simple_tracker::SimpleTracker,
    types::{ControlCommand, Track},
    video::{VideoInput, VideoSource},
};

#[derive(Debug, Parser)]
#[command(author, version, about)]
struct Args {
    #[arg(long, default_value = "configs/config.toml")]
    config: String,

    #[arg(long, conflicts_with = "webcam")]
    video: Option<String>,

    #[arg(long, conflicts_with = "video")]
    webcam: Option<i32>,

    #[arg(
        long,
        help = "Use synthetic detections for lightweight video/overlay/control testing"
    )]
    mock_detector: bool,

    #[arg(
        long,
        help = "Skip the terminal prompt and auto-lock the object closest to frame center"
    )]
    auto_select: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let config = AppConfig::from_path(&args.config)?;
    let source = match (args.video, args.webcam) {
        (Some(path), None) => VideoSource::File(path),
        (None, Some(index)) => VideoSource::Webcam(index),
        (None, None) => VideoSource::Webcam(0),
        (Some(_), Some(_)) => bail!("choose either --video or --webcam, not both"),
    };

    let mut video = VideoInput::open(source)?;
    let mut detector: Box<dyn Detector> = if args.mock_detector {
        Box::new(MockDetector::new())
    } else {
        Box::new(YoloOnnxDetector::new(
            &config.model.path,
            config.model.classes.clone(),
            &config.general,
        )?)
    };
    let mut tracker = SimpleTracker::new(config.tracker.clone());
    let controller = VisualServo::new(config.control.clone());

    highgui::named_window("rust-uav-target-lock", highgui::WINDOW_AUTOSIZE)?;

    let mut frame_idx = 0_u64;
    let mut locked_target_id: Option<u32> = None;
    let mut pending = None;

    if !args.auto_select {
        pending = acquire_initial_selection(&mut video, detector.as_mut(), &mut tracker)?;
        if let Some((_, tracks)) = &pending {
            locked_target_id = prompt_for_target(tracks)?;
        }
    }

    loop {
        let (mut frame, tracks) = if let Some((frame, tracks)) = pending.take() {
            (frame, tracks)
        } else {
            let Some(frame) = video.read()? else {
                break;
            };
            let detections = detector.detect(&frame)?;
            let tracks = tracker.update(&detections);
            (frame, tracks)
        };

        let target = if args.auto_select {
            select_auto_target(&tracks, locked_target_id, frame.cols(), frame.rows())
        } else {
            select_locked_target(&tracks, locked_target_id)
        };
        if args.auto_select {
            locked_target_id = target.map(|track| track.id);
        }

        let command =
            controller.command_for_target(target, frame.cols() as f32, frame.rows() as f32);

        if frame_idx % config.general.log_every_n_frames.max(1) == 0 {
            print_command(target, &command);
        }

        overlay::draw_overlay(&mut frame, &tracks, target, &command)?;
        highgui::imshow("rust-uav-target-lock", &frame)?;

        let key = highgui::wait_key(1)?;
        if key == i32::from(b'q') || key == 27 {
            break;
        }

        frame_idx += 1;
    }

    Ok(())
}

fn acquire_initial_selection(
    video: &mut VideoInput,
    detector: &mut dyn Detector,
    tracker: &mut SimpleTracker,
) -> Result<Option<(Mat, Vec<Track>)>> {
    let mut scanned_frames = 0_u32;

    loop {
        let Some(frame) = video.read()? else {
            return Ok(None);
        };

        let detections = detector.detect(&frame)?;
        let tracks = tracker.update(&detections);
        let active_count = tracks.iter().filter(|track| track.lost_frames == 0).count();

        if active_count > 0 {
            return Ok(Some((frame, tracks)));
        }

        scanned_frames += 1;
        if scanned_frames % 30 == 0 {
            println!("scanning video... no objects detected yet ({scanned_frames} frames)");
        }
    }
}

fn prompt_for_target(tracks: &[Track]) -> Result<Option<u32>> {
    let active_tracks = tracks
        .iter()
        .filter(|track| track.lost_frames == 0)
        .collect::<Vec<_>>();

    if active_tracks.is_empty() {
        println!("no objects detected to select");
        return Ok(None);
    }

    println!();
    println!("Detected objects:");
    for (idx, track) in active_tracks.iter().enumerate() {
        println!(
            "{}. {} conf={:.2} bbox=({:.0},{:.0},{:.0},{:.0})",
            idx + 1,
            track.class_name,
            track.confidence,
            track.bbox.x,
            track.bbox.y,
            track.bbox.w,
            track.bbox.h
        );
    }

    loop {
        print!("Choose target number to track: ");
        io::stdout().flush()?;

        let mut line = String::new();
        io::stdin().read_line(&mut line)?;
        let Ok(choice) = line.trim().parse::<usize>() else {
            println!("Please enter a number from 1 to {}.", active_tracks.len());
            continue;
        };

        if let Some(track) = active_tracks.get(choice.saturating_sub(1)) {
            println!(
                "locked target #{}: {} conf={:.2}",
                track.id, track.class_name, track.confidence
            );
            return Ok(Some(track.id));
        }

        println!("Please enter a number from 1 to {}.", active_tracks.len());
    }
}

fn select_locked_target(tracks: &[Track], locked_target_id: Option<u32>) -> Option<&Track> {
    let id = locked_target_id?;
    tracks
        .iter()
        .find(|track| track.id == id && track.lost_frames == 0)
}

fn select_auto_target(
    tracks: &[Track],
    locked_target_id: Option<u32>,
    frame_width: i32,
    frame_height: i32,
) -> Option<&Track> {
    if let Some(id) = locked_target_id {
        if let Some(track) = tracks
            .iter()
            .find(|track| track.id == id && track.lost_frames == 0)
        {
            return Some(track);
        }
    }

    let fx = frame_width as f32 * 0.5;
    let fy = frame_height as f32 * 0.5;

    tracks
        .iter()
        .filter(|track| track.lost_frames == 0)
        .min_by(|a, b| {
            let da = squared_distance(a.bbox.center(), (fx, fy));
            let db = squared_distance(b.bbox.center(), (fx, fy));
            da.total_cmp(&db)
        })
}

fn squared_distance(a: (f32, f32), b: (f32, f32)) -> f32 {
    let dx = a.0 - b.0;
    let dy = a.1 - b.1;
    dx * dx + dy * dy
}

fn print_command(target: Option<&Track>, command: &ControlCommand) {
    if let Some(target) = target {
        println!(
            "target_id={} class={} offset_x={:.1} offset_y={:.1} yaw_rate={:.3} pitch_rate={:.3} forward_cmd={:.3}",
            target.id,
            target.class_name,
            command.offset_x,
            command.offset_y,
            command.yaw_rate,
            command.pitch_rate,
            command.forward_cmd
        );
    } else {
        println!(
            "target_id=none class=none offset_x=0.0 offset_y=0.0 yaw_rate=0.000 pitch_rate=0.000 forward_cmd=0.000"
        );
    }
}
