use std::{
    collections::HashSet,
    io::{self, Write},
};

mod config;
mod control;
mod detector;
mod optical_flow;
mod overlay;
mod tracker;
mod types;
mod video;

use anyhow::{bail, Result};
use clap::Parser;
use opencv::{core::Mat, highgui, prelude::*};

use crate::{
    config::{AppConfig, TrackerConfig},
    control::visual_servo::VisualServo,
    detector::{mock::MockDetector, yolo::YoloOnnxDetector, Detector},
    optical_flow::{flow_track_from_profile, FlowObservation, KltTargetFlow, TrackProfileView},
    tracker::simple_tracker::SimpleTracker,
    types::{BBox, ColorSignature, ControlCommand, Track},
    video::{VideoInput, VideoSource},
};

#[derive(Debug, Clone)]
struct TargetProfile {
    identity_id: u32,
    track_id: u32,
    class_name: String,
    color: ColorSignature,
    bbox: BBox,
    history: Vec<(f32, f32)>,
    last_seen_frame: u64,
    stable_anchor: Option<StableTrajectoryAnchor>,
    switch_candidate_id: Option<u32>,
    switch_candidate_hits: u32,
}

#[derive(Debug, Clone, Copy)]
struct StableTrajectoryAnchor {
    center: (f32, f32),
    bbox: BBox,
    direction: (f32, f32),
    speed: f32,
    frame_idx: u64,
}

#[derive(Debug, Clone)]
struct ObjectMemory {
    identity_id: u32,
    class_name: String,
    color: ColorSignature,
    bbox: BBox,
    history: Vec<(f32, f32)>,
    last_seen_frame: u64,
    lost_frames: u32,
    stable_anchor: Option<StableTrajectoryAnchor>,
}

#[derive(Debug, Clone)]
struct OcclusionContext {
    entry_frame: u64,
    entry_center: (f32, f32),
    direction: (f32, f32),
    bbox_diag: f32,
    ordered_identities: Vec<u32>,
    active: bool,
}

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

    #[arg(long, help = "Print occlusion/reacquire candidate diagnostics")]
    debug_tracking: bool,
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
    let mut target_flow = KltTargetFlow::default();
    let controller = VisualServo::new(config.control.clone());

    highgui::named_window("rust-uav-target-lock", highgui::WINDOW_AUTOSIZE)?;

    let mut frame_idx = 0_u64;
    let mut locked_target_id: Option<u32> = None;
    let mut target_profile: Option<TargetProfile> = None;
    let mut object_memories: Vec<ObjectMemory> = Vec::new();
    let mut occlusion_context: Option<OcclusionContext> = None;
    let mut target_missing_hits = 0_u32;
    let mut pending = None;

    if !args.auto_select {
        pending = acquire_initial_selection(&mut video, detector.as_mut(), &mut tracker)?;
        if let Some((frame, tracks)) = &pending {
            show_selection_preview(frame, tracks)?;
            locked_target_id = prompt_for_target(tracks)?;
            object_memories = ObjectMemory::from_tracks(tracks, frame_idx);
            target_profile = locked_target_id
                .and_then(|id| tracks.iter().find(|track| track.id == id))
                .map(|track| TargetProfile::from_track(track, frame_idx));
            if let Some(profile) = &target_profile {
                target_flow.seed(frame, profile.bbox, &config.tracker)?;
            }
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
            let tracks = tracker.update(&detections, &frame)?;
            (frame, tracks)
        };

        if !args.auto_select {
            update_object_memories(&mut object_memories, locked_target_id, &tracks, frame_idx);
            refresh_occlusion_context_before_select(
                &mut occlusion_context,
                target_profile.as_ref(),
                &object_memories,
                &tracks,
                frame_idx,
            );
        }

        let flow_observation = if args.auto_select {
            None
        } else {
            let profile_view = target_profile.as_ref().map(TargetProfile::flow_view);
            target_flow.track(&frame, profile_view.as_ref(), &config.tracker)?
        };
        let target = if args.auto_select {
            select_auto_target(&tracks, locked_target_id, frame.cols(), frame.rows())
        } else {
            select_profile_target(
                &tracks,
                target_profile.as_mut(),
                frame_idx,
                &config.tracker,
                flow_observation.as_ref(),
                &object_memories,
                occlusion_context.as_ref(),
                args.debug_tracking,
            )
        };
        if args.auto_select {
            locked_target_id = target.as_ref().map(|track| track.id);
        }

        if !args.auto_select {
            if target
                .as_ref()
                .map(|track| track.lost_frames == 0)
                .unwrap_or(false)
            {
                target_missing_hits = 0;
            } else {
                target_missing_hits += 1;
            }

            update_occlusion_context_after_select(
                &mut occlusion_context,
                target_profile.as_ref(),
                &object_memories,
                target.as_ref(),
                frame_idx,
                target_missing_hits,
            );

            if let (Some(id), Some(track)) = (
                locked_target_id,
                target.as_ref().filter(|track| track.lost_frames == 0),
            ) {
                update_target_memory(&mut object_memories, id, track, frame_idx);
            }
        }

        let control_target = target.as_ref().filter(|track| track.lost_frames <= 5);
        let mut command =
            controller.command_for_target(control_target, frame.cols() as f32, frame.rows() as f32);
        apply_prediction_metrics(&mut command, target_profile.as_ref(), frame_idx);

        if frame_idx % config.general.log_every_n_frames.max(1) == 0 {
            print_command(target.as_ref(), &command);
        }

        if !args.auto_select {
            if let Some(target) = target.as_ref().filter(|track| track.lost_frames == 0) {
                target_flow.seed(&frame, target.bbox, &config.tracker)?;
            }
        }

        overlay::draw_overlay(&mut frame, &tracks, target.as_ref(), &command)?;
        highgui::imshow("rust-uav-target-lock", &frame)?;

        let key = highgui::wait_key(1)?;
        if key == i32::from(b'q') || key == 27 {
            break;
        }

        frame_idx += 1;
    }

    Ok(())
}

impl TargetProfile {
    fn from_track(track: &Track, frame_idx: u64) -> Self {
        Self {
            identity_id: track.id,
            track_id: track.id,
            class_name: track.class_name.clone(),
            color: track.color,
            bbox: track.bbox,
            history: track.history.clone(),
            last_seen_frame: frame_idx,
            stable_anchor: stable_anchor_from_history(track, frame_idx),
            switch_candidate_id: None,
            switch_candidate_hits: 0,
        }
    }

    fn update(&mut self, track: &Track, frame_idx: u64) {
        self.track_id = track.id;
        self.color = self.color.blend(track.color, 0.18);
        self.bbox = track.bbox;
        self.history = track.history.clone();
        self.last_seen_frame = frame_idx;
        if let Some(anchor) = stable_anchor_from_history(track, frame_idx) {
            self.stable_anchor = Some(anchor);
        }
        self.switch_candidate_id = None;
        self.switch_candidate_hits = 0;
    }

    fn confirm_switch(&mut self, track: &Track, frame_idx: u64) {
        self.track_id = track.id;
        self.color = self.color.blend(track.color, 0.1);
        self.bbox = track.bbox;
        self.history = track.history.clone();
        self.last_seen_frame = frame_idx;
        if let Some(anchor) = stable_anchor_from_history(track, frame_idx) {
            self.stable_anchor = Some(anchor);
        }
        self.switch_candidate_id = None;
        self.switch_candidate_hits = 0;
    }

    fn update_from_flow(&mut self, flow: FlowObservation, frame_idx: u64) {
        self.bbox = flow.bbox;
        self.last_seen_frame = frame_idx;
        self.switch_candidate_id = None;
        self.switch_candidate_hits = 0;
        self.history.push(flow.bbox.center());
        if self.history.len() > 10 {
            self.history.remove(0);
        }
    }

    fn observe_switch_candidate(&mut self, track_id: u32) {
        if self.switch_candidate_id == Some(track_id) {
            self.switch_candidate_hits += 1;
        } else {
            self.switch_candidate_id = Some(track_id);
            self.switch_candidate_hits = 1;
        }
    }

    fn expected_center(&self) -> (f32, f32) {
        if let Some(anchor) = self.stable_anchor {
            let frames_since_anchor = self.last_seen_frame.saturating_sub(anchor.frame_idx) as f32;
            let lookahead = frames_since_anchor.clamp(1.0, 18.0);
            return (
                anchor.center.0 + anchor.direction.0 * lookahead,
                anchor.center.1 + anchor.direction.1 * lookahead,
            );
        }

        let Some(last) = self.history.last().copied() else {
            return self.bbox.center();
        };
        let dir = trajectory_direction(&self.history);
        (last.0 + dir.0, last.1 + dir.1)
    }

    fn flow_view(&self) -> TrackProfileView {
        TrackProfileView {
            direction: profile_direction(self),
        }
    }
}

impl ObjectMemory {
    fn from_tracks(tracks: &[Track], frame_idx: u64) -> Vec<Self> {
        tracks
            .iter()
            .filter(|track| track.lost_frames == 0)
            .map(|track| Self::from_track(track, frame_idx))
            .collect()
    }

    fn from_track(track: &Track, frame_idx: u64) -> Self {
        Self {
            identity_id: track.id,
            class_name: track.class_name.clone(),
            color: track.color,
            bbox: track.bbox,
            history: track.history.clone(),
            last_seen_frame: frame_idx,
            lost_frames: 0,
            stable_anchor: stable_anchor_from_history(track, frame_idx),
        }
    }

    fn update(&mut self, track: &Track, frame_idx: u64) {
        self.color = self.color.blend(track.color, 0.16);
        self.bbox = track.bbox;
        self.history = track.history.clone();
        self.last_seen_frame = frame_idx;
        self.lost_frames = 0;
        if let Some(anchor) = stable_anchor_from_observation(self.bbox, &self.history, 0, frame_idx)
        {
            self.stable_anchor = Some(anchor);
        }
    }

    fn mark_lost(&mut self) {
        self.lost_frames += 1;
    }

    fn direction(&self) -> (f32, f32) {
        self.stable_anchor
            .map(|anchor| anchor.direction)
            .unwrap_or_else(|| trajectory_direction(&self.history))
    }

    fn expected_center(&self, frame_idx: u64) -> (f32, f32) {
        if let Some(anchor) = self.stable_anchor {
            return projected_anchor_center(anchor, frame_idx);
        }

        let center = self
            .history
            .last()
            .copied()
            .unwrap_or_else(|| self.bbox.center());
        let direction = trajectory_direction(&self.history);
        (center.0 + direction.0, center.1 + direction.1)
    }
}

impl OcclusionContext {
    fn from_profile_and_memories(
        profile: &TargetProfile,
        memories: &[ObjectMemory],
        frame_idx: u64,
        active: bool,
    ) -> Option<Self> {
        let direction = profile_direction(profile);
        if vector_magnitude(direction) < 1.0 {
            return None;
        }

        let entry_center = profile_anchor_center(profile);
        let bbox = profile_anchor_bbox(profile);
        let bbox_diag = bbox.w.hypot(bbox.h).max(1.0);
        let dir = normalize(direction);
        let corridor_limit = (bbox_diag * 3.2).clamp(45.0, 140.0);
        let mut ordered = memories
            .iter()
            .filter(|memory| memory.class_name == profile.class_name && memory.lost_frames <= 90)
            .filter_map(|memory| {
                let center = memory
                    .history
                    .last()
                    .copied()
                    .unwrap_or_else(|| memory.bbox.center());
                let rel = (center.0 - entry_center.0, center.1 - entry_center.1);
                let progress = dot(rel, dir);
                let lateral =
                    vector_magnitude((rel.0 - dir.0 * progress, rel.1 - dir.1 * progress));
                let motion = memory.direction();
                let same_direction = memory.identity_id == profile.identity_id
                    || vector_magnitude(motion) < 1.0
                    || direction_similarity(direction, motion) >= 0.55;

                if lateral <= corridor_limit && same_direction {
                    Some((memory.identity_id, progress))
                } else {
                    None
                }
            })
            .collect::<Vec<_>>();

        if !ordered
            .iter()
            .any(|(identity_id, _)| *identity_id == profile.identity_id)
        {
            ordered.push((profile.identity_id, 0.0));
        }

        ordered.sort_by(|a, b| b.1.total_cmp(&a.1));
        ordered.dedup_by_key(|(identity_id, _)| *identity_id);

        if ordered.len() < 2 {
            return None;
        }

        Some(Self {
            entry_frame: frame_idx,
            entry_center,
            direction,
            bbox_diag,
            ordered_identities: ordered
                .into_iter()
                .map(|(identity_id, _)| identity_id)
                .collect(),
            active,
        })
    }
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
        let tracks = tracker.update(&detections, &frame)?;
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

fn show_selection_preview(frame: &Mat, tracks: &[Track]) -> Result<()> {
    let mut preview = frame.clone();
    overlay::draw_selection_overlay(&mut preview, tracks)?;
    highgui::imshow("rust-uav-target-lock", &preview)?;
    highgui::wait_key(500)?;
    println!("Selection preview is shown in the video window.");
    Ok(())
}

fn refresh_occlusion_context_before_select(
    context: &mut Option<OcclusionContext>,
    profile: Option<&TargetProfile>,
    memories: &[ObjectMemory],
    tracks: &[Track],
    frame_idx: u64,
) {
    let Some(profile) = profile else {
        *context = None;
        return;
    };

    if context.as_ref().map(|ctx| ctx.active).unwrap_or(false) {
        return;
    }

    let target_visible_by_track_id = tracks.iter().any(|track| {
        track.id == profile.track_id
            && track.class_name == profile.class_name
            && track.lost_frames == 0
    });

    if target_visible_by_track_id {
        if let Some(next) =
            OcclusionContext::from_profile_and_memories(profile, memories, frame_idx, false)
        {
            *context = Some(next);
        }
    }
}

fn update_occlusion_context_after_select(
    context: &mut Option<OcclusionContext>,
    profile: Option<&TargetProfile>,
    memories: &[ObjectMemory],
    target: Option<&Track>,
    frame_idx: u64,
    missing_hits: u32,
) {
    let Some(profile) = profile else {
        return;
    };

    if target.map(|track| track.lost_frames == 0).unwrap_or(false) {
        if let Some(next) =
            OcclusionContext::from_profile_and_memories(profile, memories, frame_idx, false)
        {
            *context = Some(next);
        } else if let Some(ctx) = context.as_mut() {
            ctx.active = false;
        }
        return;
    }

    if context.as_ref().map(|ctx| ctx.active).unwrap_or(false) {
        return;
    }

    if missing_hits < 6 {
        return;
    }

    if let Some(ctx) = context.as_mut() {
        ctx.active = true;
        ctx.entry_frame = frame_idx;
    } else {
        *context = OcclusionContext::from_profile_and_memories(profile, memories, frame_idx, true);
    }
}

fn update_object_memories(
    memories: &mut [ObjectMemory],
    target_identity_id: Option<u32>,
    tracks: &[Track],
    frame_idx: u64,
) {
    let mut used_tracks = HashSet::new();

    for memory in memories.iter_mut() {
        if Some(memory.identity_id) == target_identity_id {
            continue;
        }

        let best = tracks
            .iter()
            .enumerate()
            .filter(|(idx, track)| !used_tracks.contains(idx) && track.lost_frames == 0)
            .filter_map(|(idx, track)| {
                memory_match_score(memory, track, frame_idx).map(|score| (idx, track, score))
            })
            .min_by(|a, b| a.2.total_cmp(&b.2));

        if let Some((idx, track, score)) = best {
            if score <= 1.15 {
                memory.update(track, frame_idx);
                used_tracks.insert(idx);
                continue;
            }
        }

        memory.mark_lost();
    }
}

fn update_target_memory(
    memories: &mut [ObjectMemory],
    target_identity_id: u32,
    track: &Track,
    frame_idx: u64,
) {
    if let Some(memory) = memories
        .iter_mut()
        .find(|memory| memory.identity_id == target_identity_id)
    {
        memory.update(track, frame_idx);
    }
}

fn belongs_to_other_memory(
    target_identity_id: u32,
    track: &Track,
    memories: &[ObjectMemory],
    frame_idx: u64,
) -> bool {
    let target_score = memories
        .iter()
        .find(|memory| memory.identity_id == target_identity_id)
        .and_then(|memory| memory_match_score(memory, track, frame_idx));

    memories
        .iter()
        .filter(|memory| memory.identity_id != target_identity_id)
        .filter(|memory| memory.lost_frames <= 60 && memory.class_name == track.class_name)
        .filter_map(|memory| memory_match_score(memory, track, frame_idx))
        .any(|other_score| {
            if let Some(target_score) = target_score {
                other_score <= 0.95 && other_score + 0.2 < target_score
            } else {
                other_score <= 0.8
            }
        })
}

fn memory_match_score(memory: &ObjectMemory, track: &Track, frame_idx: u64) -> Option<f32> {
    if memory.class_name != track.class_name || track.lost_frames != 0 {
        return None;
    }

    let expected_center = memory.expected_center(frame_idx);
    let center = track.bbox.center();
    let bbox_diag = memory.bbox.w.hypot(memory.bbox.h).max(1.0);
    let age = frame_idx.saturating_sub(memory.last_seen_frame) as f32;
    let radius = (bbox_diag * (1.45 + age * 0.03)).clamp(24.0, 110.0);
    let distance = center_distance(expected_center, center);
    if distance > radius * 1.8 {
        return None;
    }

    let direction = memory.direction();
    let direction_speed = vector_magnitude(direction);
    let candidate_motion = if track.history.len() >= 2 {
        track_direction(track)
    } else {
        let last_center = memory
            .history
            .last()
            .copied()
            .unwrap_or_else(|| memory.bbox.center());
        (center.0 - last_center.0, center.1 - last_center.1)
    };
    let candidate_speed = vector_magnitude(candidate_motion);
    let direction_penalty = if direction_speed >= 1.0 && candidate_speed >= 0.8 {
        let similarity = direction_similarity(direction, candidate_motion);
        if similarity < 0.38 {
            return None;
        }
        1.0 - similarity
    } else {
        0.25
    };

    let size_score = size_difference(memory.bbox, track.bbox).min(2.0);
    let color_score = memory.color.distance(track.color).min(2.0);
    let same_id_bonus = if track.id == memory.identity_id {
        -0.18
    } else {
        0.0
    };

    Some(
        (distance / radius).min(3.0) * 0.62
            + direction_penalty * 0.28
            + size_score * 0.16
            + color_score * 0.08
            + same_id_bonus,
    )
}

fn passes_occlusion_order(
    target_identity_id: u32,
    track: &Track,
    tracks: &[Track],
    context: Option<&OcclusionContext>,
    frame_idx: u64,
) -> bool {
    let Some(context) = context else {
        return true;
    };
    if !context.active || context.ordered_identities.len() < 2 || track.lost_frames != 0 {
        return true;
    }

    if frame_idx.saturating_sub(context.entry_frame) > 90 {
        return true;
    }

    let Some(target_rank) = context
        .ordered_identities
        .iter()
        .position(|identity_id| *identity_id == target_identity_id)
    else {
        return true;
    };

    if target_rank == 0 {
        return true;
    }

    let mut exit_candidates = tracks
        .iter()
        .filter(|candidate| {
            candidate.lost_frames == 0
                && candidate.class_name == track.class_name
                && in_occlusion_exit_corridor(context, candidate.bbox.center())
        })
        .map(|candidate| {
            (
                candidate.id,
                dot(
                    (
                        candidate.bbox.center().0 - context.entry_center.0,
                        candidate.bbox.center().1 - context.entry_center.1,
                    ),
                    normalize(context.direction),
                ),
            )
        })
        .collect::<Vec<_>>();

    if exit_candidates.len() <= target_rank {
        return false;
    }

    exit_candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
    exit_candidates
        .get(target_rank)
        .map(|(track_id, _)| *track_id == track.id)
        .unwrap_or(false)
}

fn in_occlusion_exit_corridor(context: &OcclusionContext, center: (f32, f32)) -> bool {
    let direction = normalize(context.direction);
    let rel = (
        center.0 - context.entry_center.0,
        center.1 - context.entry_center.1,
    );
    let progress = dot(rel, direction);
    let lateral = vector_magnitude((
        rel.0 - direction.0 * progress,
        rel.1 - direction.1 * progress,
    ));
    let max_backward = -context.bbox_diag * 0.75;
    let max_lateral = (context.bbox_diag * 3.5).clamp(55.0, 160.0);

    progress >= max_backward && lateral <= max_lateral
}

fn select_occlusion_exit_target<'a>(
    profile: &TargetProfile,
    tracks: &'a [Track],
    context: Option<&OcclusionContext>,
    frame_idx: u64,
    debug_tracking: bool,
) -> Option<&'a Track> {
    let Some(context) = context else {
        return None;
    };
    if !context.active || frame_idx.saturating_sub(context.entry_frame) > 90 {
        if debug_tracking && frame_idx % 5 == 0 {
            println!(
                "debug_tracking frame={} occlusion_exit inactive_or_expired active={} age={} tracks={}",
                frame_idx,
                context.active,
                frame_idx.saturating_sub(context.entry_frame),
                tracks.len()
            );
        }
        return None;
    }

    let Some(target_rank) = context
        .ordered_identities
        .iter()
        .position(|identity_id| *identity_id == profile.identity_id)
    else {
        return None;
    };
    let direction = normalize(context.direction);
    let min_exit_progress = (context.bbox_diag * 2.0).clamp(32.0, 90.0);
    let mut exit_candidates = Vec::new();

    if debug_tracking && frame_idx % 5 == 0 {
        println!(
            "debug_tracking frame={} occlusion_exit active age={} order={:?} target_rank={} entry=({:.1},{:.1}) dir=({:.2},{:.2}) bbox_diag={:.1} min_progress={:.1}",
            frame_idx,
            frame_idx.saturating_sub(context.entry_frame),
            context.ordered_identities,
            target_rank,
            context.entry_center.0,
            context.entry_center.1,
            context.direction.0,
            context.direction.1,
            context.bbox_diag,
            min_exit_progress
        );
    }

    for track in tracks
        .iter()
        .filter(|track| track.lost_frames == 0 && track.class_name == profile.class_name)
    {
        let center = track.bbox.center();
        let rel = (
            center.0 - context.entry_center.0,
            center.1 - context.entry_center.1,
        );
        let progress = dot(rel, direction);
        let lateral = vector_magnitude((
            rel.0 - direction.0 * progress,
            rel.1 - direction.1 * progress,
        ));
        let in_corridor = in_occlusion_exit_corridor(context, center);
        let candidate_motion = track_direction(track);
        let candidate_speed = vector_magnitude(candidate_motion);
        let dir_similarity = if candidate_speed >= 0.8 {
            direction_similarity(context.direction, candidate_motion)
        } else {
            0.5
        };

        let direction_reliable = track.observed_frames >= 3 && candidate_speed < 40.0;
        let reject_reason = if !in_corridor {
            Some("corridor")
        } else if progress < min_exit_progress {
            Some("progress")
        } else if direction_reliable && candidate_speed >= 0.8 && dir_similarity < 0.55 {
            Some("direction")
        } else {
            None
        };

        if debug_tracking && frame_idx % 5 == 0 {
            println!(
                "debug_tracking frame={} exit_candidate track={} conf={:.2} center=({:.1},{:.1}) progress={:.1} lateral={:.1} speed={:.1} dir_sim={:.2} observed={} reject={}",
                frame_idx,
                track.id,
                track.confidence,
                center.0,
                center.1,
                progress,
                lateral,
                candidate_speed,
                dir_similarity,
                track.observed_frames,
                reject_reason.unwrap_or("none")
            );
        }

        if reject_reason.is_none() {
            exit_candidates.push((track, progress));
        }
    }

    if exit_candidates.len() <= target_rank {
        if debug_tracking && frame_idx % 5 == 0 {
            println!(
                "debug_tracking frame={} occlusion_exit reject=rank candidates={} target_rank={}",
                frame_idx,
                exit_candidates.len(),
                target_rank
            );
        }
        return None;
    }

    exit_candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
    let selected = exit_candidates.get(target_rank).map(|(track, _)| *track);
    if debug_tracking && frame_idx % 5 == 0 {
        if let Some(track) = selected {
            println!(
                "debug_tracking frame={} occlusion_exit selected_track={} rank={}",
                frame_idx, track.id, target_rank
            );
        }
    }
    selected
}

fn select_profile_target(
    tracks: &[Track],
    profile: Option<&mut TargetProfile>,
    frame_idx: u64,
    tracker_config: &TrackerConfig,
    flow: Option<&FlowObservation>,
    memories: &[ObjectMemory],
    occlusion_context: Option<&OcclusionContext>,
    debug_tracking: bool,
) -> Option<Track> {
    let profile = profile?;
    if let Some(exit_target) = select_occlusion_exit_target(
        profile,
        tracks,
        occlusion_context,
        frame_idx,
        debug_tracking,
    ) {
        profile.confirm_switch(exit_target, frame_idx);
        return Some(exit_target.clone());
    }

    let current = tracks
        .iter()
        .find(|track| track.id == profile.track_id && track.class_name == profile.class_name);
    let current_score = current
        .filter(|track| {
            track.lost_frames == 0
                && passes_identity_gates(profile, track, frame_idx, tracker_config, flow)
                && !belongs_to_other_memory(profile.identity_id, track, memories, frame_idx)
                && passes_occlusion_order(
                    profile.identity_id,
                    track,
                    tracks,
                    occlusion_context,
                    frame_idx,
                )
        })
        .map(|track| target_reacquire_score(profile, track, frame_idx, tracker_config, flow));

    let mut best_switch: Option<(&Track, f32)> = None;
    if profile_direction_ready(profile, tracker_config) {
        for track in tracks.iter().filter(|track| {
            track.class_name == profile.class_name
                && track.id != profile.track_id
                && track.lost_frames == 0
        }) {
            if !passes_identity_gates(profile, track, frame_idx, tracker_config, flow) {
                continue;
            }
            if belongs_to_other_memory(profile.identity_id, track, memories, frame_idx) {
                continue;
            }
            if !passes_occlusion_order(
                profile.identity_id,
                track,
                tracks,
                occlusion_context,
                frame_idx,
            ) {
                continue;
            }

            let score = target_reacquire_score(profile, track, frame_idx, tracker_config, flow);
            if score <= 0.9
                && best_switch
                    .map(|(_, best_score)| score < best_score)
                    .unwrap_or(true)
            {
                best_switch = Some((track, score));
            }
        }
    }

    if let Some((candidate, candidate_score)) = best_switch {
        let should_consider_switch = current_score
            .map(|score| candidate_score + tracker_config.switch_margin < score)
            .unwrap_or(true);

        if should_consider_switch {
            profile.observe_switch_candidate(candidate.id);
            if profile.switch_candidate_hits >= tracker_config.switch_confirm_frames {
                profile.confirm_switch(candidate, frame_idx);
                return Some(candidate.clone());
            }
        } else {
            profile.switch_candidate_id = None;
            profile.switch_candidate_hits = 0;
        }
    }

    if let Some(track) = current {
        if track.lost_frames == 0 {
            if passes_identity_gates(profile, track, frame_idx, tracker_config, flow)
                && !belongs_to_other_memory(profile.identity_id, track, memories, frame_idx)
                && passes_occlusion_order(
                    profile.identity_id,
                    track,
                    tracks,
                    occlusion_context,
                    frame_idx,
                )
            {
                profile.update(track, frame_idx);
                return Some(track.clone());
            }
            if let Some(flow) = flow {
                let target = flow_track_from_profile(
                    profile.track_id,
                    &profile.class_name,
                    profile.color,
                    &profile.history,
                    *flow,
                );
                profile.update_from_flow(*flow, frame_idx);
                return Some(target);
            }
            return None;
        }
        if let Some(flow) = flow {
            let target = flow_track_from_profile(
                profile.track_id,
                &profile.class_name,
                profile.color,
                &profile.history,
                *flow,
            );
            profile.update_from_flow(*flow, frame_idx);
            return Some(target);
        }
        return Some(track.clone());
    }

    if let Some(flow) = flow {
        let target = flow_track_from_profile(
            profile.track_id,
            &profile.class_name,
            profile.color,
            &profile.history,
            *flow,
        );
        profile.update_from_flow(*flow, frame_idx);
        return Some(target);
    }

    None
}

fn profile_direction_ready(profile: &TargetProfile, tracker_config: &TrackerConfig) -> bool {
    profile
        .stable_anchor
        .map(|anchor| anchor.speed >= 1.0)
        .unwrap_or(false)
        || (profile.history.len() >= tracker_config.min_locked_history_for_switch
            && vector_magnitude(trajectory_direction(&profile.history)) >= 1.0)
}

fn passes_identity_gates(
    profile: &TargetProfile,
    track: &Track,
    frame_idx: u64,
    tracker_config: &TrackerConfig,
    flow: Option<&FlowObservation>,
) -> bool {
    let target_dir = profile_direction(profile);
    let candidate_dir = track_direction(track);
    let target_speed = vector_magnitude(target_dir);
    let candidate_speed = vector_magnitude(candidate_dir);
    let anchor_bbox = profile_anchor_bbox(profile);
    let bbox_diag = anchor_bbox.w.hypot(anchor_bbox.h).max(1.0);
    let last_center = profile_anchor_center(profile);
    let candidate_center = track.bbox.center();
    let distance = center_distance(last_center, candidate_center);
    let distance_gate = (bbox_diag * tracker_config.reacquire_radius_bbox_ratio).clamp(28.0, 95.0);
    let candidate_step = (
        candidate_center.0 - last_center.0,
        candidate_center.1 - last_center.1,
    );

    if let Some(flow) = flow {
        let flow_center = flow.bbox.center();
        let flow_gate =
            (bbox_diag * tracker_config.optical_flow_anchor_bbox_ratio).clamp(18.0, 50.0);
        if center_distance(flow_center, candidate_center) > flow_gate {
            return false;
        }

        let flow_step = (flow.dx, flow.dy);
        if vector_magnitude(flow_step) >= 1.0
            && vector_magnitude(candidate_step) >= 1.0
            && direction_similarity(flow_step, candidate_step)
                < tracker_config.min_direction_similarity.min(0.62)
        {
            return false;
        }
    }

    if let Some(anchor) = profile.stable_anchor {
        let anchor_to_candidate = (
            candidate_center.0 - anchor.center.0,
            candidate_center.1 - anchor.center.1,
        );
        let anchor_progress = dot(anchor_to_candidate, normalize(anchor.direction));

        if target_speed >= 1.0 {
            let expected_progress = expected_anchor_progress(anchor, frame_idx);
            let progress_error = anchor_progress - expected_progress;
            let max_ahead_gap = (bbox_diag * 1.65).clamp(28.0, 70.0);
            let max_teleport_gap = (bbox_diag * 3.0).clamp(55.0, 140.0);
            let expected_center = projected_anchor_center(anchor, frame_idx);

            if progress_error > max_ahead_gap {
                return false;
            }

            if center_distance(expected_center, candidate_center) > max_teleport_gap {
                return false;
            }

            let reverse_margin = if track.id == profile.track_id {
                0.55
            } else {
                0.2
            };
            if anchor_progress < -reverse_margin * bbox_diag {
                return false;
            }

            let corridor_limit = (bbox_diag * 1.35).clamp(24.0, 55.0);
            if trajectory_corridor_distance_from_anchor(anchor, candidate_center) > corridor_limit {
                return false;
            }

            if candidate_speed >= 0.8
                && direction_similarity(anchor.direction, candidate_dir)
                    < tracker_config.min_direction_similarity.max(0.72)
            {
                return false;
            }

            if vector_magnitude(anchor_to_candidate) >= 1.0
                && direction_similarity(anchor.direction, anchor_to_candidate)
                    < tracker_config.min_direction_similarity.min(0.6)
                && distance > bbox_diag * 0.8
            {
                return false;
            }
        }
    }

    if !profile_direction_ready(profile, tracker_config) {
        let bootstrap_gate =
            (bbox_diag * tracker_config.bootstrap_max_jump_bbox_ratio).clamp(18.0, 45.0);
        if target_speed >= 1.0 {
            if vector_magnitude(candidate_step) >= 1.0
                && direction_similarity(target_dir, candidate_step)
                    < tracker_config.min_direction_similarity.min(0.58)
            {
                return false;
            }
        }
        return distance <= bootstrap_gate;
    }

    if distance > distance_gate * 1.4 {
        return false;
    }

    if distance > distance_gate && track.id == profile.track_id && track.lost_frames == 0 {
        return false;
    }

    if target_speed >= 1.0 {
        let is_current_track = track.id == profile.track_id;
        if !is_current_track && (track.history.len() < 3 || candidate_speed < 0.8) {
            return false;
        }

        let candidate_motion = if candidate_speed >= 0.8 {
            candidate_dir
        } else {
            (
                candidate_center.0 - last_center.0,
                candidate_center.1 - last_center.1,
            )
        };
        let similarity = direction_similarity(target_dir, candidate_motion);
        if similarity < tracker_config.min_direction_similarity {
            return false;
        }

        let progress = dot(candidate_step, normalize(target_dir));

        if progress < -0.25 * bbox_diag {
            return false;
        }
    }

    true
}

fn target_reacquire_score(
    profile: &TargetProfile,
    track: &Track,
    frame_idx: u64,
    tracker_config: &TrackerConfig,
    flow: Option<&FlowObservation>,
) -> f32 {
    let age = frame_idx.saturating_sub(profile.last_seen_frame) as f32;
    let expected_center = profile.expected_center();
    let last_center = profile_anchor_center(profile);
    let center = track.bbox.center();
    let bbox_diag = profile_anchor_bbox(profile)
        .w
        .hypot(profile_anchor_bbox(profile).h)
        .max(1.0);
    let radius =
        (bbox_diag * (tracker_config.reacquire_radius_bbox_ratio + age * 0.03)).clamp(28.0, 95.0);
    let last_distance_score = (center_distance(last_center, center) / radius).min(3.0);
    let expected_distance_score = (center_distance(expected_center, center) / radius).min(3.0);
    let flow_anchor_score = flow
        .map(|flow| (center_distance(flow.bbox.center(), center) / radius).min(3.0))
        .unwrap_or(0.0);
    let corridor_score = trajectory_corridor_distance(&profile.history, center, radius).min(3.0);
    let direction_penalty =
        1.0 - direction_similarity(profile_direction(profile), track_direction(track));
    let opposite_direction_penalty = profile
        .stable_anchor
        .map(|anchor| {
            let step_from_anchor = (center.0 - anchor.center.0, center.1 - anchor.center.1);
            1.0 - direction_similarity(anchor.direction, step_from_anchor)
        })
        .unwrap_or(0.0)
        .max(direction_penalty);
    let ahead_penalty = profile
        .stable_anchor
        .map(|anchor| {
            let dir = normalize(anchor.direction);
            let progress = dot(
                (center.0 - anchor.center.0, center.1 - anchor.center.1),
                dir,
            );
            let expected = expected_anchor_progress(anchor, frame_idx);
            let progress_error = progress - expected;
            let max_ahead_gap = (bbox_diag * 1.65).clamp(28.0, 70.0);
            (progress_error.max(0.0) / max_ahead_gap).min(3.0)
        })
        .unwrap_or(0.0);
    let size_score = size_difference(profile.bbox, track.bbox).min(2.0);
    let color_score = profile.color.distance(track.color).min(2.0);
    let lost_penalty = track.lost_frames as f32 * 0.04;
    let same_id_bonus = if track.id == profile.track_id {
        -0.18
    } else {
        0.0
    };

    last_distance_score * 0.32
        + expected_distance_score * 0.1
        + flow_anchor_score * 0.32
        + corridor_score * 0.1
        + direction_penalty * 0.1
        + opposite_direction_penalty * 0.18
        + ahead_penalty * 0.35
        + size_score * 0.16
        + color_score * 0.06
        + lost_penalty
        + same_id_bonus
}

fn stable_anchor_from_history(track: &Track, frame_idx: u64) -> Option<StableTrajectoryAnchor> {
    stable_anchor_from_observation(track.bbox, &track.history, track.lost_frames, frame_idx)
}

fn stable_anchor_from_observation(
    bbox: BBox,
    history: &[(f32, f32)],
    lost_frames: u32,
    frame_idx: u64,
) -> Option<StableTrajectoryAnchor> {
    const MIN_ANCHOR_HISTORY: usize = 5;

    if lost_frames != 0 || history.len() < MIN_ANCHOR_HISTORY {
        return None;
    }

    let direction = trajectory_direction(history);
    let speed = vector_magnitude(direction);
    if speed < 0.8 {
        return None;
    }

    let recent = &history[history.len().saturating_sub(MIN_ANCHOR_HISTORY)..];
    if !trajectory_is_stable(recent, direction, bbox) {
        return None;
    }

    Some(StableTrajectoryAnchor {
        center: *history.last().unwrap_or(&bbox.center()),
        bbox,
        direction,
        speed,
        frame_idx,
    })
}

fn trajectory_is_stable(history: &[(f32, f32)], direction: (f32, f32), bbox: BBox) -> bool {
    if history.len() < 3 {
        return false;
    }

    let bbox_diag = bbox.w.hypot(bbox.h).max(1.0);
    let max_reverse_step = -0.2 * bbox_diag;
    let max_lateral_step = (bbox_diag * 1.15).clamp(18.0, 50.0);
    let dir = normalize(direction);

    for pair in history.windows(2) {
        let step = (pair[1].0 - pair[0].0, pair[1].1 - pair[0].1);
        if vector_magnitude(step) < 0.5 {
            continue;
        }

        let progress = dot(step, dir);
        if progress < max_reverse_step {
            return false;
        }

        let lateral = (step.0 - dir.0 * progress, step.1 - dir.1 * progress);
        if vector_magnitude(lateral) > max_lateral_step {
            return false;
        }
    }

    true
}

fn profile_direction(profile: &TargetProfile) -> (f32, f32) {
    profile
        .stable_anchor
        .map(|anchor| anchor.direction)
        .unwrap_or_else(|| trajectory_direction(&profile.history))
}

fn profile_anchor_center(profile: &TargetProfile) -> (f32, f32) {
    profile
        .stable_anchor
        .map(|anchor| anchor.center)
        .or_else(|| profile.history.last().copied())
        .unwrap_or_else(|| profile.bbox.center())
}

fn profile_anchor_bbox(profile: &TargetProfile) -> BBox {
    profile
        .stable_anchor
        .map(|anchor| anchor.bbox)
        .unwrap_or(profile.bbox)
}

fn expected_anchor_progress(anchor: StableTrajectoryAnchor, frame_idx: u64) -> f32 {
    let age = frame_idx.saturating_sub(anchor.frame_idx) as f32;
    anchor.speed * age.clamp(1.0, 45.0)
}

fn projected_anchor_center(anchor: StableTrajectoryAnchor, frame_idx: u64) -> (f32, f32) {
    let dir = normalize(anchor.direction);
    let progress = expected_anchor_progress(anchor, frame_idx);
    (
        anchor.center.0 + dir.0 * progress,
        anchor.center.1 + dir.1 * progress,
    )
}

fn trajectory_corridor_distance_from_anchor(
    anchor: StableTrajectoryAnchor,
    point: (f32, f32),
) -> f32 {
    let dir = normalize(anchor.direction);
    let from_anchor = (point.0 - anchor.center.0, point.1 - anchor.center.1);
    let progress = dot(from_anchor, dir);
    let projection = (
        anchor.center.0 + dir.0 * progress.max(0.0),
        anchor.center.1 + dir.1 * progress.max(0.0),
    );
    center_distance(projection, point)
}

fn select_auto_target(
    tracks: &[Track],
    locked_target_id: Option<u32>,
    frame_width: i32,
    frame_height: i32,
) -> Option<Track> {
    if let Some(id) = locked_target_id {
        if let Some(track) = tracks.iter().find(|track| track.id == id) {
            return Some(track.clone());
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
        .cloned()
}

fn squared_distance(a: (f32, f32), b: (f32, f32)) -> f32 {
    let dx = a.0 - b.0;
    let dy = a.1 - b.1;
    dx * dx + dy * dy
}

fn center_distance(a: (f32, f32), b: (f32, f32)) -> f32 {
    squared_distance(a, b).sqrt()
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

fn track_direction(track: &Track) -> (f32, f32) {
    if track.history.len() >= 2 {
        trajectory_direction(&track.history)
    } else {
        (track.velocity_x, track.velocity_y)
    }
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

fn trajectory_corridor_distance(history: &[(f32, f32)], point: (f32, f32), scale: f32) -> f32 {
    if history.len() < 2 {
        return 1.0;
    }

    let a = history[history.len().saturating_sub(2)];
    let b = *history.last().unwrap_or(&a);
    let ab = (b.0 - a.0, b.1 - a.1);
    let ap = (point.0 - a.0, point.1 - a.1);
    let len_sq = ab.0 * ab.0 + ab.1 * ab.1;
    if len_sq < 1.0 {
        return center_distance(b, point) / scale.max(1.0);
    }

    let t = ((ap.0 * ab.0 + ap.1 * ab.1) / len_sq).clamp(0.0, 2.5);
    let projection = (a.0 + ab.0 * t, a.1 + ab.1 * t);
    center_distance(projection, point) / scale.max(1.0)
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

fn apply_prediction_metrics(
    command: &mut ControlCommand,
    profile: Option<&TargetProfile>,
    frame_idx: u64,
) {
    command.predicted_speed = profile.map(profile_speed).unwrap_or(0.0);
    command.predicted_distance = profile
        .and_then(|profile| {
            profile
                .stable_anchor
                .map(|anchor| expected_anchor_progress(anchor, frame_idx))
        })
        .unwrap_or(0.0);
}

fn print_command(target: Option<&Track>, command: &ControlCommand) {
    if let Some(target) = target {
        println!(
            "target_id={} class={} offset_x={:.1} offset_y={:.1} yaw_rate={:.3} pitch_rate={:.3} forward_cmd={:.3} predicted_speed={:.2} predicted_distance={:.1}",
            target.id,
            target.class_name,
            command.offset_x,
            command.offset_y,
            command.yaw_rate,
            command.pitch_rate,
            command.forward_cmd,
            command.predicted_speed,
            command.predicted_distance
        );
    } else {
        println!(
            "target_id=none class=none offset_x=0.0 offset_y=0.0 yaw_rate=0.000 pitch_rate=0.000 forward_cmd=0.000 predicted_speed={:.2} predicted_distance={:.1}",
            command.predicted_speed,
            command.predicted_distance
        );
    }
}

fn profile_speed(profile: &TargetProfile) -> f32 {
    profile
        .stable_anchor
        .map(|anchor| anchor.speed)
        .unwrap_or_else(|| vector_magnitude(trajectory_direction(&profile.history)))
}
