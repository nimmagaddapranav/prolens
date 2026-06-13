"""
run_dashboard.py — Generates the composite analysis dashboard video
plus individual panel videos at full resolution.

Outputs:
    *_dashboard.mp4   — composite (all panels combined)
    *_birdeye.mp4     — bird's-eye court map with trails + metrics
    *_annotated.mp4   — original frame with bounding boxes
    *_masked.mp4      — masked court view with skeletons + angles

Usage:
    python run_dashboard.py --video IMG_3525.mp4 --court court_config.json

    # With player filter
    python run_dashboard.py --video IMG_3525.mp4 --court court_config.json \
        --player-config player_config.json

    # Quick preview
    python run_dashboard.py --video IMG_3525.mp4 --court court_config.json \
        --max-frames 300

    # Composite only (skip individual panel videos)
    python run_dashboard.py --video IMG_3525.mp4 --court court_config.json \
        --composite-only
"""

import argparse
import json
import time
import cv2
import numpy as np
from pathlib import Path

from court_geometry import CourtGeometry
from detector import RTDETRDetector
from tracker import PlayerTracker
from pose_estimator import PoseEstimator
from dashboard_visualizer import DashboardVisualizer


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate badminton analysis dashboard video"
    )
    parser.add_argument("--video", required=True, help="Input video path")
    parser.add_argument("--court", required=True, help="court_config.json")
    parser.add_argument("--output", default="output/", help="Output directory")
    parser.add_argument("--det-conf", type=float, default=0.5)
    parser.add_argument("--track-thresh", type=float, default=0.4)
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--pose-complexity", type=int, default=1, choices=[0, 1, 2])
    parser.add_argument(
        "--player-config", default=None,
        help="player_config.json to filter to specific player IDs",
    )
    parser.add_argument(
        "--composite-only", action="store_true",
        help="Only output the composite dashboard, skip individual panels",
    )
    return parser.parse_args()


def run_dashboard(args):
    video_path = Path(args.video)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = video_path.stem
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    print("=" * 60)
    print("Badminton Analysis Dashboard")
    print("=" * 60)

    # ─── Load player filter if provided ───
    player_ids = None
    if args.player_config:
        with open(args.player_config) as f:
            pc = json.load(f)
        pa = pc["player_assignments"]
        player_ids = {
            pa["near_player"]["track_id"]: "near",
            pa["far_player"]["track_id"]: "far",
        }
        print(f"[Filter] Near=ID {pa['near_player']['track_id']}, "
              f"Far=ID {pa['far_player']['track_id']}")

    # ─── Initialize components ───
    court = CourtGeometry(args.court)

    detector = RTDETRDetector(
        model_size="l",
        conf_threshold=args.det_conf,
        img_size=args.img_size,
        device=args.device,
    )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    tracker = PlayerTracker(
        track_high_thresh=args.track_thresh,
        track_low_thresh=0.1,
        match_thresh=0.8,
        track_buffer=fps * 2,
        frame_rate=fps,
    )

    pose_estimator = PoseEstimator(
        model_complexity=args.pose_complexity,
        min_detection_confidence=0.5,
        pad_ratio=0.15,
    )

    dashboard = DashboardVisualizer(
        court_geometry=court,
        fps=fps,
    )

    print(f"\n[Video] {width}x{height} @ {fps}fps, {total_frames} frames")

    # ─── Dry-run first frame to get panel sizes ───
    ret, first_frame = cap.read()
    if not ret:
        raise RuntimeError("Cannot read first frame")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    test_panels = dashboard.render_panels(first_frame, [], [], 0)
    # Reset metrics from dry-run
    dashboard.reset_metrics()

    # ─── Create video writers ───
    writers = {}

    # Composite
    comp_h, comp_w = test_panels["composite"].shape[:2]
    writers["composite"] = cv2.VideoWriter(
        str(output_dir / f"{stem}_dashboard.mp4"),
        fourcc, fps, (comp_w, comp_h),
    )
    print(f"[Output] {stem}_dashboard.mp4 ({comp_w}x{comp_h})")

    if not args.composite_only:
        # Bird's-eye court map
        map_h, map_w = test_panels["map"].shape[:2]
        writers["map"] = cv2.VideoWriter(
            str(output_dir / f"{stem}_birdeye.mp4"),
            fourcc, fps, (map_w, map_h),
        )
        print(f"[Output] {stem}_birdeye.mp4 ({map_w}x{map_h})")

        # Annotated original frame
        frame_h, frame_w = test_panels["frame"].shape[:2]
        writers["frame"] = cv2.VideoWriter(
            str(output_dir / f"{stem}_annotated.mp4"),
            fourcc, fps, (frame_w, frame_h),
        )
        print(f"[Output] {stem}_annotated.mp4 ({frame_w}x{frame_h})")

        # Masked court view
        mask_h, mask_w = test_panels["masked"].shape[:2]
        writers["masked"] = cv2.VideoWriter(
            str(output_dir / f"{stem}_masked.mp4"),
            fourcc, fps, (mask_w, mask_h),
        )
        print(f"[Output] {stem}_masked.mp4 ({mask_w}x{mask_h})")

    # ─── Process ───
    max_frames = args.max_frames or total_frames
    frame_idx = 0
    t_start = time.time()

    print(f"\n[Processing] {max_frames} frames ...")
    print("-" * 60)

    while frame_idx < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        # Detect
        boxes, confs = detector.detect(frame)

        # Court filter
        f_boxes, f_confs, foot_points = court.filter_detections(boxes, confs)

        # Track
        players = tracker.update(
            f_boxes, f_confs, foot_points, court, frame.shape
        )

        # Apply player filter if specified
        if player_ids is not None:
            players = [
                p for p in players if p.track_id in player_ids
            ]
            for p in players:
                if p.track_id in player_ids:
                    p.role = player_ids[p.track_id]

        # Pose
        pose_results = []
        if len(players) > 0:
            pose_results = pose_estimator.estimate(frame, players)

        # Render all panels
        panels = dashboard.render_panels(
            frame, players, pose_results, frame_idx
        )

        # Write to all video files
        writers["composite"].write(panels["composite"])
        if not args.composite_only:
            writers["map"].write(panels["map"])
            writers["frame"].write(panels["frame"])
            writers["masked"].write(panels["masked"])

        # Progress
        if frame_idx % 100 == 0 and frame_idx > 0:
            elapsed = time.time() - t_start
            proc_fps = frame_idx / elapsed
            eta = (max_frames - frame_idx) / proc_fps if proc_fps > 0 else 0
            print(
                f"  Frame {frame_idx}/{max_frames} "
                f"({proc_fps:.1f} fps, ETA: {eta:.0f}s)"
            )

        if frame_idx % 1000 == 0:
            tracker.cleanup_stale_tracks()

        frame_idx += 1

    # ─── Finalize ───
    elapsed = time.time() - t_start
    cap.release()
    for w in writers.values():
        w.release()
    pose_estimator.close()

    print("-" * 60)
    print(f"[Done] {frame_idx} frames in {elapsed:.1f}s ({frame_idx/elapsed:.1f} fps)")
    print(f"\n[Output Files]")
    print(f"  {stem}_dashboard.mp4  — composite view")
    if not args.composite_only:
        print(f"  {stem}_birdeye.mp4    — bird's-eye court map (full res)")
        print(f"  {stem}_annotated.mp4  — original + bounding boxes (full res)")
        print(f"  {stem}_masked.mp4     — court mask + skeletons (full res)")

    # Metrics summary
    print(f"\n[Player Metrics]")
    for tid, m in dashboard.metrics.items():
        print(
            f"  Player {tid} ({m.role}): "
            f"total distance = {m.cumulative_dist:.1f}m"
        )


if __name__ == "__main__":
    args = parse_args()
    run_dashboard(args)
