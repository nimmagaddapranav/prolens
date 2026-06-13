"""
run_tracking.py — Phase 1 pipeline: Player detection + tracking + pose.

RT-DETR-X → court filter → ByteTrack (singles-constrained) → RTMPose (ONNX GPU).

Usage:
    python run_tracking.py --video match.mp4 --court court_config.json --compact
    python run_tracking.py --video match.mp4 --court court_config.json --no-pose
    python run_tracking.py --video match.mp4 --court court_config.json --tracks-only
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
from visualizer import Visualizer


def parse_args():
    parser = argparse.ArgumentParser(
        description="Phase 1: Player detection + tracking + pose"
    )
    parser.add_argument("--video", required=True, help="Input video path")
    parser.add_argument("--court", required=True, help="court_config.json from Phase 0")
    parser.add_argument("--output", default="output/", help="Output directory")
    parser.add_argument(
        "--model-size", default="x", choices=["l", "x"],
        help="RT-DETR model: l=large, x=extra-large (default: x)",
    )
    parser.add_argument(
        "--det-conf", type=float, default=0.5,
        help="Detection confidence threshold (default: 0.5)",
    )
    parser.add_argument(
        "--track-thresh", type=float, default=0.3,
        help="ByteTrack high threshold (default: 0.3, lower for far player)",
    )
    parser.add_argument(
        "--track-buffer", type=int, default=300,
        help="Track buffer in frames (default: 300 = 10 sec at 30fps)",
    )
    parser.add_argument(
        "--img-size", type=int, default=640,
        help="Detection input resolution (default: 640)",
    )
    parser.add_argument("--device", default="cuda:0", help="Device")
    parser.add_argument("--tracks-only", action="store_true", help="JSON only, no video")
    parser.add_argument("--max-frames", type=int, default=None, help="Process only first N frames")
    parser.add_argument("--no-pose", action="store_true", help="Skip pose estimation")
    parser.add_argument(
        "--pose-complexity", type=int, default=1, choices=[0, 1, 2],
        help="Deprecated (MediaPipe removed). Accepted but ignored.",
    )
    parser.add_argument("--compact", action="store_true", help="Compact JSON pose format")
    return parser.parse_args()


def run_pipeline(args):
    video_path = Path(args.video)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    enable_pose = not args.no_pose

    # --- Initialize ---
    print("=" * 60)
    print("Phase 1: Player Detection + Tracking + Pose")
    print("=" * 60)
    print(f"\n[Pipeline] Video: {video_path}")
    print(f"[Pipeline] Court config: {args.court}")
    print(f"[Pipeline] Model: RT-DETR-{args.model_size.upper()}")
    print(f"[Pipeline] Pose: {'ON' if enable_pose else 'OFF'}")

    # 1. Court geometry
    court = CourtGeometry(args.court)

    # 2. Detector (RT-DETR-X for maximum accuracy)
    detector = RTDETRDetector(
        model_size=args.model_size,
        conf_threshold=args.det_conf,
        img_size=args.img_size,
        device=args.device,
    )

    # 3. Video
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # 4. Tracker (tuned for singles badminton)
    tracker = PlayerTracker(
        track_high_thresh=args.track_thresh,
        track_low_thresh=0.05,
        match_thresh=0.7,
        track_buffer=args.track_buffer,
        frame_rate=fps,
    )

    # 5. Pose estimator (RTMPose-l Body8, GPU ONNX)
    _RTMPOSE_MODEL = (
        Path(__file__).parent.parent
        / "experiments/exp007_rtmpose/models/rtmpose-l_body8_256x192.onnx"
    )
    pose_estimator = None
    if enable_pose:
        pose_estimator = PoseEstimator(
            model_path=str(_RTMPOSE_MODEL),
            device=args.device.split(":")[0],  # "cuda:0" → "cuda"
        )

    # 6. Visualizer
    visualizer = Visualizer(
        court_geometry=court,
        show_court=True,
        show_skeleton=enable_pose,
    )

    print(f"\n[Video] {width}x{height} @ {fps}fps, {total_frames} frames")
    print(f"[Video] Duration: {total_frames / fps:.1f}s")

    # --- Video writer ---
    writer = None
    if not args.tracks_only:
        out_video = output_dir / f"{video_path.stem}_tracked.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_video), fourcc, fps, (width, height))
        print(f"[Output] Video: {out_video}")

    # --- Process frames ---
    max_frames = args.max_frames or total_frames
    tracks_data = {
        "metadata": {
            "video": str(video_path.name),
            "fps": fps,
            "resolution": [width, height],
            "total_frames": total_frames,
            "processed_frames": min(max_frames, total_frames),
            "det_conf": args.det_conf,
            "track_thresh": args.track_thresh,
            "track_buffer": args.track_buffer,
            "model_size": args.model_size,
            "pose_enabled": enable_pose,
            "pose_complexity": args.pose_complexity if enable_pose else None,
        },
        "frames": [],
    }

    frame_idx = 0
    det_count_total = 0
    track_count_total = 0
    pose_count_total = 0
    t_start = time.time()

    print(f"\n[Processing] Starting ({max_frames} frames) ...")
    print("-" * 60)

    while frame_idx < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        # --- Detect ---
        boxes, confs = detector.detect(frame)
        det_count_total += len(boxes)

        # --- Court filter ---
        f_boxes, f_confs, foot_points = court.filter_detections(boxes, confs)

        # --- Track ---
        players = tracker.update(f_boxes, f_confs, foot_points, court, frame.shape, frame=frame)
        track_count_total += len(players)

        # --- Pose ---
        pose_results = []
        if enable_pose and len(players) > 0:
            pose_results = pose_estimator.estimate(frame, players)
            pose_count_total += sum(1 for pr in pose_results if pr.valid)

        # --- Build frame record ---
        frame_data = {
            "frame_idx": frame_idx,
            "timestamp_sec": round(frame_idx / fps, 3),
            "raw_detections": len(boxes),
            "court_filtered": len(f_boxes),
            "players": [],
        }

        pose_by_id = {pr.track_id: pr for pr in pose_results}

        for p in players:
            player_data = {
                "track_id": p.track_id,
                "role": p.role,
                "bbox": [float(x) for x in p.bbox],
                "confidence": float(round(p.confidence, 3)),
                "foot_point": [float(x) for x in p.foot_point],
            }

            pr = pose_by_id.get(p.track_id)
            if pr and pr.valid:
                if args.compact:
                    player_data["pose"] = pr.to_compact_dict()
                else:
                    player_data["pose"] = pr.to_dict()
            elif enable_pose:
                player_data["pose"] = {"valid": False}

            frame_data["players"].append(player_data)

        tracks_data["frames"].append(frame_data)

        # --- Visualize ---
        if writer is not None:
            vis_frame = visualizer.draw_frame(frame, players, frame_idx, pose_results)
            writer.write(vis_frame)

        # --- Progress ---
        if frame_idx % 100 == 0 and frame_idx > 0:
            elapsed = time.time() - t_start
            proc_fps = frame_idx / elapsed
            eta = (max_frames - frame_idx) / proc_fps if proc_fps > 0 else 0
            near_id = far_id = "?"
            for p in players:
                if p.role == "near": near_id = p.track_id
                elif p.role == "far": far_id = p.track_id
            pose_info = ""
            if enable_pose:
                valid_poses = sum(1 for pr in pose_results if pr.valid)
                pose_info = f" | poses: {valid_poses}"
            print(
                f"  Frame {frame_idx}/{max_frames} "
                f"({proc_fps:.1f} fps, ETA: {eta:.0f}s) "
                f"| det: {len(boxes)} → court: {len(f_boxes)} "
                f"→ tracked: {len(players)} "
                f"[near=ID:{near_id} far=ID:{far_id}]{pose_info}"
            )

        if frame_idx % 1000 == 0:
            tracker.cleanup_stale_tracks()

        frame_idx += 1

    # --- Finalize ---
    elapsed = time.time() - t_start
    cap.release()
    if writer is not None:
        writer.release()
    if pose_estimator is not None:
        pose_estimator.close()

    # Save tracks JSON
    out_tracks = output_dir / f"{video_path.stem}_tracks.json"
    with open(out_tracks, "w") as f:
        json.dump(tracks_data, f, indent=2)

    # --- Summary ---
    print("-" * 60)
    print(f"\n[Done] Processed {frame_idx} frames in {elapsed:.1f}s")
    print(f"[Done] Speed: {frame_idx / elapsed:.1f} fps")
    print(f"[Done] Avg detections/frame: {det_count_total / max(frame_idx, 1):.1f}")
    print(f"[Done] Avg tracked/frame: {track_count_total / max(frame_idx, 1):.1f}")
    if enable_pose:
        print(f"[Done] Avg valid poses/frame: {pose_count_total / max(frame_idx, 1):.1f}")
    print(f"\n[Output] Tracks JSON: {out_tracks}")
    if not args.tracks_only:
        print(f"[Output] Tracked video: {output_dir / f'{video_path.stem}_tracked.mp4'}")

    # Track ID summary
    unique_tracks = set()
    for fd in tracks_data["frames"]:
        for p in fd["players"]:
            unique_tracks.add((p["track_id"], p["role"]))
    print(f"\n[Tracks] Unique track-role pairs: {len(unique_tracks)}")
    for tid, role in sorted(unique_tracks):
        frames_seen = sum(
            1 for fd in tracks_data["frames"]
            if any(p["track_id"] == tid for p in fd["players"])
        )
        print(f"  Track {tid} ({role}): {frames_seen} frames")

    # File size
    import os
    json_size = os.path.getsize(out_tracks) / (1024 * 1024)
    print(f"\n[Output] JSON size: {json_size:.1f} MB")

    print("\n" + "=" * 60)
    print("Phase 1 Complete")
    print("=" * 60)


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(args)
