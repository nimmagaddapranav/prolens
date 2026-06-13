"""
run_dashboard.py — Generate dashboard videos from pre-filtered tracks JSON.

Reads player positions + poses directly from *_tracks_players.json.
No re-detection, no re-tracking → consistent IDs, much faster.

Outputs:
    *_dashboard.mp4   — composite (all panels)
    *_birdeye.mp4     — bird's-eye court map
    *_annotated.mp4   — original frame + bounding boxes + skeletons
    *_masked.mp4      — masked court + skeletons + angles

Usage:
    python run_dashboard.py --video ../IMG_3525.mp4 \
        --tracks output/IMG_3525_tracks_players.json \
        --court ../phase0/court_config.json
"""

import argparse
import json
import time
import cv2
import numpy as np
from pathlib import Path
from dataclasses import dataclass

from court_geometry import CourtGeometry
from dashboard_visualizer import DashboardVisualizer


@dataclass
class SimplePlayer:
    """Lightweight player object for dashboard rendering."""
    track_id: int
    bbox: np.ndarray
    confidence: float
    foot_point: np.ndarray
    role: str


@dataclass
class SimplePose:
    """Lightweight pose object for dashboard rendering."""
    track_id: int
    valid: bool
    landmarks_global: np.ndarray = None   # (33, 3)
    joint_angles: dict = None
    body_angles: dict = None


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate dashboard from pre-filtered tracks JSON"
    )
    parser.add_argument("--video", required=True, help="Input video path")
    parser.add_argument("--tracks", required=True,
                        help="Pre-filtered *_tracks_players.json")
    parser.add_argument("--court", required=True, help="court_config.json")
    parser.add_argument("--output", default="output/", help="Output directory")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--composite-only", action="store_true",
                        help="Only output composite, skip individual panels")
    # Kept for backward compat but ignored
    parser.add_argument("--player-config", default=None,
                        help="(Ignored — use --tracks with pre-filtered JSON)")
    parser.add_argument("--det-conf", type=float, default=0.5)
    parser.add_argument("--track-thresh", type=float, default=0.4)
    parser.add_argument("--img-size", type=int, default=640)
    return parser.parse_args()


def load_frame_data(frame_dict: dict) -> tuple[list[SimplePlayer], list[SimplePose]]:
    """Convert a frame dict from tracks JSON into player + pose objects."""
    players = []
    poses = []

    for p in frame_dict.get("players", []):
        bbox = np.array(p["bbox"], dtype=np.float32)
        fp = np.array(p["foot_point"], dtype=np.float32)

        players.append(SimplePlayer(
            track_id=p["track_id"],
            bbox=bbox,
            confidence=p["confidence"],
            foot_point=fp,
            role=p["role"],
        ))

        # Pose
        pose_data = p.get("pose", {})
        if pose_data.get("valid"):
            # Build landmarks_global: (33, 3) with x, y, visibility
            landmarks_xy = pose_data.get("landmarks_xy", [])
            landmarks_vis = pose_data.get("landmarks_vis", [])

            if landmarks_xy and len(landmarks_xy) >= 33:
                lm = np.zeros((33, 3), dtype=np.float32)
                for i in range(33):
                    lm[i, 0] = landmarks_xy[i][0]
                    lm[i, 1] = landmarks_xy[i][1]
                    lm[i, 2] = landmarks_vis[i] if i < len(landmarks_vis) else 0.5

                poses.append(SimplePose(
                    track_id=p["track_id"],
                    valid=True,
                    landmarks_global=lm,
                    joint_angles=pose_data.get("joint_angles", {}),
                    body_angles=pose_data.get("body_angles", {}),
                ))
            else:
                poses.append(SimplePose(track_id=p["track_id"], valid=False))
        else:
            poses.append(SimplePose(track_id=p["track_id"], valid=False))

    return players, poses


def run_dashboard(args):
    video_path = Path(args.video)
    tracks_path = Path(args.tracks)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = video_path.stem

    # ── Load tracks JSON ──
    print("=" * 60)
    print("Dashboard Generator (from pre-filtered tracks)")
    print("=" * 60)
    print(f"\n[Input] Video: {video_path}")
    print(f"[Input] Tracks: {tracks_path}")
    print(f"[Input] Court: {args.court}")

    with open(tracks_path) as f:
        tracks_data = json.load(f)

    frames_data = tracks_data["frames"]
    meta = tracks_data["metadata"]
    fps = meta["fps"]
    total_json_frames = len(frames_data)

    # Count roles
    roles = {}
    for fd in frames_data:
        for p in fd["players"]:
            r = p["role"]
            roles[r] = roles.get(r, 0) + 1
    print(f"[Tracks] {total_json_frames} frames, roles: {roles}")

    # ── Open video ──
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"[Video] {frame_w}x{frame_h} @ {fps}fps, {total_video_frames} frames")

    # ── Court + Dashboard ──
    court = CourtGeometry(args.court)
    dashboard = DashboardVisualizer(court_geometry=court, fps=fps)

    # ── Test render for panel sizes ──
    cap_pos = cap.get(cv2.CAP_PROP_POS_FRAMES)
    ret, test_frame = cap.read()
    cap.set(cv2.CAP_PROP_POS_FRAMES, cap_pos)

    test_players, test_poses = load_frame_data(frames_data[0]) if frames_data else ([], [])
    test_panels = dashboard.render_panels(test_frame, test_players, test_poses, 0)

    # ── Video writers ──
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    comp_h, comp_w = test_panels["composite"].shape[:2]
    writers = {
        "composite": cv2.VideoWriter(
            str(output_dir / f"{stem}_dashboard.mp4"),
            fourcc, fps, (comp_w, comp_h),
        ),
    }
    print(f"\n[Output] {stem}_dashboard.mp4 ({comp_w}x{comp_h})")

    if not args.composite_only:
        map_h, map_w = test_panels["map"].shape[:2]
        writers["map"] = cv2.VideoWriter(
            str(output_dir / f"{stem}_birdeye.mp4"),
            fourcc, fps, (map_w, map_h),
        )
        print(f"[Output] {stem}_birdeye.mp4 ({map_w}x{map_h})")

        writers["frame"] = cv2.VideoWriter(
            str(output_dir / f"{stem}_annotated.mp4"),
            fourcc, fps, (frame_w, frame_h),
        )
        print(f"[Output] {stem}_annotated.mp4 ({frame_w}x{frame_h})")

        mask_h, mask_w = test_panels["masked"].shape[:2]
        writers["masked"] = cv2.VideoWriter(
            str(output_dir / f"{stem}_masked.mp4"),
            fourcc, fps, (mask_w, mask_h),
        )
        print(f"[Output] {stem}_masked.mp4 ({mask_w}x{mask_h})")

    # ── Process ──
    max_frames = args.max_frames or min(total_json_frames, total_video_frames)
    t_start = time.time()

    print(f"\n[Processing] {max_frames} frames ...")
    print("-" * 60)

    # Reset dashboard for clean start (test render dirtied it)
    dashboard = DashboardVisualizer(court_geometry=court, fps=fps)

    for frame_idx in range(max_frames):
        ret, frame = cap.read()
        if not ret:
            break

        # Get data from JSON
        if frame_idx < len(frames_data):
            fd = frames_data[frame_idx]
            players, pose_results = load_frame_data(fd)
        else:
            players, pose_results = [], []

        # Render
        panels = dashboard.render_panels(
            frame, players, pose_results, frame_idx
        )

        writers["composite"].write(panels["composite"])
        if not args.composite_only:
            writers["map"].write(panels["map"])
            writers["frame"].write(panels["frame"])
            writers["masked"].write(panels["masked"])

        if frame_idx % 100 == 0 and frame_idx > 0:
            elapsed = time.time() - t_start
            fps_actual = frame_idx / elapsed
            eta = (max_frames - frame_idx) / fps_actual if fps_actual > 0 else 0
            n_players = len(players)
            print(f"  Frame {frame_idx}/{max_frames} "
                  f"({fps_actual:.1f} fps, ETA: {eta:.0f}s) "
                  f"| players: {n_players}")

    # ── Finalize ──
    elapsed = time.time() - t_start
    cap.release()
    for w in writers.values():
        w.release()

    print("-" * 60)
    print(f"\n[Done] {frame_idx + 1} frames in {elapsed:.1f}s "
          f"({(frame_idx + 1) / elapsed:.1f} fps)")
    print(f"\n[Output Files]")
    print(f"  {stem}_dashboard.mp4  — composite view")
    if not args.composite_only:
        print(f"  {stem}_birdeye.mp4    — bird's-eye court map")
        print(f"  {stem}_annotated.mp4  — original + annotations")
        print(f"  {stem}_masked.mp4     — court mask + skeletons")

    # Metrics summary
    print(f"\n[Player Metrics]")
    for role, m in dashboard.metrics.items():
        print(f"  {role.upper()} (ID:{m.track_id}): "
              f"total distance = {m.cumulative_dist:.1f}m")


if __name__ == "__main__":
    args = parse_args()
    run_dashboard(args)
