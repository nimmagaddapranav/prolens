"""
video_preprocessor.py — Extract player-centric crops from raw match video.

V-JEPA 2 receives THREE views simultaneously:
  1. Raw video (as-is)     — full context: rally dynamics, shuttle, court positioning
  2. {stem}_near.mp4       — near player tracking crop (biomechanics)
  3. {stem}_far.mp4        — far player tracking crop (biomechanics)

Why three views:
  - Raw video: V-JEPA 2 learns cause-and-effect between players,
    shuttle trajectory (placement), court positioning (court_side),
    rally vs break patterns
  - Player crops: V-JEPA 2 learns shot type, technique (forehand/backhand),
    body mechanics without distraction

Why NOT crop the court:
  - Court is a trapezoid in perspective — rectangles can't crop it cleanly
  - Adjacent court players are at frame edges, much smaller than our players
  - V-JEPA 2 naturally learns to focus on dominant motion in frame center
  - Player crops already isolate each player (no adjacent court noise)

Usage:
    python video_preprocessor.py \
        --video raw_match.mp4 \
        --court phase0/court_config.json \
        --tracks phase1/output/raw_match_tracks_players.json \
        --output-dir output/
"""

import cv2
import json
import argparse
import numpy as np
from pathlib import Path


def compute_player_crop(bbox: list, frame_w: int, frame_h: int,
                        pad_pct: float = 0.3, min_size: int = 224) -> tuple:
    """
    Compute a padded square crop around a player's bounding box.

    Adds padding for arm/racquet reach and ensures minimum size.
    Extra headroom above for overhead shots and jump smashes.
    Returns (x1, y1, x2, y2) as integers.
    """
    bx1, by1, bx2, by2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
    bw = bx2 - bx1
    bh = by2 - by1

    # Pad more vertically (overhead reach) than horizontally
    pad_x = int(bw * pad_pct)
    pad_y_top = int(bh * pad_pct * 1.5)  # extra room above for overhead shots
    pad_y_bot = int(bh * pad_pct * 0.5)

    cx1 = bx1 - pad_x
    cy1 = by1 - pad_y_top
    cx2 = bx2 + pad_x
    cy2 = by2 + pad_y_bot

    # Make it square (use max dimension)
    cw = cx2 - cx1
    ch = cy2 - cy1
    size = int(max(cw, ch, min_size))

    # Center the square on the player
    center_x = (cx1 + cx2) / 2
    center_y = (cy1 + cy2) / 2

    sx1 = int(center_x - size / 2)
    sy1 = int(center_y - size / 2)
    sx2 = sx1 + size
    sy2 = sy1 + size

    # Clamp to frame bounds (shift, don't shrink)
    if sx1 < 0:
        sx2 -= sx1
        sx1 = 0
    if sy1 < 0:
        sy2 -= sy1
        sy1 = 0
    if sx2 > frame_w:
        sx1 -= (sx2 - frame_w)
        sx2 = frame_w
    if sy2 > frame_h:
        sy1 -= (sy2 - frame_h)
        sy2 = frame_h

    sx1 = int(max(0, sx1))
    sy1 = int(max(0, sy1))
    sx2 = int(min(frame_w, sx2))
    sy2 = int(min(frame_h, sy2))

    return sx1, sy1, sx2, sy2


def get_player_bbox(frame_data: dict, role: str) -> list:
    """Get bounding box for a player by role (near/far)."""
    for player in frame_data.get("players", []):
        if player.get("role") == role:
            return player.get("bbox")
    return None


def preprocess_video(
    video_path: str,
    tracks_path: str,
    output_dir: str,
    player_crop_size: int = 384,
):
    """
    Extract player-centric tracking crops from raw match video.

    Produces:
      - {stem}_near.mp4      — near player tracking crop
      - {stem}_far.mp4       — far player tracking crop
      - preprocess_config.json — config for reproducibility

    The raw video is used as-is (no court crop needed).
    V-JEPA 2 receives raw video + both player crops = three views.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(video_path).stem

    # Load tracks
    with open(tracks_path) as f:
        tracks = json.load(f)
    frames_data = tracks["frames"]
    fps = tracks["metadata"].get("fps", 30)

    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"[Preprocessor] Input: {video_path}")
    print(f"  {frame_w}x{frame_h} @ {fps}fps, {total_frames} frames")
    print(f"  Player crop size: {player_crop_size}x{player_crop_size}")

    print(f"\n[V-JEPA 2 multi-view architecture]")
    print(f"  View 1: Raw video (as-is) → rally dynamics, shuttle, court context")
    print(f"  View 2: Near player crop  → biomechanics, shot type, technique")
    print(f"  View 3: Far player crop   → biomechanics, shot type, technique")

    # Setup writers
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    near_path = str(out / f"{stem}_near.mp4")
    far_path = str(out / f"{stem}_far.mp4")

    w_near = cv2.VideoWriter(near_path, fourcc, fps,
                              (player_crop_size, player_crop_size))
    w_far = cv2.VideoWriter(far_path, fourcc, fps,
                             (player_crop_size, player_crop_size))

    last_near_crop = None
    last_far_crop = None
    near_count = 0
    far_count = 0

    print(f"\n[Processing] {total_frames} frames...")
    for fi in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            break

        if fi % 300 == 0 and fi > 0:
            print(f"  Frame {fi}/{total_frames}")

        fd = frames_data[fi] if fi < len(frames_data) else {}

        for role, writer in [("near", w_near), ("far", w_far)]:
            bbox = get_player_bbox(fd, role)
            if bbox:
                px1, py1, px2, py2 = compute_player_crop(
                    bbox, frame_w, frame_h, min_size=player_crop_size
                )
                player_frame = frame[py1:py2, px1:px2]

                if player_frame.shape[0] > 0 and player_frame.shape[1] > 0:
                    player_frame = cv2.resize(player_frame,
                                               (player_crop_size, player_crop_size))
                    if role == "near":
                        last_near_crop = player_frame
                        near_count += 1
                    else:
                        last_far_crop = player_frame
                        far_count += 1
                    writer.write(player_frame)
                    continue

            # Fallback: use last known crop (or black frame)
            fallback = last_near_crop if role == "near" else last_far_crop
            if fallback is not None:
                writer.write(fallback)
            else:
                writer.write(np.zeros((player_crop_size, player_crop_size, 3),
                                       dtype=np.uint8))

    cap.release()
    w_near.release()
    w_far.release()

    # Save config
    config = {
        "source_video": str(Path(video_path).name),
        "source_resolution": [frame_w, frame_h],
        "fps": fps,
        "total_frames": total_frames,
        "player_crop_size": player_crop_size,
        "architecture": "multi_view",
        "views": {
            "raw_video": str(Path(video_path).name),
            "near_video": f"{stem}_near.mp4",
            "far_video": f"{stem}_far.mp4",
        },
        "view_purposes": {
            "raw_video": "rally dynamics, shuttle trajectory, court positioning, cause-and-effect",
            "near_video": "near player biomechanics, shot type, technique",
            "far_video": "far player biomechanics, shot type, technique",
        },
        "player_detection_rate": {
            "near": f"{near_count}/{total_frames} ({100*near_count/total_frames:.1f}%)",
            "far": f"{far_count}/{total_frames} ({100*far_count/total_frames:.1f}%)",
        },
    }

    config_path = out / "preprocess_config.json"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)

    print(f"\n{'='*60}")
    print(f"Preprocessing Complete")
    print(f"{'='*60}")
    print(f"\n  Near player: {player_crop_size}x{player_crop_size} ({near_path})")
    print(f"    Detected in {near_count}/{total_frames} frames ({100*near_count/total_frames:.1f}%)")
    print(f"  Far player: {player_crop_size}x{player_crop_size} ({far_path})")
    print(f"    Detected in {far_count}/{total_frames} frames ({100*far_count/total_frames:.1f}%)")
    print(f"  Config: {config_path}")
    print(f"\n  V-JEPA 2 receives 3 views per clip:")
    print(f"    1. {Path(video_path).name} (raw — full match context)")
    print(f"    2. {stem}_near.mp4 (near player biomechanics)")
    print(f"    3. {stem}_far.mp4 (far player biomechanics)")
    print(f"\n  VideoAnnotator → upload the raw video for annotation")
    print(f"  Phase 0-3      → continue using the raw video (coordinates unchanged)")


def main():
    parser = argparse.ArgumentParser(
        description="Extract player-centric crops for V-JEPA 2 multi-view training"
    )
    parser.add_argument("--video", required=True, help="Raw input video")
    parser.add_argument("--tracks", required=True, help="*_tracks_players.json from Phase 1")
    parser.add_argument("--output-dir", default="output/", help="Output directory")
    parser.add_argument("--player-crop-size", type=int, default=384,
                        help="Player crop square size in pixels (default: 384)")
    args = parser.parse_args()

    preprocess_video(
        video_path=args.video,
        tracks_path=args.tracks,
        output_dir=args.output_dir,
        player_crop_size=args.player_crop_size,
    )


if __name__ == "__main__":
    main()
