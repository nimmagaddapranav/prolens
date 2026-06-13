"""
add_shuttle_trail.py — Overlay shuttlecock trail on an existing tracked video.

Reads the TrackNetV3 filtered shuttle CSV (Frame,Visibility,X,Y) and draws
a fading trail of the last TRAIL_LEN positions on every frame of the input
video. The result overwrites the input video in-place via a temp file.

Trail appearance:
  - Most recent position: large bright yellow circle
  - Older positions: progressively smaller and dimmer (white → grey)
  - Only in-flight detections drawn (Visibility=1)

Usage:
    python phase1/add_shuttle_trail.py \
        --video  <path/to/source_tracked.mp4> \
        --shuttle <path/to/shuttle_filtered.csv>
"""

import argparse
import csv
import os
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np


TRAIL_LEN   = 12    # number of past positions to show
MAX_RADIUS  = 7     # radius of the most recent dot (px)
MIN_RADIUS  = 2     # radius of the oldest dot in trail
TRAIL_COLOR = (0, 220, 255)   # BGR: yellow-ish


def load_shuttle_csv(csv_path: str) -> dict:
    """Return {frame_idx: (x, y)} for visible frames only."""
    positions = {}
    with open(csv_path, newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if int(row["Visibility"]) == 1:
                positions[int(row["Frame"])] = (
                    int(float(row["X"])),
                    int(float(row["Y"])),
                )
    return positions


def draw_trail(frame: np.ndarray, trail: list) -> np.ndarray:
    """
    Draw fading shuttle trail on frame (in-place).

    trail: list of (x, y) positions, oldest first, newest last.
    """
    n = len(trail)
    for i, (x, y) in enumerate(trail):
        age     = n - 1 - i            # 0 = newest, n-1 = oldest
        frac    = 1.0 - age / max(n, 1)    # 1.0 = newest, ~0 = oldest

        radius  = max(MIN_RADIUS, int(round(MIN_RADIUS + (MAX_RADIUS - MIN_RADIUS) * frac)))
        alpha   = max(0.25, frac)

        # Blend colour toward grey as trail ages
        color = tuple(int(c * alpha + 180 * (1 - alpha)) for c in TRAIL_COLOR)

        cv2.circle(frame, (x, y), radius + 1, (0, 0, 0), -1)   # black outline
        cv2.circle(frame, (x, y), radius,     color,     -1)

    return frame


def main():
    ap = argparse.ArgumentParser(description="Add shuttlecock trail to tracked video")
    ap.add_argument("--video",   required=True, help="source_tracked.mp4 path (overwritten in-place)")
    ap.add_argument("--shuttle", required=True, help="TrackNetV3 filtered shuttle CSV")
    args = ap.parse_args()

    video_path   = Path(args.video).resolve()
    shuttle_path = Path(args.shuttle).resolve()

    if not video_path.exists():
        print(f"[shuttle_trail] ERROR: video not found: {video_path}")
        raise SystemExit(1)
    if not shuttle_path.exists():
        print(f"[shuttle_trail] ERROR: shuttle CSV not found: {shuttle_path}")
        raise SystemExit(1)

    positions = load_shuttle_csv(str(shuttle_path))
    print(f"[shuttle_trail] Loaded {len(positions)} shuttle positions from {shuttle_path.name}")

    cap = cv2.VideoCapture(str(video_path))
    fps    = cap.get(cv2.CAP_PROP_FPS)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"[shuttle_trail] Video: {width}x{height} @ {fps:.1f}fps, {total} frames")

    # Write to a temp file alongside the original, then rename atomically
    tmp_fd, tmp_path = tempfile.mkstemp(
        suffix=".mp4", dir=str(video_path.parent), prefix=".tmp_shuttle_"
    )
    os.close(tmp_fd)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(tmp_path, fourcc, fps, (width, height))

    trail: list = []   # list of (x, y), newest appended last

    for frame_idx in range(total):
        ok, frame = cap.read()
        if not ok:
            break

        # Update trail
        if frame_idx in positions:
            trail.append(positions[frame_idx])
        if len(trail) > TRAIL_LEN:
            trail.pop(0)

        if trail:
            draw_trail(frame, trail)

        writer.write(frame)

        if frame_idx % 500 == 0 and frame_idx > 0:
            print(f"[shuttle_trail]   {frame_idx}/{total} frames processed...")

    cap.release()
    writer.release()

    # Replace original
    shutil.move(tmp_path, str(video_path))
    print(f"[shuttle_trail] Done — trail written to {video_path.name}")


if __name__ == "__main__":
    main()
