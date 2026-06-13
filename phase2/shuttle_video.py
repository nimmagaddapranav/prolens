"""
shuttle_video.py — Render shuttle trail on ORIGINAL video (no dimming).

Overlays:
  - Shuttle position as bright dot with crosshair
  - Trailing dots showing trajectory (fading with age)
  - Trail lines connecting positions
  - State label (IN_FLIGHT / ON_GROUND / AT_NET)
  - Speed + position info
  - Color coded: cyan=in flight, orange=on ground, red=at net
"""

import cv2
import numpy as np
from pathlib import Path
from collections import deque


# Colors (BGR)
STATE_COLORS = {
    "in_flight":   (0, 255, 255),    # cyan
    "on_ground":   (0, 140, 255),    # orange
    "at_net":      (0, 0, 255),      # red
    "not_visible": (80, 80, 80),     # gray
}

TRAIL_LENGTH = 30  # frames of trail


def render_shuttle_video(
    video_path: str,
    shuttle_results: list,
    output_path: str,
    court_polygon: np.ndarray = None,
    airspace_polygon: np.ndarray = None,
    fps: int = 30,
    dim_factor: float = 1.0,       # 1.0 = no dimming, original video
    show_airspace: bool = False,
):
    """
    Render shuttle trail overlay on the original video.

    Args:
        video_path: original video path
        shuttle_results: list of ShuttleDetection from shuttle_detector
        output_path: output video path
        fps: video frame rate
        dim_factor: 1.0 = original brightness (no dimming)
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    trail = deque(maxlen=TRAIL_LENGTH)

    in_flight_count = 0
    ground_count = 0
    net_count = 0
    not_vis_count = 0

    n = min(len(shuttle_results), total_frames)

    for i in range(n):
        ret, frame = cap.read()
        if not ret:
            break

        sr = shuttle_results[i]

        # Use original frame (no dimming)
        vis = frame.copy()

        # ── Update trail ──
        if sr.position is not None:
            trail.append({
                "pos": sr.position.copy(),
                "state": sr.state.value,
                "speed": sr.speed_px,
            })
        else:
            trail.append(None)

        # ── Draw trail lines ──
        trail_list = list(trail)
        prev_pt = None
        for j, entry in enumerate(trail_list):
            if entry is None:
                prev_pt = None
                continue
            curr_pt = (int(entry["pos"][0]), int(entry["pos"][1]))
            if prev_pt is not None:
                age = j / max(len(trail_list) - 1, 1)
                color = STATE_COLORS.get(entry["state"], (80, 80, 80))
                # Fade older lines
                faded = tuple(int(c * (0.3 + 0.7 * age)) for c in color)
                cv2.line(vis, prev_pt, curr_pt, faded, 2, cv2.LINE_AA)
            prev_pt = curr_pt

        # ── Draw trail dots (fading) ──
        for j, entry in enumerate(trail_list):
            if entry is None:
                continue
            age = j / max(len(trail_list) - 1, 1)
            radius = max(2, int(4 * (0.5 + 0.5 * age)))
            color = STATE_COLORS.get(entry["state"], (80, 80, 80))
            faded = tuple(int(c * (0.3 + 0.7 * age)) for c in color)
            px, py = int(entry["pos"][0]), int(entry["pos"][1])
            cv2.circle(vis, (px, py), radius, faded, -1, cv2.LINE_AA)

        # ── Draw current position (large, bright) ──
        if sr.position is not None:
            px, py = int(sr.position[0]), int(sr.position[1])
            color = STATE_COLORS.get(sr.state.value, (80, 80, 80))

            # Crosshair
            cv2.line(vis, (px - 16, py), (px + 16, py), color, 1, cv2.LINE_AA)
            cv2.line(vis, (px, py - 16), (px, py + 16), color, 1, cv2.LINE_AA)
            # Outer ring
            cv2.circle(vis, (px, py), 10, color, 2, cv2.LINE_AA)
            # Inner bright dot
            cv2.circle(vis, (px, py), 6, color, -1, cv2.LINE_AA)
            # White center
            cv2.circle(vis, (px, py), 2, (255, 255, 255), -1, cv2.LINE_AA)

            # State label
            state_text = sr.state.value.replace("_", " ").upper()
            cv2.putText(vis, state_text, (px + 14, py - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

            # Speed
            if sr.speed_px > 0:
                speed_text = f"{sr.speed_px:.0f} px/f"
                cv2.putText(vis, speed_text, (px + 14, py + 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1, cv2.LINE_AA)

        # Stats counters
        if sr.state.value == "in_flight":
            in_flight_count += 1
        elif sr.state.value == "on_ground":
            ground_count += 1
        elif sr.state.value == "at_net":
            net_count += 1
        else:
            not_vis_count += 1

        writer.write(vis)

        if i % 300 == 0 and i > 0:
            print(f"  [ShuttleVideo] {i}/{n} frames")

    cap.release()
    writer.release()

    total = max(n, 1)
    print(f"[ShuttleVideo] Saved to {output_path}")
    print(f"  In-flight:   {in_flight_count} ({100*in_flight_count/total:.1f}%)")
    print(f"  On ground:   {ground_count} ({100*ground_count/total:.1f}%)")
    print(f"  At net:      {net_count} ({100*net_count/total:.1f}%)")
    print(f"  Not visible: {not_vis_count} ({100*not_vis_count/total:.1f}%)")
