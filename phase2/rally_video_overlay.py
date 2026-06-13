"""
rally_video_overlay.py — Overlays rally state, energy bar, and rally info
on the original video.

Shows:
  - Top banner: current rally state (BREAK / RALLY / between rallies)
  - Energy bar: real-time match energy level
  - Rally counter: "Rally 3 of 12" with server info
  - Timeline bar at bottom: rally segments as colored blocks
"""

import cv2
import numpy as np


# Colors (BGR)
COL = {
    "rally": (0, 200, 0),        # green = rally active
    "break": (80, 80, 80),       # gray = break
    "serve_near": (0, 220, 100), # green for near serve
    "serve_far": (200, 80, 160), # pink for far serve
    "energy_bar": (0, 200, 255), # yellow energy bar
    "energy_bg": (40, 40, 40),
    "text": (255, 255, 255),
    "dim": (160, 160, 160),
    "banner_rally": (0, 80, 0),
    "banner_break": (40, 30, 30),
    "timeline_bg": (30, 30, 30),
    "timeline_rally": (0, 160, 0),
    "timeline_current": (0, 0, 255),
}


def render_rally_overlay(
    video_path: str,
    rallies: list,
    energies: list,
    output_path: str,
    fps: int = 30,
):
    """
    Render the original video with rally state overlay.

    Args:
        video_path: path to original video
        rallies: list of Rally objects from RallyDetector
        energies: list of FrameMotion objects from MotionEnergyComputer
        output_path: output video path
        fps: video frame rate
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # Build frame → rally lookup
    frame_to_rally = {}
    for r in rallies:
        for f in range(r.start_frame, r.end_frame + 1):
            frame_to_rally[f] = r

    # Build frame → energy lookup
    energy_by_frame = {}
    for e in energies:
        energy_by_frame[e.frame_idx] = e

    total_duration = total_frames / fps if fps > 0 else 1

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rally = frame_to_rally.get(frame_idx)
        energy = energy_by_frame.get(frame_idx)

        # ─── Top banner ───
        banner_h = 50
        is_rally = rally is not None
        banner_color = COL["banner_rally"] if is_rally else COL["banner_break"]

        # Semi-transparent banner
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (width, banner_h), banner_color, -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        if is_rally:
            # Rally state
            state_text = f"RALLY {rally.rally_idx}"
            cv2.putText(
                frame, state_text, (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                COL["rally"], 2, cv2.LINE_AA,
            )

            # Server info
            serve_text = f"Server: {rally.server}"
            serve_col = (
                COL["serve_near"] if rally.server == "near"
                else COL["serve_far"]
            )
            cv2.putText(
                frame, serve_text, (220, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                serve_col, 1, cv2.LINE_AA,
            )

            # Duration
            t_sec = frame_idx / fps
            rally_elapsed = t_sec - rally.start_sec
            dur_text = f"{rally_elapsed:.1f}s / {rally.duration_sec:.1f}s"
            cv2.putText(
                frame, dur_text, (420, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                COL["dim"], 1, cv2.LINE_AA,
            )

            # Rally counter
            counter_text = f"({rally.rally_idx} of {len(rallies)})"
            cv2.putText(
                frame, counter_text, (width - 180, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                COL["dim"], 1, cv2.LINE_AA,
            )
        else:
            cv2.putText(
                frame, "BREAK", (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                COL["break"], 2, cv2.LINE_AA,
            )

            # Show which rally is next
            next_rally = None
            for r in rallies:
                if r.start_frame > frame_idx:
                    next_rally = r
                    break
            if next_rally:
                eta = next_rally.start_sec - frame_idx / fps
                cv2.putText(
                    frame, f"Next rally in {eta:.1f}s", (220, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    COL["dim"], 1, cv2.LINE_AA,
                )

        # ─── Energy bar (right side) ───
        if energy:
            bar_w = 12
            bar_h = 200
            bar_x = width - 30
            bar_y = 70

            # Background
            cv2.rectangle(
                frame,
                (bar_x, bar_y),
                (bar_x + bar_w, bar_y + bar_h),
                COL["energy_bg"], -1,
            )

            # Fill
            fill_h = int((1.0 - energy.break_score) * bar_h)  # rally energy
            bar_color = COL["rally"] if energy.break_score < 0.5 else COL["break"]
            cv2.rectangle(
                frame,
                (bar_x, bar_y + bar_h - fill_h),
                (bar_x + bar_w, bar_y + bar_h),
                bar_color, -1,
            )

            # Label
            cv2.putText(
                frame, f"{energy.break_score:.2f}",
                (bar_x - 35, bar_y + bar_h + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                COL["dim"], 1, cv2.LINE_AA,
            )

        # ─── Timeline bar (bottom) ───
        timeline_h = 20
        timeline_y = height - timeline_h

        # Background
        cv2.rectangle(
            frame,
            (0, timeline_y),
            (width, height),
            COL["timeline_bg"], -1,
        )

        # Rally segments
        for r in rallies:
            x_start = int(r.start_sec / total_duration * width)
            x_end = int(r.end_sec / total_duration * width)
            cv2.rectangle(
                frame,
                (x_start, timeline_y),
                (x_end, height),
                COL["timeline_rally"], -1,
            )

        # Current position marker
        t_sec = frame_idx / fps
        x_current = int(t_sec / total_duration * width)
        cv2.line(
            frame,
            (x_current, timeline_y),
            (x_current, height),
            COL["timeline_current"], 2,
        )

        writer.write(frame)
        frame_idx += 1

        if frame_idx % 200 == 0:
            print(f"  [Overlay] Frame {frame_idx}/{total_frames}")

    cap.release()
    writer.release()
    print(f"[Overlay] Saved rally overlay to {output_path}")
