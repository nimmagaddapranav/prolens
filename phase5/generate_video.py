"""
generate_video.py — Render annotated match video with rally/shot overlays.

Takes match_analysis_final.json + original video → annotated output video showing:
  - Rally/break status bar at top (green=rally, red=break)
  - Shot moments highlighted with flash effect
  - Player label + shot type text on each shot
  - Running shot count per player
  - Rally number and shot sequence
  - Progress timeline at bottom

Usage:
    python generate_video.py \
        --input output/match_analysis_final.json \
        --video ../../IMG_3525.mp4 \
        --output output/IMG_3525_annotated.mp4

    # With confidence filter (only show confirmed shots)
    python generate_video.py \
        --input output/match_analysis_final.json \
        --video ../../IMG_3525.mp4 \
        --output output/IMG_3525_annotated.mp4 \
        --confidence confirmed
"""

import json
import argparse
import cv2
import numpy as np
from pathlib import Path


# ═══ COLORS (BGR) ═══

COLORS = {
    "rally": (50, 200, 50),       # green
    "break": (80, 80, 80),        # dark gray
    "confirmed": (50, 200, 50),   # green
    "rule_only": (0, 180, 255),   # orange
    "ai_only": (255, 180, 0),     # blue-ish
    "single_source": (200, 200, 0), # cyan
    "near": (255, 100, 50),       # blue
    "far": (50, 100, 255),        # red
    "shot_flash": (0, 255, 255),  # yellow
    "text_bg": (0, 0, 0),         # black
    "white": (255, 255, 255),
    "gray": (180, 180, 180),
    "timeline_bg": (40, 40, 40),
    "timeline_rally": (50, 180, 50),
    "timeline_pos": (0, 200, 255),
}

# Shot type short names for display
SHOT_SHORT = {
    "low_serve": "Low Srv",
    "high_serve": "High Srv",
    "flick_serve": "Flick Srv",
    "drive_serve": "Drive Srv",
    "clear": "Clear",
    "smash": "Smash",
    "drop": "Drop",
    "net_shot": "Net",
    "net_kill": "Net Kill",
    "lift": "Lift",
    "drive": "Drive",
    "block": "Block",
}


# ═══ DRAWING HELPERS ═══

def draw_text_with_bg(frame, text, pos, font_scale=0.6, color=(255, 255, 255),
                       bg_color=(0, 0, 0), thickness=1, padding=4):
    """Draw text with a background rectangle."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = pos
    cv2.rectangle(frame,
                  (x - padding, y - th - padding),
                  (x + tw + padding, y + baseline + padding),
                  bg_color, -1)
    cv2.putText(frame, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)
    return tw, th


def draw_status_bar(frame, w, state, rally_idx, shot_count_near, shot_count_far):
    """Draw the rally/break status bar at the top."""
    bar_h = 40

    if state == "rally":
        color = COLORS["rally"]
        label = f"RALLY {rally_idx}"
    else:
        color = COLORS["break"]
        label = "BREAK"

    # Background bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), color, -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    # Status text
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, label, (10, 28), font, 0.8, COLORS["white"], 2, cv2.LINE_AA)

    # Shot counts
    near_text = f"Near: {shot_count_near}"
    far_text = f"Far: {shot_count_far}"
    cv2.putText(frame, near_text, (w - 250, 28), font, 0.6, COLORS["near"], 2, cv2.LINE_AA)
    cv2.putText(frame, far_text, (w - 120, 28), font, 0.6, COLORS["far"], 2, cv2.LINE_AA)


def draw_shot_indicator(frame, w, h, shot_info, frames_since_shot):
    """Draw shot type indicator when a shot occurs (fades over ~20 frames)."""
    if frames_since_shot > 30:
        return

    alpha = max(0, 1.0 - frames_since_shot / 30.0)

    player = shot_info.get("player", "near")
    confidence = shot_info.get("confidence", "")
    cls = shot_info.get("classification", {})

    # Get shot type
    shot_type_info = cls.get("shot_type", {})
    if isinstance(shot_type_info, dict):
        shot_type = shot_type_info.get("prediction", "?")
        shot_conf = shot_type_info.get("confidence", 0)
    else:
        shot_type = shot_type_info or "?"
        shot_conf = 0

    short_name = SHOT_SHORT.get(shot_type, shot_type or "?")

    # Get technique
    tech_info = cls.get("technique", {})
    if isinstance(tech_info, dict):
        technique = tech_info.get("prediction", "")
    else:
        technique = tech_info or ""

    tech_short = "FH" if technique == "forehand" else "BH" if technique == "backhand" else ""

    # Position based on player
    player_color = COLORS[player]

    if player == "near":
        box_x = 20
        box_y = h - 120
    else:
        box_x = w - 280
        box_y = 60

    # Draw indicator box with fade
    overlay = frame.copy()
    box_w, box_h = 260, 70
    cv2.rectangle(overlay, (box_x, box_y), (box_x + box_w, box_y + box_h),
                  player_color, -1)
    cv2.addWeighted(overlay, 0.6 * alpha, frame, 1 - 0.6 * alpha, 0, frame)

    # Border
    border_color = tuple(int(c * alpha) for c in player_color)
    cv2.rectangle(frame, (box_x, box_y), (box_x + box_w, box_y + box_h),
                  border_color, 2)

    # Text
    text_alpha = alpha
    font = cv2.FONT_HERSHEY_SIMPLEX
    text_color = tuple(int(255 * text_alpha) for _ in range(3))

    # Player + shot type
    main_text = f"{player.upper()}: {short_name}"
    cv2.putText(frame, main_text, (box_x + 10, box_y + 28),
                font, 0.7, text_color, 2, cv2.LINE_AA)

    # Technique + confidence
    sub_text = f"{tech_short}"
    if shot_conf:
        sub_text += f" ({shot_conf:.0%})"
    if confidence:
        conf_short = {"confirmed": "✓✓", "rule_only": "R", "ai_only": "AI",
                      "single_source": "1x"}.get(confidence, "")
        sub_text += f" [{conf_short}]"

    cv2.putText(frame, sub_text, (box_x + 10, box_y + 55),
                font, 0.5, text_color, 1, cv2.LINE_AA)

    # Flash border on first few frames
    if frames_since_shot < 5:
        flash_alpha = 1.0 - frames_since_shot / 5.0
        flash_overlay = frame.copy()
        cv2.rectangle(flash_overlay, (0, 0), (w, h), COLORS["shot_flash"], 8)
        cv2.addWeighted(flash_overlay, 0.3 * flash_alpha, frame, 1 - 0.3 * flash_alpha, 0, frame)


def draw_timeline(frame, w, h, current_frame, total_frames, rallies, shots):
    """Draw a timeline bar at the bottom showing rally positions and current progress."""
    bar_h = 20
    bar_y = h - bar_h
    bar_margin = 10
    bar_w = w - 2 * bar_margin

    # Background
    cv2.rectangle(frame, (bar_margin, bar_y), (w - bar_margin, h), COLORS["timeline_bg"], -1)

    # Rally segments
    for rally in rallies:
        x1 = bar_margin + int(rally["start_frame"] / total_frames * bar_w)
        x2 = bar_margin + int(rally["end_frame"] / total_frames * bar_w)
        cv2.rectangle(frame, (x1, bar_y + 2), (x2, h - 2), COLORS["timeline_rally"], -1)

    # Shot markers
    for shot in shots:
        contact = shot.get("contact_frame", 0)
        x = bar_margin + int(contact / total_frames * bar_w)
        player = shot.get("player", "near")
        color = COLORS[player]
        cv2.line(frame, (x, bar_y), (x, h), color, 1)

    # Current position
    pos_x = bar_margin + int(current_frame / total_frames * bar_w)
    cv2.rectangle(frame, (pos_x - 1, bar_y), (pos_x + 1, h), COLORS["timeline_pos"], -1)

    # Time text
    current_sec = current_frame / 30.0
    total_sec = total_frames / 30.0
    time_text = f"{current_sec:.1f}s / {total_sec:.1f}s"
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, time_text, (w - 150, bar_y - 5), font, 0.4, COLORS["gray"], 1, cv2.LINE_AA)


def draw_rally_sequence(frame, w, rally_shots, current_shot_idx):
    """Draw the shot sequence within the current rally at the top-right."""
    if not rally_shots:
        return

    font = cv2.FONT_HERSHEY_SIMPLEX
    x_start = w - 400
    y = 55

    # "Sequence:" label
    cv2.putText(frame, "Sequence:", (x_start, y), font, 0.4, COLORS["gray"], 1, cv2.LINE_AA)

    x = x_start + 80
    for i, shot in enumerate(rally_shots):
        cls = shot.get("classification", {})
        st = cls.get("shot_type", {})
        if isinstance(st, dict):
            st = st.get("prediction", "?")
        short = SHOT_SHORT.get(st, "?")[:3]
        player = shot.get("player", "near")

        color = COLORS[player]
        if i < current_shot_idx:
            # Past shots: dimmed
            color = tuple(c // 2 for c in color)
        elif i == current_shot_idx:
            # Current shot: bright
            pass
        else:
            # Future shots: very dim
            color = COLORS["gray"]

        cv2.putText(frame, short, (x, y), font, 0.35, color, 1, cv2.LINE_AA)
        x += 35
        if i < len(rally_shots) - 1:
            cv2.putText(frame, "→", (x - 10, y), font, 0.3, COLORS["gray"], 1, cv2.LINE_AA)


# ═══ MAIN ═══

def generate_annotated_video(input_path: str, video_path: str, output_path: str,
                              confidence_filter: str = None):
    """Generate annotated video with rally and shot overlays."""

    with open(input_path) as f:
        data = json.load(f)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Cannot open video {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"[Generate Annotated Video]")
    print(f"  Input: {video_path} ({w}x{h}, {fps:.0f}fps, {total_frames} frames)")
    print(f"  Analysis: {input_path}")
    print(f"  Output: {output_path}")

    # Parse rallies and shots
    rallies = data.get("rallies", [])
    breaks = data.get("breaks", [])

    # Build flat shot list with contact frames
    all_shots = []
    for rally in rallies:
        for shot in rally.get("shots", []):
            # Filter by confidence if requested
            if confidence_filter and shot.get("confidence") != confidence_filter:
                continue
            all_shots.append(shot)

    print(f"  Rallies: {len(rallies)}")
    print(f"  Shots: {len(all_shots)}")
    if confidence_filter:
        print(f"  Filter: {confidence_filter} only")

    # Build frame-level lookup: which rally/break is active at each frame
    frame_state = ["break"] * total_frames
    frame_rally_idx = [0] * total_frames

    for rally in rallies:
        start = rally.get("start_frame", 0)
        end = min(rally.get("end_frame", 0), total_frames)
        for fi in range(start, end):
            frame_state[fi] = "rally"
            frame_rally_idx[fi] = rally.get("idx", 0)

    # Build shot lookup: frame → shot info
    shot_at_frame = {}
    for shot in all_shots:
        contact = shot.get("contact_frame", 0)
        shot_at_frame[contact] = shot

    # Setup writer
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    # Process frames
    shot_count_near = 0
    shot_count_far = 0
    last_shot = None
    frames_since_shot = 999
    current_rally_shots = []
    current_shot_in_rally = -1
    current_rally_idx = -1

    for fi in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            break

        state = frame_state[fi] if fi < len(frame_state) else "break"
        rally_idx = frame_rally_idx[fi] if fi < len(frame_rally_idx) else 0

        # Track rally changes
        if rally_idx != current_rally_idx:
            current_rally_idx = rally_idx
            current_shot_in_rally = -1
            current_rally_shots = []
            # Find shots for this rally
            for rally in rallies:
                if rally.get("idx") == rally_idx:
                    current_rally_shots = [
                        s for s in rally.get("shots", [])
                        if not confidence_filter or s.get("confidence") == confidence_filter
                    ]
                    break

        # Check if a shot occurs at this frame (± 2 frames tolerance)
        shot_here = None
        for offset in range(0, 3):
            if fi + offset in shot_at_frame:
                shot_here = shot_at_frame[fi + offset]
                break
            if fi - offset in shot_at_frame and offset > 0:
                shot_here = shot_at_frame[fi - offset]
                break

        if shot_here and frames_since_shot > 10:
            last_shot = shot_here
            frames_since_shot = 0
            current_shot_in_rally += 1
            player = shot_here.get("player", "near")
            if player == "near":
                shot_count_near += 1
            else:
                shot_count_far += 1

        # Draw overlays
        draw_status_bar(frame, w, state, rally_idx, shot_count_near, shot_count_far)

        if last_shot:
            draw_shot_indicator(frame, w, h, last_shot, frames_since_shot)

        if state == "rally" and current_rally_shots:
            draw_rally_sequence(frame, w, current_rally_shots, current_shot_in_rally)

        draw_timeline(frame, w, h, fi, total_frames, rallies, all_shots)

        frames_since_shot += 1

        writer.write(frame)

        if (fi + 1) % 300 == 0 or fi == total_frames - 1:
            print(f"  Frame {fi+1}/{total_frames} ({fi/total_frames*100:.0f}%)")

    cap.release()
    writer.release()

    # Convert to H.264 for browser playback
    h264_path = output_path.replace(".mp4", "_h264.mp4")
    import subprocess
    try:
        subprocess.run([
            "ffmpeg", "-y", "-i", output_path,
            "-c:v", "libx264", "-preset", "fast", "-crf", "23",
            "-c:a", "aac",
            h264_path
        ], capture_output=True)
        if Path(h264_path).exists():
            print(f"\n  H.264 version: {h264_path}")
    except Exception:
        pass

    print(f"\n{'='*60}")
    print(f"Annotated Video Complete")
    print(f"{'='*60}")
    print(f"  Output: {output_path}")
    print(f"  Rallies: {len(rallies)} (green bar)")
    print(f"  Shots: {len(all_shots)} (flash + label)")
    print(f"  Near shots: {shot_count_near}")
    print(f"  Far shots: {shot_count_far}")


def main():
    parser = argparse.ArgumentParser(description="Generate annotated match video")
    parser.add_argument("--input", required=True, help="match_analysis_final.json")
    parser.add_argument("--video", required=True, help="Original video")
    parser.add_argument("--output", default="output/annotated.mp4", help="Output video path")
    parser.add_argument("--confidence", choices=["confirmed", "rule_only", "ai_only"],
                        help="Only show shots with this confidence level")
    args = parser.parse_args()

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    generate_annotated_video(
        input_path=args.input,
        video_path=args.video,
        output_path=args.output,
        confidence_filter=args.confidence,
    )


if __name__ == "__main__":
    main()
