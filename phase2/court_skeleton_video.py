"""
court_skeleton_video.py — Full-resolution court wireframe + skeleton overlay.

Generates a clean video with:
  - Black background
  - Court lines drawn in perspective (matching camera view via homography)
  - Net with poles
  - Player skeletons (near=green, far=pink) with joint dots
  - Body angle annotation (torso lean with reference line)
  - Leg stretch annotation
  - Player role labels

Usage:
    python court_skeleton_video.py \
        --video ../IMG_3525.mp4 \
        --tracks output/IMG_3525_tracks_players.json \
        --court ../phase0/court_config.json \
        --output output/IMG_3525_court_skeleton.mp4
"""

import cv2
import json
import math
import numpy as np
from pathlib import Path
from typing import Optional


# ─── Colors (BGR) ─────────────────────────────────────────────
COL = {
    "court_line":   (0, 0, 220),       # red court lines
    "net":          (255, 255, 255),    # white net (stands out from red lines)
    "net_pole":     (0, 255, 255),      # bright yellow poles
    "near_skel":    (0, 200, 0),        # green skeleton
    "near_joint":   (0, 255, 0),        # bright green joints
    "near_text":    (0, 255, 100),      # green text
    "far_skel":     (180, 130, 255),    # pink skeleton
    "far_joint":    (200, 150, 255),    # bright pink joints
    "far_text":     (200, 150, 255),    # pink text
    "angle_line":   (255, 255, 255),    # white reference line
    "angle_arc":    (0, 255, 255),      # cyan arc
    "text_white":   (255, 255, 255),
    "text_dim":     (140, 140, 140),
    "shuttle":      (255, 255, 0),      # cyan shuttle dots (BGR)
}

# COCO 17 skeleton connections (limb pairs)
# Indices: 0=nose, 1=l_eye, 2=r_eye, 3=l_ear, 4=r_ear,
#          5=l_shoulder, 6=r_shoulder, 7=l_elbow, 8=r_elbow,
#          9=l_wrist, 10=r_wrist, 11=l_hip, 12=r_hip,
#          13=l_knee, 14=r_knee, 15=l_ankle, 16=r_ankle
SKELETON_LIMBS = [
    # Torso
    (5, 6), (5, 11), (6, 12), (11, 12),
    # Left arm
    (5, 7), (7, 9),
    # Right arm
    (6, 8), (8, 10),
    # Left leg
    (11, 13), (13, 15),
    # Right leg
    (12, 14), (14, 16),
    # Face/neck
    (0, 5), (0, 6), (1, 2), (1, 3), (2, 4),
]


class CourtSkeletonRenderer:
    """Renders court wireframe + player skeletons on black background."""

    def __init__(self, court_config_path: str, width: int, height: int):
        with open(court_config_path) as f:
            cc = json.load(f)

        self.H_court_to_pixel = np.array(cc["homography_court_to_pixel"], dtype=np.float64)
        self.H_pixel_to_court = np.array(cc["homography_pixel_to_court"], dtype=np.float64)
        self.dims = cc["court_dimensions"]
        self.width = width
        self.height = height

        # Pre-compute court line segments in pixel coords
        self.court_lines = self._build_court_lines()
        self.net_line = self._build_net_line()

    def _court_to_pixel(self, cx: float, cy: float) -> tuple[int, int]:
        """Project court coords (meters) to pixel coords."""
        pt = self.H_court_to_pixel @ np.array([cx, cy, 1.0])
        px = pt[0] / pt[2]
        py = pt[1] / pt[2]
        return int(round(px)), int(round(py))

    def _build_court_lines(self) -> list[tuple]:
        """Build all court line segments in pixel coords."""
        w = self.dims["width_doubles"]
        ws = self.dims["width_singles"]
        l = self.dims["length"]
        margin_s = self.dims["singles_offset"]  # singles sideline offset
        short_svc_near = self.dims["short_svc_near"]   # 4.72m
        short_svc_far = self.dims["short_svc_far"]     # 8.68m
        long_svc_near = self.dims["long_svc_near"]     # 0.76m
        long_svc_far = self.dims["long_svc_far"]       # 12.64m
        cx = self.dims["center_x"]                     # 3.05m

        lines = []

        # Outer boundary (doubles)
        corners = [(0, 0), (w, 0), (w, l), (0, l)]
        for i in range(4):
            p1 = self._court_to_pixel(*corners[i])
            p2 = self._court_to_pixel(*corners[(i + 1) % 4])
            lines.append((p1, p2))

        # Singles sidelines
        lines.append((self._court_to_pixel(margin_s, 0), self._court_to_pixel(margin_s, l)))
        lines.append((self._court_to_pixel(w - margin_s, 0), self._court_to_pixel(w - margin_s, l)))

        # Short service lines
        lines.append((self._court_to_pixel(margin_s, short_svc_near), self._court_to_pixel(w - margin_s, short_svc_near)))
        lines.append((self._court_to_pixel(margin_s, short_svc_far), self._court_to_pixel(w - margin_s, short_svc_far)))

        # Long service lines (doubles back boundary)
        lines.append((self._court_to_pixel(0, long_svc_near), self._court_to_pixel(w, long_svc_near)))
        lines.append((self._court_to_pixel(0, long_svc_far), self._court_to_pixel(w, long_svc_far)))

        # Center service line (near side: from near baseline to short svc line)
        lines.append((self._court_to_pixel(cx, 0), self._court_to_pixel(cx, short_svc_near)))
        # Center service line (far side: from short svc line to far baseline)
        lines.append((self._court_to_pixel(cx, short_svc_far), self._court_to_pixel(cx, l)))

        return lines

    def _build_net_line(self) -> tuple:
        """Build net line in pixel coords."""
        w = self.dims["width_doubles"]
        net_y = self.dims["net"]
        p1 = self._court_to_pixel(0, net_y)
        p2 = self._court_to_pixel(w, net_y)
        return (p1, p2)

    def render_frame(
        self,
        players: list[dict],
        frame_idx: int,
        fps: int = 30,
        shuttle_trail: list = None,
    ) -> np.ndarray:
        """
        Render one frame: court wireframe + skeletons + shuttle trail.

        Args:
            players: list of player dicts from tracks JSON
            frame_idx: current frame index
            fps: video fps for timestamp
            shuttle_trail: list of recent (x, y) positions for trail (newest last)
        """
        img = np.zeros((self.height, self.width, 3), dtype=np.uint8)

        # ── Draw court lines ──
        for p1, p2 in self.court_lines:
            cv2.line(img, p1, p2, COL["court_line"], 2, cv2.LINE_AA)

        # ── Draw net (simple line at net position from court_config) ──
        net_p1, net_p2 = self.net_line
        cv2.line(img, net_p1, net_p2, COL["net_pole"], 2, cv2.LINE_AA)

        # ── Draw shuttle trail (cyan dots, fading with age) ──
        if shuttle_trail:
            n_trail = len(shuttle_trail)
            for j, pos in enumerate(shuttle_trail):
                if pos is None:
                    continue
                age = (j + 1) / n_trail  # 0→old, 1→newest
                px, py = int(pos[0]), int(pos[1])
                if 0 <= px < self.width and 0 <= py < self.height:
                    radius = max(2, int(5 * age))
                    alpha = 0.3 + 0.7 * age
                    color = tuple(int(c * alpha) for c in COL["shuttle"])
                    cv2.circle(img, (px, py), radius, color, -1, cv2.LINE_AA)

        # ── Draw players ──
        for player in players:
            role = player.get("role", "unknown")
            if role == "unknown":
                continue

            is_near = role == "near"
            skel_col = COL["near_skel"] if is_near else COL["far_skel"]
            joint_col = COL["near_joint"] if is_near else COL["far_joint"]
            text_col = COL["near_text"] if is_near else COL["far_text"]

            pose = player.get("pose", {})

            if not pose.get("valid"):
                continue

            # Get landmarks
            landmarks = pose.get("landmarks_xy") or pose.get("landmarks")
            if not landmarks:
                continue

            vis = pose.get("landmarks_vis", [1.0] * 17)
            body_angles = pose.get("body_angles", {})

            # ── Draw skeleton limbs ──
            for i1, i2 in SKELETON_LIMBS:
                if i1 >= len(landmarks) or i2 >= len(landmarks):
                    continue
                if vis[i1] < 0.3 or vis[i2] < 0.3:
                    continue

                pt1 = (int(landmarks[i1][0]), int(landmarks[i1][1]))
                pt2 = (int(landmarks[i2][0]), int(landmarks[i2][1]))

                if not (0 <= pt1[0] < self.width * 1.2 and 0 <= pt1[1] < self.height * 1.2):
                    continue
                if not (0 <= pt2[0] < self.width * 1.2 and 0 <= pt2[1] < self.height * 1.2):
                    continue

                cv2.line(img, pt1, pt2, skel_col, 2, cv2.LINE_AA)

            # ── Draw joints ──
            for idx, lm in enumerate(landmarks):
                if idx >= len(vis) or vis[idx] < 0.3:
                    continue
                pt = (int(lm[0]), int(lm[1]))
                if 0 <= pt[0] < self.width * 1.2 and 0 <= pt[1] < self.height * 1.2:
                    cv2.circle(img, pt, 4, joint_col, -1, cv2.LINE_AA)
                    cv2.circle(img, pt, 5, skel_col, 1, cv2.LINE_AA)

            # ── Body angle annotation ──
            # Angle between vertical (perpendicular to floor from mid-hip)
            # and the torso/spine line (mid-hip → mid-shoulder)
            torso_lean = body_angles.get("torso_lean", 0.0)
            # COCO 17: left_shoulder=5, right_shoulder=6, left_hip=11, right_hip=12
            if len(landmarks) > 12 and vis[5] > 0.3 and vis[11] > 0.3:
                mid_sh = (
                    int((landmarks[5][0] + landmarks[6][0]) / 2),
                    int((landmarks[5][1] + landmarks[6][1]) / 2),
                )
                mid_hip = (
                    int((landmarks[11][0] + landmarks[12][0]) / 2),
                    int((landmarks[11][1] + landmarks[12][1]) / 2),
                )

                # Torso length for reference line height
                torso_len = int(((mid_sh[0] - mid_hip[0])**2 + (mid_sh[1] - mid_hip[1])**2)**0.5)

                # Vertical reference line: straight UP from mid-hip (dashed white)
                vert_top = (mid_hip[0], mid_hip[1] - torso_len - 10)
                for dy in range(0, torso_len + 10, 8):
                    y_start = mid_hip[1] - dy
                    y_end = max(y_start - 4, vert_top[1])
                    cv2.line(img, (mid_hip[0], y_start), (mid_hip[0], y_end),
                             COL["angle_line"], 1, cv2.LINE_AA)

                # Torso/spine line: mid-hip → mid-shoulder (cyan, solid)
                cv2.line(img, mid_hip, mid_sh, COL["angle_arc"], 2, cv2.LINE_AA)

                # Small arc showing the angle between vertical and torso
                arc_radius = min(30, torso_len // 3)
                if arc_radius > 10:
                    # Angle of vertical = 90° (straight up)
                    # Angle of torso line
                    torso_angle = math.degrees(math.atan2(
                        -(mid_sh[1] - mid_hip[1]),  # negative because y goes down
                        mid_sh[0] - mid_hip[0]
                    ))
                    vert_angle = 90  # straight up
                    start_angle = min(torso_angle, vert_angle)
                    end_angle = max(torso_angle, vert_angle)
                    cv2.ellipse(img, mid_hip, (arc_radius, arc_radius),
                                0, -end_angle, -start_angle,
                                COL["angle_arc"], 1, cv2.LINE_AA)

                # Body angle text (next to mid-shoulder)
                angle_text = f"Body Angle: {abs(torso_lean):.1f} deg"
                cv2.putText(img, angle_text,
                            (mid_sh[0] + 15, mid_sh[1] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_col, 1, cv2.LINE_AA)

            # ── Leg stretch annotation ──
            leg_spread = body_angles.get("leg_spread", 0.0)
            if leg_spread > 0:
                # Normalize to 0-1 scale (30° standing → ~0, 120°+ full split → ~1)
                leg_norm = min(max((leg_spread - 20) / 100, 0), 1.0)
                leg_text = f"Leg Stretch: {leg_norm:.2f}"

                # Position below the player using hip/ankle landmarks
                # COCO 17: left_hip=11, left_ankle=15
                text_x = int(landmarks[11][0]) - 60 if len(landmarks) > 11 else 100
                text_y = int(landmarks[15][1]) + 20 if len(landmarks) > 15 else 400

                cv2.putText(img, leg_text, (text_x, text_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_col, 1, cv2.LINE_AA)

        # ── Frame info (bottom-right, subtle) ──
        t_sec = frame_idx / fps
        info = f"Frame {frame_idx} | {t_sec:.2f}s"
        cv2.putText(img, info, (self.width - 200, self.height - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, COL["text_dim"], 1, cv2.LINE_AA)

        return img


def load_shuttle_csv(csv_path: str, orig_w: int, orig_h: int, total_frames: int) -> list:
    """Load TrackNetV3 CSV. Coordinates already in original resolution."""
    import csv as csv_mod
    positions = [None] * total_frames

    with open(csv_path) as f:
        reader = csv_mod.DictReader(f)
        for row in reader:
            frame_idx = int(row["Frame"])
            visibility = int(row["Visibility"])
            x = float(row["X"])
            y = float(row["Y"])

            if visibility == 1 and 0 <= frame_idx < total_frames:
                if 0 <= x <= orig_w and 0 <= y <= orig_h:
                    positions[frame_idx] = (x, y)

    visible = sum(1 for p in positions if p is not None)
    print(f"[CourtSkeleton] Shuttle CSV: {visible}/{total_frames} visible frames")
    return positions


SHUTTLE_TRAIL_LENGTH = 20  # frames of trail


def render_court_skeleton_video(
    video_path: str,
    tracks_path: str,
    court_config_path: str,
    output_path: str,
    shuttle_csv_path: str = None,
):
    """
    Generate full-resolution court skeleton video.

    Args:
        video_path: original video (for resolution + fps)
        tracks_path: *_tracks_players.json from Phase 1
        court_config_path: Phase 0 court_config.json
        output_path: output video path
        shuttle_csv_path: TrackNetV3 CSV (optional)
    """
    # Get video dimensions
    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    # Load tracks
    with open(tracks_path) as f:
        tracks = json.load(f)

    frames = tracks["frames"]
    n = len(frames)

    # Load shuttle positions
    shuttle_positions = None
    if shuttle_csv_path and Path(shuttle_csv_path).exists():
        shuttle_positions = load_shuttle_csv(shuttle_csv_path, width, height, total)

    print(f"[CourtSkeleton] Rendering {n} frames @ {width}x{height}")

    renderer = CourtSkeletonRenderer(court_config_path, width, height)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    from collections import deque
    trail = deque(maxlen=SHUTTLE_TRAIL_LENGTH)

    for i, frame_data in enumerate(frames):
        # Build shuttle trail
        if shuttle_positions and i < len(shuttle_positions):
            trail.append(shuttle_positions[i])
        else:
            trail.append(None)

        img = renderer.render_frame(
            players=frame_data.get("players", []),
            frame_idx=frame_data["frame_idx"],
            fps=fps,
            shuttle_trail=list(trail),
        )
        writer.write(img)

        if i % 300 == 0 and i > 0:
            print(f"  [CourtSkeleton] {i}/{n} frames")

    writer.release()
    print(f"[CourtSkeleton] Saved to {output_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Court skeleton video renderer")
    parser.add_argument("--video", required=True, help="Original video (for resolution)")
    parser.add_argument("--tracks", required=True, help="*_tracks_players.json")
    parser.add_argument("--court", required=True, help="court_config.json")
    parser.add_argument("--shuttle", default=None, help="TrackNetV3 CSV file for shuttle trail")
    parser.add_argument("--output", default=None, help="Output video path")
    args = parser.parse_args()

    if args.output is None:
        stem = Path(args.tracks).stem.replace("_tracks_players", "").replace("_tracks", "")
        args.output = f"output/{stem}_court_skeleton.mp4"

    render_court_skeleton_video(args.video, args.tracks, args.court, args.output, args.shuttle)
