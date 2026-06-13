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
    "bbox_near":    (0, 255, 255),      # yellow bbox for near
    "bbox_far":     (0, 255, 255),      # yellow bbox for far
    "angle_line":   (255, 255, 255),    # white reference line
    "angle_arc":    (0, 255, 255),      # cyan arc
    "text_white":   (255, 255, 255),
    "text_dim":     (140, 140, 140),
}

# MediaPipe skeleton connections (limb pairs)
SKELETON_LIMBS = [
    # Torso
    (11, 12), (11, 23), (12, 24), (23, 24),
    # Left arm
    (11, 13), (13, 15),
    # Right arm
    (12, 14), (14, 16),
    # Left leg
    (23, 25), (25, 27),
    # Right leg
    (24, 26), (26, 28),
    # Feet
    (27, 29), (27, 31), (29, 31),
    (28, 30), (28, 32), (30, 32),
    # Hands
    (15, 17), (15, 19), (17, 19),
    (16, 18), (16, 20), (18, 20),
    # Head
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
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
    ) -> np.ndarray:
        """
        Render one frame: court wireframe + skeletons + annotations.

        Args:
            players: list of player dicts from tracks JSON
            frame_idx: current frame index
            fps: video fps for timestamp
        """
        img = np.zeros((self.height, self.width, 3), dtype=np.uint8)

        # ── Draw court lines ──
        for p1, p2 in self.court_lines:
            cv2.line(img, p1, p2, COL["court_line"], 2, cv2.LINE_AA)

        # ── Draw net (yellow rectangle frame) ──
        net_p1, net_p2 = self.net_line
        pole_h = 35  # pixels below net tape for net height

        # Top edge (net tape)
        cv2.line(img, net_p1, net_p2, COL["net_pole"], 2, cv2.LINE_AA)

        # Bottom edge
        bot_p1 = (net_p1[0], net_p1[1] + pole_h)
        bot_p2 = (net_p2[0], net_p2[1] + pole_h)
        cv2.line(img, bot_p1, bot_p2, COL["net_pole"], 2, cv2.LINE_AA)

        # Left pole
        cv2.line(img, net_p1, bot_p1, COL["net_pole"], 2, cv2.LINE_AA)
        # Pole cap above
        cv2.circle(img, net_p1, 4, COL["net_pole"], -1, cv2.LINE_AA)

        # Right pole
        cv2.line(img, net_p2, bot_p2, COL["net_pole"], 2, cv2.LINE_AA)
        # Pole cap above
        cv2.circle(img, net_p2, 4, COL["net_pole"], -1, cv2.LINE_AA)

        # ── Draw players ──
        for player in players:
            role = player.get("role", "unknown")
            if role == "unknown":
                continue

            is_near = role == "near"
            skel_col = COL["near_skel"] if is_near else COL["far_skel"]
            joint_col = COL["near_joint"] if is_near else COL["far_joint"]
            text_col = COL["near_text"] if is_near else COL["far_text"]
            bbox_col = COL["bbox_near"] if is_near else COL["bbox_far"]

            pose = player.get("pose", {})
            bbox = player.get("bbox")

            # Bounding box (yellow, thin)
            if bbox:
                x1, y1, x2, y2 = [int(v) for v in bbox]
                cv2.rectangle(img, (x1, y1), (x2, y2), bbox_col, 1, cv2.LINE_AA)

            if not pose.get("valid"):
                continue

            # Get landmarks
            landmarks = pose.get("landmarks_xy") or pose.get("landmarks")
            if not landmarks:
                continue

            vis = pose.get("landmarks_vis", [1.0] * 33)
            body_angles = pose.get("body_angles", {})

            # ── Draw skeleton limbs ──
            for i1, i2 in SKELETON_LIMBS:
                if i1 >= len(landmarks) or i2 >= len(landmarks):
                    continue
                if vis[i1] < 0.3 or vis[i2] < 0.3:
                    continue

                pt1 = (int(landmarks[i1][0]), int(landmarks[i1][1]))
                pt2 = (int(landmarks[i2][0]), int(landmarks[i2][1]))

                # Skip if points are way off screen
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
            torso_lean = body_angles.get("torso_lean", 0.0)
            if len(landmarks) > 24 and vis[11] > 0.3 and vis[23] > 0.3:
                # Draw vertical reference line from mid-shoulder
                mid_sh = (
                    int((landmarks[11][0] + landmarks[12][0]) / 2),
                    int((landmarks[11][1] + landmarks[12][1]) / 2),
                )
                mid_hip = (
                    int((landmarks[23][0] + landmarks[24][0]) / 2),
                    int((landmarks[23][1] + landmarks[24][1]) / 2),
                )

                # Vertical reference (dashed)
                ref_top = (mid_sh[0], mid_sh[1] - 40)
                for dy in range(0, 60, 8):
                    y_start = mid_sh[1] - 40 + dy
                    y_end = min(y_start + 4, mid_sh[1] + 20)
                    cv2.line(img, (mid_sh[0], y_start), (mid_sh[0], y_end),
                             COL["angle_line"], 1, cv2.LINE_AA)

                # Torso line (from mid-hip to mid-shoulder)
                cv2.line(img, mid_hip, mid_sh, COL["angle_arc"], 2, cv2.LINE_AA)

                # Body angle text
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

                # Position below the player
                if bbox:
                    text_x = int((bbox[0] + bbox[2]) / 2) - 60
                    text_y = int(bbox[3]) + 20
                else:
                    text_x = int(landmarks[23][0]) - 60 if len(landmarks) > 23 else 100
                    text_y = int(landmarks[27][1]) + 20 if len(landmarks) > 27 else 400

                cv2.putText(img, leg_text, (text_x, text_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_col, 1, cv2.LINE_AA)

        # ── Frame info (bottom-right, subtle) ──
        t_sec = frame_idx / fps
        info = f"Frame {frame_idx} | {t_sec:.2f}s"
        cv2.putText(img, info, (self.width - 200, self.height - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, COL["text_dim"], 1, cv2.LINE_AA)

        return img


def render_court_skeleton_video(
    video_path: str,
    tracks_path: str,
    court_config_path: str,
    output_path: str,
):
    """
    Generate full-resolution court skeleton video.

    Args:
        video_path: original video (for resolution + fps)
        tracks_path: *_tracks_players.json from Phase 1
        court_config_path: Phase 0 court_config.json
        output_path: output video path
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

    print(f"[CourtSkeleton] Rendering {n} frames @ {width}x{height}")

    renderer = CourtSkeletonRenderer(court_config_path, width, height)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    for i, frame_data in enumerate(frames):
        img = renderer.render_frame(
            players=frame_data.get("players", []),
            frame_idx=frame_data["frame_idx"],
            fps=fps,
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
    parser.add_argument("--output", default=None, help="Output video path")
    args = parser.parse_args()

    if args.output is None:
        stem = Path(args.tracks).stem.replace("_tracks_players", "").replace("_tracks", "")
        args.output = f"output/{stem}_court_skeleton.mp4"

    render_court_skeleton_video(args.video, args.tracks, args.court, args.output)
