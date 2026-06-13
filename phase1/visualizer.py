"""
visualizer.py — Annotates frames with player detections, tracks,
court overlay, and pose skeletons with angle annotations.
"""

import cv2
import numpy as np
from typing import Optional

from pose_estimator import LM


# ─── Colors (BGR) ─────────────────────────────────────────────────
ROLE_COLORS = {
    "near": (0, 220, 100),    # green
    "far": (220, 140, 0),     # blue-ish
    "unknown": (128, 128, 128),
}

COURT_COLOR = (255, 200, 0)   # cyan for court outline
NET_COLOR = (0, 0, 255)       # red for net line

# Skeleton limb colors — group by body region
SKELETON_COLORS = {
    "torso": (200, 200, 200),
    "left_arm": (0, 220, 100),   # green
    "right_arm": (220, 140, 0),  # blue
    "left_leg": (0, 180, 80),    # darker green
    "right_leg": (180, 110, 0),  # darker blue
}

# ─── Skeleton connections ─────────────────────────────────────────
# (start_landmark, end_landmark, color_group)
SKELETON_CONNECTIONS = [
    # Torso
    ("left_shoulder", "right_shoulder", "torso"),
    ("left_hip", "right_hip", "torso"),
    ("left_shoulder", "left_hip", "torso"),
    ("right_shoulder", "right_hip", "torso"),
    # Left arm
    ("left_shoulder", "left_elbow", "left_arm"),
    ("left_elbow", "left_wrist", "left_arm"),
    # Right arm
    ("right_shoulder", "right_elbow", "right_arm"),
    ("right_elbow", "right_wrist", "right_arm"),
    # Left leg
    ("left_hip", "left_knee", "left_leg"),
    ("left_knee", "left_ankle", "left_leg"),
    # Right leg
    ("right_hip", "right_knee", "right_leg"),
    ("right_knee", "right_ankle", "right_leg"),
]

# Key joint angles to display on the visualization (subset to avoid clutter)
DISPLAY_ANGLES = {
    "right_elbow", "left_elbow",
    "right_shoulder", "left_shoulder",
    "right_knee", "left_knee",
}

# Key body angles to display
DISPLAY_BODY_ANGLES = {"torso_lean", "trunk_flexion"}

# Minimum visibility to draw a landmark/limb
MIN_VIS = 0.4


class Visualizer:
    """Draw tracking results, pose skeletons, and angle annotations."""

    def __init__(
        self,
        court_geometry=None,
        show_court: bool = True,
        show_skeleton: bool = True,
        show_angles: bool = True,
    ):
        self.court = court_geometry
        self.show_court = show_court
        self.show_skeleton = show_skeleton
        self.show_angles = show_angles

    def draw_frame(
        self,
        frame: np.ndarray,
        players: list,
        frame_idx: int = 0,
        pose_results: Optional[list] = None,
    ) -> np.ndarray:
        """
        Annotate a frame with player tracks, skeletons, and court overlay.

        Args:
            frame: BGR image
            players: list of PlayerTrack objects
            frame_idx: current frame index
            pose_results: list of PoseResult objects (optional)

        Returns:
            Annotated BGR image
        """
        vis = frame.copy()

        # 1. Court overlay
        if self.show_court and self.court is not None:
            self._draw_court(vis)

        # Build pose lookup
        pose_by_id = {}
        if pose_results:
            pose_by_id = {pr.track_id: pr for pr in pose_results}

        # 2. Player detections + tracks + skeletons
        for player in players:
            color = ROLE_COLORS.get(player.role, ROLE_COLORS["unknown"])
            x1, y1, x2, y2 = player.bbox.astype(int)

            # Bounding box
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

            # Label
            label = f"ID:{player.track_id} [{player.role}] {player.confidence:.2f}"
            (tw, th), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1
            )
            cv2.rectangle(
                vis, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1
            )
            cv2.putText(
                vis, label, (x1 + 2, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA,
            )

            # Foot point marker
            fp = player.foot_point.astype(int)
            cv2.circle(vis, (fp[0], fp[1]), 5, color, -1)
            cv2.circle(vis, (fp[0], fp[1]), 7, (255, 255, 255), 1)

            # Skeleton overlay
            pr = pose_by_id.get(player.track_id)
            if self.show_skeleton and pr and pr.valid:
                self._draw_skeleton(vis, pr, color)
                if self.show_angles:
                    self._draw_angles(vis, pr, color)

        # 3. Info bar
        pose_info = ""
        if pose_results:
            valid = sum(1 for pr in pose_results if pr.valid)
            pose_info = f"  |  Poses: {valid}/{len(pose_results)}"
        info = f"Frame: {frame_idx}  |  Players: {len(players)}{pose_info}"
        cv2.putText(
            vis, info, (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA,
        )

        return vis

    def _draw_skeleton(self, vis: np.ndarray, pr, player_color: tuple):
        """Draw skeleton limbs and joint keypoints."""
        lm = pr.landmarks_global  # (33, 3): x, y, visibility

        # Draw limbs
        for start_name, end_name, group in SKELETON_CONNECTIONS:
            s_idx = LM[start_name]
            e_idx = LM[end_name]

            if lm[s_idx, 2] < MIN_VIS or lm[e_idx, 2] < MIN_VIS:
                continue

            pt1 = (int(lm[s_idx, 0]), int(lm[s_idx, 1]))
            pt2 = (int(lm[e_idx, 0]), int(lm[e_idx, 1]))
            color = SKELETON_COLORS.get(group, (200, 200, 200))

            cv2.line(vis, pt1, pt2, color, 2, cv2.LINE_AA)

        # Draw keypoints (only major joints)
        major_joints = [
            "left_shoulder", "right_shoulder",
            "left_elbow", "right_elbow",
            "left_wrist", "right_wrist",
            "left_hip", "right_hip",
            "left_knee", "right_knee",
            "left_ankle", "right_ankle",
            "nose",
        ]
        for name in major_joints:
            idx = LM[name]
            if lm[idx, 2] < MIN_VIS:
                continue
            pt = (int(lm[idx, 0]), int(lm[idx, 1]))
            cv2.circle(vis, pt, 4, player_color, -1)
            cv2.circle(vis, pt, 5, (255, 255, 255), 1)

    def _draw_angles(self, vis: np.ndarray, pr, player_color: tuple):
        """Draw joint angle values at the vertex landmarks."""
        lm = pr.landmarks_global

        # Joint angles — show at the vertex joint
        for angle_name, angle_val in pr.joint_angles.items():
            if angle_name not in DISPLAY_ANGLES:
                continue

            # The vertex is the middle landmark in the angle definition
            from pose_estimator import JOINT_ANGLES
            _, vertex_name, _ = JOINT_ANGLES[angle_name]
            v_idx = LM[vertex_name]

            if lm[v_idx, 2] < MIN_VIS:
                continue

            px = int(lm[v_idx, 0]) + 8
            py = int(lm[v_idx, 1]) - 4

            text = f"{angle_val:.0f}"
            cv2.putText(
                vis, text, (px, py),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                (0, 0, 0), 2, cv2.LINE_AA,  # outline
            )
            cv2.putText(
                vis, text, (px, py),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                (0, 255, 255), 1, cv2.LINE_AA,
            )

        # Body angles — show near the torso
        if pr.body_angles and DISPLAY_BODY_ANGLES.intersection(pr.body_angles):
            mid_shoulder = (
                lm[LM["left_shoulder"], :2] + lm[LM["right_shoulder"], :2]
            ) / 2
            bx = int(mid_shoulder[0]) - 40
            by = int(mid_shoulder[1]) - 16
            y_off = 0

            for name in DISPLAY_BODY_ANGLES:
                if name not in pr.body_angles:
                    continue
                val = pr.body_angles[name]
                short = name.replace("_", " ").title()
                text = f"{short}: {val:.0f}"
                cv2.putText(
                    vis, text, (bx, by + y_off),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3,
                    (0, 0, 0), 2, cv2.LINE_AA,
                )
                cv2.putText(
                    vis, text, (bx, by + y_off),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3,
                    (255, 200, 0), 1, cv2.LINE_AA,
                )
                y_off += 14

    def _court_projection_is_valid(self) -> bool:
        """
        Return False if the court-to-pixel homography is degenerate —
        i.e. all four court corners project to nearly the same pixel.
        This happens when too few / clustered keypoints were used for calibration.
        """
        try:
            H = np.array(self.court.config["homography_court_to_pixel"])
            w, l = 6.10, 13.40
            pixels = []
            for cx, cy in [(0, 0), (w, 0), (w, l), (0, l)]:
                pt = H @ np.array([cx, cy, 1.0])
                pixels.append(pt[:2] / pt[2])
            pixels = np.array(pixels)
            spread = np.max(np.linalg.norm(pixels - pixels.mean(axis=0), axis=1))
            return float(spread) > 20.0   # corners must span >20px
        except Exception:
            return False

    @staticmethod
    def _draw_dashed_polygon(vis: np.ndarray, pts: np.ndarray,
                              color, thickness: int = 2,
                              dash_len: int = 12, gap_len: int = 6):
        """Draw a closed dashed polygon by walking each edge in dash/gap steps."""
        n = len(pts)
        for i in range(n):
            p1 = pts[i].astype(float)
            p2 = pts[(i + 1) % n].astype(float)
            edge = p2 - p1
            length = np.linalg.norm(edge)
            if length < 1:
                continue
            unit = edge / length
            d = 0.0
            draw = True
            while d < length:
                seg_len = dash_len if draw else gap_len
                d_end = min(d + seg_len, length)
                if draw:
                    a = (p1 + unit * d).astype(int)
                    b = (p1 + unit * d_end).astype(int)
                    cv2.line(vis, tuple(a), tuple(b), color, thickness, cv2.LINE_AA)
                d = d_end
                draw = not draw

    def _draw_court(self, vis: np.ndarray):
        """Draw court polygon outline and net line."""
        if not self._court_projection_is_valid():
            h, w = vis.shape[:2]
            cv2.putText(vis, "⚠ COURT CALIBRATION DEGENERATE",
                        (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 0, 255), 2, cv2.LINE_AA)
            return

        # Court boundary (expanded polygon — filter zone)
        pts = self.court.expanded_polygon.astype(np.int32)
        cv2.polylines(vis, [pts], True, COURT_COLOR, 2, cv2.LINE_AA)

        # Doubles court boundary — dotted yellow (matches Phase 0 overlay style)
        YELLOW = (0, 204, 255)   # BGR equivalent of #ffcc00
        pts_exact = self.court.court_polygon.astype(np.int32)
        self._draw_dashed_polygon(vis, pts_exact, YELLOW, thickness=2)

        # Singles court boundary
        if hasattr(self.court, "singles_polygon"):
            pts_singles = self.court.singles_polygon.astype(np.int32)
            cv2.polylines(
                vis, [pts_singles], True, (180, 105, 255), 1, cv2.LINE_AA
            )

        # Net line (projected from real court coords, not horizontal)
        if hasattr(self.court, "net_line_pixels"):
            pt1 = self.court.net_line_pixels[0].astype(int)
            pt2 = self.court.net_line_pixels[1].astype(int)
            cv2.line(
                vis, (pt1[0], pt1[1]), (pt2[0], pt2[1]),
                NET_COLOR, 2, cv2.LINE_AA,
            )
            label_x = pt2[0] + 5
            label_y = pt2[1] - 5
            cv2.putText(
                vis, "net", (label_x, label_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, NET_COLOR, 1,
            )
        else:
            # Fallback: horizontal midline
            h, w = vis.shape[:2]
            mid_y = int(self.court.midline_y)
            cv2.line(vis, (0, mid_y), (w, mid_y), NET_COLOR, 1, cv2.LINE_AA)
