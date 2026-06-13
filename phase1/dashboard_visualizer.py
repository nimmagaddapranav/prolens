"""
dashboard_visualizer.py — Composite analysis dashboard for badminton.

Creates a multi-panel visualization:
┌──────────────────┬─────────────────────────┐
│  Bird's-eye      │  Original video frame   │
│  court map       │  (with bounding boxes)  │
│  + player dots   │                         │
│  + trails        ├─────────────────────────┤
│  + metrics       │  Masked court view      │
│                  │  + red court lines      │
│                  │  + net with poles       │
│                  │  + player skeletons     │
│                  │  + angle annotations    │
└──────────────────┴─────────────────────────┘

Uses court_config.json homography to project player positions
onto a top-down court diagram with accurate real-world coordinates.
"""

import cv2
import numpy as np
from collections import deque
from typing import Optional
from dataclasses import dataclass, field

from court_geometry import CourtGeometry
from pose_estimator import LM, JOINT_ANGLES


# ─── Colors (BGR) ─────────────────────────────────────────────────
COL = {
    "bg": (20, 15, 10),           # dark background
    "court_green": (80, 160, 50), # court fill in bird's-eye
    "court_line": (255, 255, 255),# white court lines
    "court_red": (0, 0, 220),     # red court lines in masked view
    "net": (0, 200, 255),         # yellow-ish net
    "net_pole": (180, 180, 180),  # gray poles
    "near": (100, 220, 0),        # green for near player
    "near_light": (150, 255, 100),
    "far": (255, 100, 200),       # pink/magenta for far player
    "far_light": (255, 180, 230),
    "trail_near": (80, 180, 0),
    "trail_far": (200, 80, 160),
    "text": (255, 255, 255),
    "text_dim": (180, 180, 180),
    "text_green": (0, 255, 100),
    "text_pink": (255, 100, 255),
    "skeleton_near": (100, 255, 100),
    "skeleton_far": (255, 150, 220),
    "angle_text": (0, 255, 255),  # cyan for angle labels
}

# Skeleton connections for drawing
SKELETON_LIMBS = [
    ("left_shoulder", "right_shoulder"), ("left_hip", "right_hip"),
    ("left_shoulder", "left_hip"), ("right_shoulder", "right_hip"),
    ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
    ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
    ("left_wrist", "left_index"), ("right_wrist", "right_index"),
    ("left_ankle", "left_foot_index"), ("right_ankle", "right_foot_index"),
]


@dataclass
class PlayerMetrics:
    """Accumulated metrics for a tracked player."""

    track_id: int
    role: str = ""
    trail: deque = field(default_factory=lambda: deque(maxlen=90))  # ~3 sec @ 30fps
    cumulative_dist: float = 0.0
    prev_court_pos: Optional[np.ndarray] = None
    current_speed: float = 0.0  # m/s
    body_angle: float = 0.0
    leg_spread: float = 0.0


class DashboardVisualizer:
    """
    Creates the full analysis dashboard frame.
    """

    # Bird's-eye court dimensions in the rendered image
    COURT_MAP_W = 320
    COURT_MAP_H = 640
    COURT_MARGIN = 30  # pixels margin around court in map

    def __init__(
        self,
        court_geometry: CourtGeometry,
        fps: int = 30,
    ):
        self.court = court_geometry
        self.fps = fps

        # Player metrics accumulators — keyed by ROLE for ID stability
        self.metrics: dict[str, PlayerMetrics] = {}

        # Court real dimensions
        self.court_w = court_geometry.dims["width_doubles"]   # 6.1m
        self.court_l = court_geometry.dims["length"]          # 13.4m
        self.net_y = court_geometry.dims["net"]               # 6.7m

        # Compute scaling for bird's-eye view
        map_inner_w = self.COURT_MAP_W - 2 * self.COURT_MARGIN
        map_inner_h = self.COURT_MAP_H - 2 * self.COURT_MARGIN
        self.map_scale_x = map_inner_w / self.court_w
        self.map_scale_y = map_inner_h / self.court_l
        self.map_offset_x = self.COURT_MARGIN
        self.map_offset_y = self.COURT_MARGIN

        # Pre-render the static court map background
        self._court_map_bg = self._render_court_map_background()

    def _court_to_map(self, cx: float, cy: float) -> tuple[int, int]:
        """Convert court coordinates (meters) to bird's-eye map pixel coords.
        Y is flipped: court y=0 (near baseline) → bottom, y=13.4 (far) → top.
        """
        px = int(cx * self.map_scale_x + self.map_offset_x)
        py = int((self.court_l - cy) * self.map_scale_y + self.map_offset_y)
        return px, py

    def _render_court_map_background(self) -> np.ndarray:
        """Pre-render the static bird's-eye court diagram."""
        img = np.zeros((self.COURT_MAP_H, self.COURT_MAP_W, 3), dtype=np.uint8)
        img[:] = COL["bg"]

        dims = self.court.dims
        w = dims["width_doubles"]
        l = dims["length"]
        sw = dims["width_singles"] + dims["singles_offset"]
        so = dims["singles_offset"]
        net = dims["net"]
        ssn = dims["short_svc_near"]
        ssf = dims["short_svc_far"]
        lsn = dims["long_svc_near"]
        lsf = dims["long_svc_far"]
        cx = dims["center_x"]

        # Court fill
        tl = self._court_to_map(0, 0)
        br = self._court_to_map(w, l)
        cv2.rectangle(img, tl, br, COL["court_green"], -1)

        # Outer boundary (doubles)
        self._draw_court_line(img, 0, 0, w, 0)   # near baseline
        self._draw_court_line(img, 0, l, w, l)   # far baseline
        self._draw_court_line(img, 0, 0, 0, l)   # left sideline
        self._draw_court_line(img, w, 0, w, l)   # right sideline

        # Singles sidelines
        self._draw_court_line(img, so, 0, so, l)
        self._draw_court_line(img, w - so, 0, w - so, l)

        # Net line
        self._draw_court_line(img, 0, net, w, net, color=(0, 200, 255), thickness=2)

        # Service lines
        self._draw_court_line(img, so, ssn, w - so, ssn)
        self._draw_court_line(img, so, ssf, w - so, ssf)

        # Long service lines (doubles)
        self._draw_court_line(img, 0, lsn, w, lsn)
        self._draw_court_line(img, 0, lsf, w, lsf)

        # Center service line (baseline to service line on each half, NOT through net)
        self._draw_court_line(img, cx, 0, cx, ssn)     # near: baseline to service line
        self._draw_court_line(img, cx, ssf, cx, l)     # far: service line to baseline

        return img

    def _draw_court_line(
        self, img, x1, y1, x2, y2,
        color=None, thickness=1,
    ):
        """Draw a line on the bird's-eye court using court coordinates."""
        if color is None:
            color = COL["court_line"]
        pt1 = self._court_to_map(x1, y1)
        pt2 = self._court_to_map(x2, y2)
        cv2.line(img, pt1, pt2, color, thickness, cv2.LINE_AA)

    def _get_metrics(self, track_id: int, role: str) -> PlayerMetrics:
        """Get or create metrics for a player, keyed by ROLE for ID stability."""
        if role not in self.metrics:
            self.metrics[role] = PlayerMetrics(
                track_id=track_id, role=role
            )
        m = self.metrics[role]
        m.track_id = track_id  # update to current ID (may change)
        m.role = role
        return m

    def _update_metrics(
        self,
        player,
        pose_result,
        court_pos: np.ndarray,
    ) -> PlayerMetrics:
        """Update accumulated metrics for a player."""
        m = self._get_metrics(player.track_id, player.role)

        # Add to trail
        m.trail.append(court_pos.copy())

        # Distance & speed
        if m.prev_court_pos is not None:
            delta = np.linalg.norm(court_pos - m.prev_court_pos)
            if delta < 2.0:  # sanity: ignore teleports > 2m/frame
                m.cumulative_dist += delta
                m.current_speed = delta * self.fps  # m/s
            else:
                m.current_speed = 0.0
        m.prev_court_pos = court_pos.copy()

        # Body angles from pose
        if pose_result and pose_result.valid:
            m.body_angle = pose_result.body_angles.get("torso_lean", 0.0)
            m.leg_spread = pose_result.body_angles.get("leg_spread", 0.0)

        return m

    def render_panels(
        self,
        frame: np.ndarray,
        players: list,
        pose_results: list,
        frame_idx: int = 0,
    ) -> dict[str, np.ndarray]:
        """
        Render each panel individually at full resolution.

        Returns:
            dict with keys: 'map', 'frame', 'masked', 'composite'
        """
        h, w = frame.shape[:2]
        pose_by_id = {pr.track_id: pr for pr in pose_results} if pose_results else {}

        # Update metrics for all players
        for player in players:
            fp = player.foot_point
            court_pos = self.court.get_court_position_meters(fp)
            pr = pose_by_id.get(player.track_id)
            self._update_metrics(player, pr, court_pos)

        # Build panels at native resolution
        map_panel = self._render_court_map(players, frame_idx)
        frame_panel = self._render_frame_panel(frame, players)
        masked_panel = self._render_masked_panel(frame, players, pose_by_id)

        # Composite
        composite = self._compose_dashboard(map_panel, frame_panel, masked_panel)

        return {
            "map": map_panel,
            "frame": frame_panel,
            "masked": masked_panel,
            "composite": composite,
        }

    def _compose_dashboard(
        self,
        map_panel: np.ndarray,
        frame_panel: np.ndarray,
        masked_panel: np.ndarray,
    ) -> np.ndarray:
        """Combine panels into the composite dashboard layout."""
        map_h = map_panel.shape[0]
        half_h = map_h // 2

        frame_resized = cv2.resize(
            frame_panel, (frame_panel.shape[1], half_h)
        )
        masked_resized = cv2.resize(
            masked_panel, (masked_panel.shape[1], map_h - half_h)
        )

        right_stack = np.vstack([frame_resized, masked_resized])

        map_resized = cv2.resize(
            map_panel, (self.COURT_MAP_W, right_stack.shape[0])
        )

        return np.hstack([map_resized, right_stack])

    def render(
        self,
        frame: np.ndarray,
        players: list,
        pose_results: list,
        frame_idx: int = 0,
    ) -> np.ndarray:
        """
        Render the full dashboard frame.

        Args:
            frame: original BGR video frame
            players: list of PlayerTrack objects
            pose_results: list of PoseResult objects
            frame_idx: current frame index

        Returns:
            Composite dashboard frame (BGR)
        """
        h, w = frame.shape[:2]
        pose_by_id = {pr.track_id: pr for pr in pose_results} if pose_results else {}

        # Update metrics for all players
        for player in players:
            fp = player.foot_point
            court_pos = self.court.get_court_position_meters(fp)
            pr = pose_by_id.get(player.track_id)
            self._update_metrics(player, pr, court_pos)

        # ─── Build panels ───
        # Left panel: bird's-eye court map
        map_panel = self._render_court_map(players, frame_idx)

        # Top-right: original frame with boxes
        frame_panel = self._render_frame_panel(frame, players)

        # Bottom-right: masked court view with skeletons
        masked_panel = self._render_masked_panel(
            frame, players, pose_by_id
        )

        return self._compose_dashboard(map_panel, frame_panel, masked_panel)

    def _render_court_map(self, players, frame_idx) -> np.ndarray:
        """Render the bird's-eye court map with player positions and trails."""
        img = self._court_map_bg.copy()

        for player in players:
            m = self.metrics.get(player.role)
            if m is None:
                continue

            is_near = m.role == "near"
            dot_col = COL["near"] if is_near else COL["far"]
            trail_col = COL["trail_near"] if is_near else COL["trail_far"]
            text_col = COL["text_green"] if is_near else COL["text_pink"]

            # Draw trail
            trail_pts = list(m.trail)
            for i in range(1, len(trail_pts)):
                alpha = i / len(trail_pts)
                pt1 = self._court_to_map(trail_pts[i - 1][0], trail_pts[i - 1][1])
                pt2 = self._court_to_map(trail_pts[i][0], trail_pts[i][1])
                thickness = max(1, int(alpha * 3))
                cv2.line(img, pt1, pt2, trail_col, thickness, cv2.LINE_AA)

            # Draw current position dot
            if len(trail_pts) > 0:
                pos = trail_pts[-1]
                px, py = self._court_to_map(pos[0], pos[1])
                cv2.circle(img, (px, py), 8, dot_col, -1, cv2.LINE_AA)
                cv2.circle(img, (px, py), 9, (255, 255, 255), 1, cv2.LINE_AA)

                # Player number inside dot
                num = "1" if is_near else "2"
                (tw, th), _ = cv2.getTextSize(
                    num, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1
                )
                cv2.putText(
                    img, num, (px - tw // 2, py + th // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (0, 0, 0), 1, cv2.LINE_AA,
                )

                # Direction arrow (from previous position)
                if len(trail_pts) > 1:
                    prev = trail_pts[-2]
                    ppx, ppy = self._court_to_map(prev[0], prev[1])
                    dx, dy = px - ppx, py - ppy
                    dist = (dx**2 + dy**2) ** 0.5
                    if dist > 2:
                        # Normalize and draw arrow tip
                        ndx, ndy = dx / dist, dy / dist
                        arrow_len = 12
                        ax = int(px + ndx * arrow_len)
                        ay = int(py + ndy * arrow_len)
                        cv2.arrowedLine(
                            img, (px, py), (ax, ay),
                            dot_col, 2, cv2.LINE_AA, tipLength=0.5,
                        )

        # ─── Cumulative distance labels on the map ───
        for player in players:
            m = self.metrics.get(player.role)
            if m is None:
                continue
            is_near = m.role == "near"
            text_col = COL["text_green"] if is_near else COL["text_pink"]
            label = "Near" if is_near else "Far"

            if is_near:
                # Near player label at bottom of court
                cy = self.COURT_MAP_H - 8
            else:
                # Far player label at top of court
                cy = 15

            text = f"cumulative distance of"
            cv2.putText(
                img, text, (5, cy),
                cv2.FONT_HERSHEY_SIMPLEX, 0.3, text_col, 1, cv2.LINE_AA,
            )
            text2 = f"{label} player: {m.cumulative_dist:.2f}m"
            cv2.putText(
                img, text2, (5, cy + 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, text_col, 1, cv2.LINE_AA,
            )

        # ─── Metrics text overlay ───
        y_text = self.COURT_MAP_H + 10
        # We'll put metrics below the court map — extend the image
        metrics_h = 200
        extended = np.zeros(
            (self.COURT_MAP_H + metrics_h, self.COURT_MAP_W, 3),
            dtype=np.uint8,
        )
        extended[:] = COL["bg"]
        extended[: self.COURT_MAP_H, :] = img

        # Title
        cv2.putText(
            extended,
            "Player Positions & Trails",
            (8, self.COURT_MAP_H + 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, COL["text"], 1, cv2.LINE_AA,
        )

        y_off = self.COURT_MAP_H + 45
        # Sort: near player first, far player second
        sorted_players = sorted(
            players, key=lambda p: (0 if p.role == "near" else 1)
        )
        for player in sorted_players:
            m = self.metrics.get(player.role)
            if m is None:
                continue

            is_near = m.role == "near"
            text_col = COL["text_green"] if is_near else COL["text_pink"]
            label = "Near Player" if is_near else "Far Player"

            cv2.putText(
                extended, label, (8, y_off),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, text_col, 1, cv2.LINE_AA,
            )
            y_off += 18

            lines = [
                f"Distance: {m.cumulative_dist:.2f}m",
                f"Speed: {m.current_speed:.2f}m/s",
                f"Body Angle: {m.body_angle:.1f} deg",
                f"Leg Spread: {m.leg_spread:.1f} deg",
            ]
            for line in lines:
                cv2.putText(
                    extended, line, (12, y_off),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, COL["text_dim"], 1, cv2.LINE_AA,
                )
                y_off += 16
            y_off += 8

        # Frame info
        t_sec = frame_idx / self.fps
        cv2.putText(
            extended,
            f"t = {t_sec:.2f}s  (frame {frame_idx})",
            (8, extended.shape[0] - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.35, COL["text_dim"], 1, cv2.LINE_AA,
        )

        return extended

    def _render_frame_panel(
        self, frame: np.ndarray, players: list,
    ) -> np.ndarray:
        """Render the original frame with bounding boxes and labels."""
        vis = frame.copy()

        for player in players:
            is_near = player.role == "near"
            color = COL["near"] if is_near else COL["far"]
            x1, y1, x2, y2 = player.bbox.astype(int)

            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

            label = f"{player.role.upper()} (ID:{player.track_id})"
            (tw, th), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            cv2.rectangle(vis, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
            cv2.putText(
                vis, label, (x1 + 2, y1 - 3),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA,
            )

        return vis

    def _render_masked_panel(
        self, frame: np.ndarray, players: list,
        pose_by_id: dict,
    ) -> np.ndarray:
        """
        Render the masked court view:
        - Black background, only court area visible
        - Court lines in red
        - Net with poles
        - Player skeletons with angle annotations
        """
        h, w = frame.shape[:2]
        masked = np.zeros_like(frame)

        # Court mask — show only the court area from the original frame
        court_mask = self.court.get_court_mask(frame.shape)
        masked[court_mask > 0] = frame[court_mask > 0]

        # Darken the court slightly for better skeleton visibility
        masked = (masked * 0.6).astype(np.uint8)

        # ─── Draw court lines in red ───
        dims = self.court.dims
        cw = dims["width_doubles"]
        cl = dims["length"]
        so = dims["singles_offset"]
        net = dims["net"]
        ssn = dims["short_svc_near"]
        ssf = dims["short_svc_far"]
        lsn = dims["long_svc_near"]
        lsf = dims["long_svc_far"]
        cx = dims["center_x"]

        line_pairs = [
            # Outer boundary
            (0, 0, cw, 0), (0, cl, cw, cl),
            (0, 0, 0, cl), (cw, 0, cw, cl),
            # Singles sidelines
            (so, 0, so, cl), (cw - so, 0, cw - so, cl),
            # Service lines
            (so, ssn, cw - so, ssn), (so, ssf, cw - so, ssf),
            # Long service lines
            (0, lsn, cw, lsn), (0, lsf, cw, lsf),
            # Center line (service line to baseline on each half, NOT through net)
            (cx, 0, cx, ssn),
            (cx, ssf, cx, cl),
        ]

        for x1, y1, x2, y2 in line_pairs:
            pt1_court = np.array([[x1, y1]], dtype=np.float64)
            pt2_court = np.array([[x2, y2]], dtype=np.float64)
            pt1_px = self.court._court_to_pixel(pt1_court)[0].astype(int)
            pt2_px = self.court._court_to_pixel(pt2_court)[0].astype(int)
            cv2.line(
                masked,
                (pt1_px[0], pt1_px[1]),
                (pt2_px[0], pt2_px[1]),
                COL["court_red"], 2, cv2.LINE_AA,
            )

        # ─── Draw net with poles ───
        net_left = self.court._court_to_pixel(
            np.array([[0, net]], dtype=np.float64)
        )[0].astype(int)
        net_right = self.court._court_to_pixel(
            np.array([[cw, net]], dtype=np.float64)
        )[0].astype(int)

        # Net line
        cv2.line(
            masked,
            (net_left[0], net_left[1]),
            (net_right[0], net_right[1]),
            COL["net"], 2, cv2.LINE_AA,
        )

        # Poles (small vertical lines at net endpoints)
        pole_h = 25  # pixels
        for pole_x, pole_y in [(net_left[0], net_left[1]), (net_right[0], net_right[1])]:
            cv2.line(
                masked,
                (pole_x, pole_y - pole_h),
                (pole_x, pole_y + 3),
                COL["net_pole"], 3, cv2.LINE_AA,
            )
            # Pole top cap
            cv2.circle(masked, (pole_x, pole_y - pole_h), 4, COL["net_pole"], -1)

        # ─── Draw player skeletons + angles ───
        for player in players:
            pr = pose_by_id.get(player.track_id)
            is_near = player.role == "near"
            skel_col = COL["skeleton_near"] if is_near else COL["skeleton_far"]

            # Bounding box (yellow for near, red-ish for far)
            x1, y1, x2, y2 = player.bbox.astype(int)
            box_col = (0, 255, 255) if is_near else (0, 100, 255)
            cv2.rectangle(masked, (x1, y1), (x2, y2), box_col, 2)

            if pr and pr.valid:
                lm = pr.landmarks_global

                # Draw skeleton limbs
                for start_name, end_name in SKELETON_LIMBS:
                    s_idx, e_idx = LM[start_name], LM[end_name]
                    if lm[s_idx, 2] < 0.4 or lm[e_idx, 2] < 0.4:
                        continue
                    pt1 = (int(lm[s_idx, 0]), int(lm[s_idx, 1]))
                    pt2 = (int(lm[e_idx, 0]), int(lm[e_idx, 1]))
                    cv2.line(masked, pt1, pt2, skel_col, 2, cv2.LINE_AA)

                # Draw keypoints
                for name in ["nose", "left_shoulder", "right_shoulder",
                             "left_elbow", "right_elbow", "left_wrist",
                             "right_wrist", "left_hip", "right_hip",
                             "left_knee", "right_knee", "left_ankle",
                             "right_ankle"]:
                    idx = LM[name]
                    if lm[idx, 2] < 0.4:
                        continue
                    pt = (int(lm[idx, 0]), int(lm[idx, 1]))
                    cv2.circle(masked, pt, 3, skel_col, -1)

                # ─── Angle annotations ───
                m = self.metrics.get(player.role)

                # Body angle (at shoulder midpoint)
                if pr.body_angles.get("torso_lean") is not None:
                    mid_sh = (lm[LM["left_shoulder"], :2] + lm[LM["right_shoulder"], :2]) / 2
                    bx, by = int(mid_sh[0]) + 10, int(mid_sh[1]) - 10
                    text = f"Body Angle: {abs(pr.body_angles['torso_lean']):.1f} deg"
                    cv2.putText(
                        masked, text, (bx, by),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        COL["angle_text"], 1, cv2.LINE_AA,
                    )

                # Leg spread at hip area
                if pr.body_angles.get("leg_spread") is not None:
                    mid_hip = (lm[LM["left_hip"], :2] + lm[LM["right_hip"], :2]) / 2

                    # Show as ratio (normalized 0-1 where 1 = full split ~180 deg)
                    spread_deg = pr.body_angles["leg_spread"]
                    spread_ratio = min(spread_deg / 120.0, 1.0)  # normalize to ~120 deg max

                    bx, by = int(mid_hip[0]) + 10, int(mid_hip[1]) + 5
                    text = f"Leg Stretch: {spread_ratio:.2f} : {spread_deg:.1f} deg"
                    cv2.putText(
                        masked, text, (bx, by),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        COL["angle_text"], 1, cv2.LINE_AA,
                    )

                # Leg stretch at each knee
                for side in ["left", "right"]:
                    key = f"{side}_knee"
                    if key in pr.joint_angles:
                        knee_idx = LM[f"{side}_knee"]
                        if lm[knee_idx, 2] > 0.4:
                            kx = int(lm[knee_idx, 0]) + 8
                            ky = int(lm[knee_idx, 1]) + 12
                            knee_angle = pr.joint_angles[key]
                            stretch = 1.0 - (knee_angle / 180.0)
                            text = f"Leg Stretch: {stretch:.2f}"
                            cv2.putText(
                                masked, text, (kx, ky),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                                COL["angle_text"], 1, cv2.LINE_AA,
                            )

        # ─── Draw shuttle trail dots (placeholder for Phase 2) ───
        # This will be populated when we add shuttle detection

        return masked

    def reset_metrics(self):
        """Reset all accumulated metrics (e.g., between games)."""
        self.metrics.clear()
