"""
shuttle_detector.py — TrackNetV3 shuttlecock detector with court X-bounds filter.

Adjacent court rejection:
  The adjacent court is LEFT or RIGHT of our court. So the shuttle's
  X pixel coordinate must fall between our court's sidelines.

  Court polygon (trapezoid) defines the valid X range at each Y level:
    Far end (top of frame):   narrow X range (109 to 657)
    Near end (bottom):        wide X range (935 to 1956)

  For shuttle IN FLIGHT (above court), we use the far-end X range
  since that's the narrowest and most restrictive.

  This simple X check filters adjacent court shuttles without
  the broken homography or airspace polygon.
"""

import csv
import json
import subprocess
import tempfile
import cv2
import numpy as np
from pathlib import Path
from collections import deque
from dataclasses import dataclass
from typing import Optional
from enum import Enum


class ShuttleState(Enum):
    IN_FLIGHT = "in_flight"
    ON_GROUND = "on_ground"
    AT_NET = "at_net"
    NOT_VISIBLE = "not_visible"


@dataclass
class ShuttleDetection:
    frame_idx: int
    state: ShuttleState = ShuttleState.NOT_VISIBLE
    position: Optional[np.ndarray] = None
    confidence: float = 0.0
    speed_px: float = 0.0
    n_candidates: int = 0


TRACKNET_W = 512
TRACKNET_H = 288
STATIONARY_SPEED = 3.0
STATIONARY_FRAMES = 5


class ShuttleDetector:
    """
    TrackNetV3 shuttle detector with court sideline X-bounds filter.
    """

    def __init__(
        self,
        court_config_path: str,
        tracknet_repo: str = "TrackNetV3",
        tracknet_ckpt: str = "TrackNetV3/ckpts/TrackNet_best.pt",
        inpaintnet_ckpt: str = "TrackNetV3/ckpts/InpaintNet_best.pt",
    ):
        self.tracknet_repo = Path(tracknet_repo).resolve()
        self.tracknet_ckpt = Path(tracknet_ckpt).resolve()
        self.inpaintnet_ckpt = Path(inpaintnet_ckpt).resolve()

        predict_py = self.tracknet_repo / "predict.py"
        if not predict_py.exists():
            raise FileNotFoundError(f"predict.py not found at {predict_py}")
        if not self.tracknet_ckpt.exists():
            raise FileNotFoundError(f"TrackNet ckpt not found at {self.tracknet_ckpt}")
        if not self.inpaintnet_ckpt.exists():
            raise FileNotFoundError(f"InpaintNet ckpt not found at {self.inpaintnet_ckpt}")

        # Load court config
        with open(court_config_path) as f:
            cc = json.load(f)
        self.court_dims = cc["court_dimensions"]

        # Build court polygon in pixels for X-bounds filtering
        H_c2p = np.array(cc["homography_court_to_pixel"], dtype=np.float64)
        w = self.court_dims["width_doubles"]
        l = self.court_dims["length"]

        corners_court = np.array([[0,0],[w,0],[w,l],[0,l]], dtype=np.float64)
        pts_h = np.column_stack([corners_court, np.ones(4)])
        proj = (H_c2p @ pts_h.T).T
        self.court_polygon = (proj[:, :2] / proj[:, 2:3]).astype(np.float32)
        # Order: [near-left, near-right, far-right, far-left]

        # Build left and right sideline equations for X-bounds
        # Left sideline: near-left → far-left
        # Right sideline: near-right → far-right
        self.left_line = (self.court_polygon[0], self.court_polygon[3])   # near-left → far-left
        self.right_line = (self.court_polygon[1], self.court_polygon[2])  # near-right → far-right

        # X margin: allow shuttle to be slightly outside sideline (10% of court width at that level)
        self.x_margin_ratio = 0.15

        print(f"[Shuttle] TrackNetV3 + court X-bounds filter")
        print(f"  Court polygon (px): {self.court_polygon.astype(int).tolist()}")
        print(f"  Far X range: {self.court_polygon[3,0]:.0f} to {self.court_polygon[2,0]:.0f}")

    def _interpolate_x_at_y(self, line_start, line_end, y):
        """Interpolate X position along a line at given Y."""
        y1, y2 = line_start[1], line_end[1]
        x1, x2 = line_start[0], line_end[0]

        if abs(y2 - y1) < 1e-6:
            return (x1 + x2) / 2

        t = (y - y1) / (y2 - y1)
        # Clamp t to [0, 1] for extrapolation beyond endpoints
        t = max(0.0, min(1.0, t))
        return x1 + t * (x2 - x1)

    def _is_in_court_x_bounds(self, x, y):
        """
        Check if shuttle at (x, y) is within the court's sideline X range.

        For any Y position, interpolates the left and right sideline X
        and checks if the shuttle X falls between them (with margin).
        """
        x_left = self._interpolate_x_at_y(self.left_line[0], self.left_line[1], y)
        x_right = self._interpolate_x_at_y(self.right_line[0], self.right_line[1], y)

        # Ensure left < right
        if x_left > x_right:
            x_left, x_right = x_right, x_left

        # Add margin
        court_width_at_y = x_right - x_left
        margin = court_width_at_y * self.x_margin_ratio

        return (x_left - margin) <= x <= (x_right + margin)

    def detect_video(
        self, video_path: str, max_frames: int = None,
        tracks_path: str = None, save_csv: str = None,
    ) -> list[ShuttleDetection]:
        """
        Run TrackNetV3 → parse CSV → X-bounds filter → player proximity filter → classify.

        Args:
            video_path: video file
            max_frames: limit frames
            tracks_path: *_tracks_players.json for player proximity filtering
            save_csv: path to save a copy of the TrackNetV3 CSV for reuse
        """

        video_path = str(Path(video_path).resolve())

        cap = cv2.VideoCapture(video_path)
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        cap.release()

        print(f"\n[Shuttle] Running TrackNetV3 on {Path(video_path).name}")
        print(f"  {orig_w}x{orig_h} @ {fps}fps, {total_frames} frames")

        # Load player positions for proximity filter
        player_bboxes = None
        if tracks_path and Path(tracks_path).exists():
            player_bboxes = self._load_player_bboxes(tracks_path)
            print(f"[Shuttle] Loaded player bboxes from {Path(tracks_path).name}")

        # ── Run TrackNetV3 predict.py ──
        with tempfile.TemporaryDirectory() as tmpdir:
            cmd = [
                "python", str(self.tracknet_repo / "predict.py"),
                "--video_file", video_path,
                "--tracknet_file", str(self.tracknet_ckpt),
                "--inpaintnet_file", str(self.inpaintnet_ckpt),
                "--save_dir", tmpdir,
                "--large_video",
                "--eval_mode", "nonoverlap",  # sliding_step=seq_len: each frame processed once
                                              # vs default 'weight' which slides 1 frame at a time
                                              # and processes each frame seq_len(=3) times → 3× slower
                "--batch_size", "16",         # L40S has 48GB VRAM; 16 vs 4 = 4× better GPU utilisation
                "--max_sample_num", "30",     # median background from 30 frames, not default 1800
            ]

            print(f"[Shuttle] Running predict.py (this takes several minutes)...")

            result = subprocess.run(
                cmd, capture_output=True, text=True,
                cwd=str(self.tracknet_repo),
            )

            if result.stdout:
                for line in result.stdout.strip().split("\n")[-5:]:
                    print(f"  [TrackNet] {line}")

            if result.returncode != 0:
                print(f"\n[Shuttle] ERROR: predict.py failed (exit {result.returncode})")
                if result.stderr:
                    for line in result.stderr.strip().split("\n")[-8:]:
                        print(f"  [stderr] {line}")
                n = max_frames or total_frames
                return [ShuttleDetection(frame_idx=i) for i in range(n)]

            print(f"[Shuttle] predict.py completed")

            csv_files = list(Path(tmpdir).glob("*.csv"))
            if not csv_files:
                print(f"[Shuttle] ERROR: No CSV found")
                n = max_frames or total_frames
                return [ShuttleDetection(frame_idx=i) for i in range(n)]

            # Save CSV copy before tmpdir is cleaned up
            if save_csv:
                import shutil
                shutil.copy2(str(csv_files[0]), save_csv)
                print(f"[Shuttle] CSV saved to {save_csv}")

            # ── Parse CSV ──
            raw_positions = self._parse_csv(
                str(csv_files[0]), orig_w, orig_h, total_frames
            )

        # ── Apply X-bounds filter ──
        pre_filter = sum(1 for p in raw_positions if p is not None)
        filtered_positions = self._apply_x_filter(raw_positions)
        post_x = sum(1 for p in filtered_positions if p is not None)

        # ── Apply player proximity filter ──
        if player_bboxes is not None:
            filtered_positions = self._filter_player_proximity(
                filtered_positions, player_bboxes
            )
        post_prox = sum(1 for p in filtered_positions if p is not None)

        print(f"[Shuttle] Filters: {pre_filter} raw → {post_x} after X-bounds "
              f"→ {post_prox} after player proximity")

        # Save filtered CSV for reuse (e.g. court_skeleton_video)
        if save_csv:
            filtered_csv = save_csv.replace(".csv", "_filtered.csv")
            with open(filtered_csv, "w") as f:
                f.write("Frame,Visibility,X,Y\n")
                for fi, pos in enumerate(filtered_positions):
                    if pos is not None:
                        f.write(f"{fi},1,{pos[0]:.1f},{pos[1]:.1f}\n")
                    else:
                        f.write(f"{fi},0,0,0\n")
            print(f"[Shuttle] Filtered CSV saved to {filtered_csv}")

        # ── Classify states ──
        n = max_frames or len(filtered_positions)
        results = self._classify_states(filtered_positions[:n], fps)

        # Stats
        states = {}
        for r in results:
            states[r.state.value] = states.get(r.state.value, 0) + 1
        visible = sum(1 for r in results if r.state != ShuttleState.NOT_VISIBLE)
        print(f"\n[Shuttle] Results:")
        print(f"  Visible: {visible}/{len(results)} ({100*visible/max(len(results),1):.1f}%)")
        print(f"  States: {states}")

        return results

    def _load_player_bboxes(self, tracks_path: str) -> dict[int, list]:
        """
        Load player bounding boxes per frame from tracks JSON.
        Returns: {frame_idx: [(x1,y1,x2,y2), ...]}
        """
        with open(tracks_path) as f:
            data = json.load(f)

        bboxes = {}
        for frame in data["frames"]:
            fidx = frame["frame_idx"]
            bboxes[fidx] = []
            for p in frame.get("players", []):
                if p["role"] in ("near", "far"):
                    bboxes[fidx].append(p["bbox"])
        return bboxes

    def _filter_player_proximity(
        self,
        positions: list[Optional[np.ndarray]],
        player_bboxes: dict[int, list],
        margin: float = 30.0,
    ) -> list[Optional[np.ndarray]]:
        """
        Reject shuttle detections that are inside or very near a player's bbox.

        During a rally, the shuttle is BETWEEN players (not inside their bbox).
        During a break, TrackNetV3 often locks onto a player's bright shirt/racquet
        → detected position is inside the player bbox → reject it.

        Args:
            positions: per-frame shuttle positions
            player_bboxes: {frame_idx: [(x1,y1,x2,y2), ...]}
            margin: pixels to expand bbox for proximity check
        """
        filtered = []
        rejected = 0

        for i, pos in enumerate(positions):
            if pos is None:
                filtered.append(None)
                continue

            bboxes = player_bboxes.get(i, [])
            inside_player = False

            for bbox in bboxes:
                x1, y1, x2, y2 = bbox
                # Expand bbox by margin
                if (x1 - margin <= pos[0] <= x2 + margin and
                    y1 - margin <= pos[1] <= y2 + margin):
                    inside_player = True
                    break

            if inside_player:
                filtered.append(None)
                rejected += 1
            else:
                filtered.append(pos)

        if rejected > 0:
            print(f"[Shuttle] Player proximity: rejected {rejected} detections "
                  f"(shuttle was on player)")

        return filtered

    def _parse_csv(
        self, csv_path: str, orig_w: int, orig_h: int, total_frames: int,
    ) -> list[Optional[np.ndarray]]:
        """
        Parse TrackNetV3 CSV.
        Note: TrackNetV3 outputs coordinates in ORIGINAL video resolution,
        not in its internal 512x288 resolution. No scaling needed.
        """
        positions = [None] * total_frames

        visible_count = 0
        total_rows = 0

        with open(csv_path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                total_rows += 1
                frame_idx = int(row["Frame"])
                visibility = int(row["Visibility"])
                x = float(row["X"])
                y = float(row["Y"])

                if visibility == 1 and 0 <= frame_idx < total_frames:
                    # Coordinates are already in original resolution
                    if 0 <= x <= orig_w and 0 <= y <= orig_h:
                        positions[frame_idx] = np.array([x, y], dtype=np.float32)
                        visible_count += 1

        print(f"[Shuttle] CSV: {total_rows} rows, {visible_count} visible")
        return positions

    def _apply_x_filter(
        self, positions: list[Optional[np.ndarray]]
    ) -> list[Optional[np.ndarray]]:
        """Reject detections outside court's sideline X range."""
        filtered = []
        for pos in positions:
            if pos is not None and self._is_in_court_x_bounds(pos[0], pos[1]):
                filtered.append(pos)
            else:
                filtered.append(None)
        return filtered

    def _classify_states(
        self, positions: list[Optional[np.ndarray]], fps: int,
    ) -> list[ShuttleDetection]:
        """Classify shuttle state per frame."""
        results = []
        prev_pos = None
        stationary_count = 0
        recent_speeds = deque(maxlen=10)

        for i, pos in enumerate(positions):
            det = ShuttleDetection(frame_idx=i)

            if pos is None:
                det.state = ShuttleState.NOT_VISIBLE
                stationary_count = 0
                prev_pos = None
                results.append(det)
                continue

            det.position = pos.copy()
            det.confidence = 1.0

            speed = 0.0
            if prev_pos is not None:
                speed = float(np.linalg.norm(pos - prev_pos))
            det.speed_px = speed
            recent_speeds.append(speed)

            avg_speed = np.mean(list(recent_speeds)) if recent_speeds else speed

            if avg_speed < STATIONARY_SPEED:
                stationary_count += 1
            else:
                stationary_count = 0

            if stationary_count >= STATIONARY_FRAMES:
                det.state = ShuttleState.ON_GROUND
            else:
                det.state = ShuttleState.IN_FLIGHT

            prev_pos = pos
            results.append(det)

        return results

    def reset(self):
        pass
