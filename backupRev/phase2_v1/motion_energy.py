"""
motion_energy.py — Multi-signal motion energy for rally segmentation.

Signals (from Phase 1 tracks JSON):
  1. Court-space foot displacement (meters/frame via homography)
  2. Ready-position proximity (both players near base → strong break signal)
  3. Joint angular velocity (sum |Δangle|/frame)
  4. Bbox area change rate
  5. Torso dynamics (lean + flexion rate)

Signal (from video frames):
  6. Global frame differencing (pixel-level scene motion)

Court-space signals use the homography from court_config.json to project
foot points into real-world meters, giving physically meaningful displacement
instead of perspective-distorted pixel distances.
"""

import json
import cv2
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional


# ─── Base positions for ready-position detection ──────────────────
# In court coordinates (meters). Court is 6.1m wide, 13.4m long.
# Net at y=6.7m. Center x = 3.05m.
#
# Near player base: center of near court, behind service line
# Far player base: center of far court, behind service line
READY_POSITIONS = {
    "near": np.array([3.05, 3.0]),   # center-x, ~3m from near baseline
    "far": np.array([3.05, 10.4]),   # center-x, ~3m from far baseline
}
READY_RADIUS = 1.5  # meters — player is "at base" if within this distance


@dataclass
class FrameMotion:
    """Motion energy for a single frame."""

    frame_idx: int
    timestamp_sec: float

    # Court-space signals
    near_court_disp: float = 0.0     # meters/frame (homography-projected)
    far_court_disp: float = 0.0
    near_court_pos: Optional[list] = None  # [x, y] in meters
    far_court_pos: Optional[list] = None

    # Ready-position
    near_at_base: bool = False       # within READY_RADIUS of base position
    far_at_base: bool = False
    both_at_base: bool = False       # strong break signal

    # Pose-based signals
    near_angular_vel: float = 0.0    # degrees/frame (sum of all joints)
    far_angular_vel: float = 0.0
    near_bbox_change: float = 0.0
    far_bbox_change: float = 0.0
    near_torso_rate: float = 0.0
    far_torso_rate: float = 0.0

    # Frame differencing (global scene motion)
    frame_diff_energy: float = 0.0   # 0-1 normalized

    # Combined per-player energy (0-1)
    near_energy: float = 0.0
    far_energy: float = 0.0

    # Match energy
    match_energy: float = 0.0

    # Player presence
    near_present: bool = False
    far_present: bool = False


class MotionEnergyComputer:
    """
    Computes multi-signal motion energy from Phase 1 tracks + video.

    Usage:
        mec = MotionEnergyComputer("../phase0/court_config.json")
        mec.load_tracks("output/IMG_3525_tracks_players.json")
        energies = mec.compute()

        # Optional: add frame differencing from video
        mec.add_frame_differencing("../IMG_3525.mp4", energies)
    """

    # Signal weights for combining into energy
    WEIGHTS = {
        "court_disp": 0.35,     # court-space movement (meters)
        "angular_vel": 0.20,    # pose joint changes
        "bbox_change": 0.10,    # shape changes
        "torso_rate": 0.10,     # upper body dynamics
        "frame_diff": 0.15,     # global scene motion
        "not_at_base": 0.10,    # penalty for being away from base (inverted)
    }

    # Normalization ceilings
    NORM = {
        "court_disp": 0.12,    # 0.12 m/frame ≈ 3.6 m/s at 30fps
        "angular_vel": 30.0,   # 30 deg/frame total
        "bbox_change": 0.08,   # 8% area change
        "torso_rate": 10.0,    # 10 deg/frame combined
        "frame_diff": 1.0,     # already 0-1
    }

    def __init__(
        self,
        court_config_path: str,
        smoothing_window: int = 5,
    ):
        """
        Args:
            court_config_path: path to Phase 0 court_config.json
            smoothing_window: frames to smooth raw signals
        """
        self.smoothing_window = smoothing_window

        # Load homography for pixel → court projection
        with open(court_config_path) as f:
            court_config = json.load(f)

        self.H_pixel_to_court = np.array(
            court_config["homography_pixel_to_court"], dtype=np.float64
        )
        self.court_dims = court_config["court_dimensions"]
        print(f"[MotionEnergy] Loaded court homography from {court_config_path}")

        self.tracks_data = None
        self.fps = 30
        self.near_id = None
        self.far_id = None

    def _pixel_to_court(self, pixel_point: np.ndarray) -> np.ndarray:
        """Project pixel coords [x, y] to court coords [meters]."""
        pt = np.array([pixel_point[0], pixel_point[1], 1.0])
        projected = self.H_pixel_to_court @ pt
        projected = projected[:2] / projected[2]
        return projected

    def _distance_to_base(self, court_pos: np.ndarray, role: str) -> float:
        """Distance from a court position to the player's base/ready position."""
        base = READY_POSITIONS.get(role)
        if base is None:
            return float("inf")
        return float(np.linalg.norm(court_pos - base))

    def load_tracks(self, tracks_path: str):
        """Load filtered tracks JSON from Phase 1."""
        with open(tracks_path) as f:
            self.tracks_data = json.load(f)

        self.fps = self.tracks_data["metadata"]["fps"]

        # Detect near/far track IDs
        id_roles = {}
        for frame in self.tracks_data["frames"]:
            for p in frame["players"]:
                id_roles[p["track_id"]] = p["role"]

        for tid, role in id_roles.items():
            if role == "near":
                self.near_id = tid
            elif role == "far":
                self.far_id = tid

        n_frames = len(self.tracks_data["frames"])
        print(f"[MotionEnergy] Loaded {n_frames} frames @ {self.fps}fps")
        print(f"[MotionEnergy] Near: ID {self.near_id}, Far: ID {self.far_id}")

    def _get_player(self, frame: dict, role: str) -> Optional[dict]:
        """Extract player data for a given role from a frame."""
        for p in frame["players"]:
            if p["role"] == role:
                return p
        return None

    def _joint_angle_diff(self, curr: dict, prev: dict) -> float:
        """Sum of absolute angle changes across all joints."""
        total = 0.0
        for key in curr:
            if key in prev:
                total += abs(curr[key] - prev[key])
        return total

    def _bbox_area(self, bbox: list) -> float:
        return (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])

    def compute(self) -> list[FrameMotion]:
        """
        Compute motion energy for every frame from tracks JSON.
        Does NOT include frame differencing (call add_frame_differencing after).
        """
        if self.tracks_data is None:
            raise RuntimeError("Call load_tracks() first")

        frames = self.tracks_data["frames"]
        n = len(frames)

        # Raw signal arrays
        raw = {
            "near_court": np.zeros(n),
            "far_court": np.zeros(n),
            "near_angular": np.zeros(n),
            "far_angular": np.zeros(n),
            "near_bbox": np.zeros(n),
            "far_bbox": np.zeros(n),
            "near_torso": np.zeros(n),
            "far_torso": np.zeros(n),
        }

        near_present = np.zeros(n, dtype=bool)
        far_present = np.zeros(n, dtype=bool)
        near_at_base = np.zeros(n, dtype=bool)
        far_at_base = np.zeros(n, dtype=bool)
        near_positions = [None] * n
        far_positions = [None] * n

        prev_near = None
        prev_near_court = None
        prev_far = None
        prev_far_court = None

        for i, frame in enumerate(frames):
            near = self._get_player(frame, "near")
            far = self._get_player(frame, "far")

            near_present[i] = near is not None
            far_present[i] = far is not None

            # ── Near player ──
            if near is not None:
                fp = np.array(near["foot_point"])
                court_pos = self._pixel_to_court(fp)
                near_positions[i] = court_pos.tolist()

                # Ready-position check
                dist_to_base = self._distance_to_base(court_pos, "near")
                near_at_base[i] = dist_to_base < READY_RADIUS

                if prev_near is not None and prev_near_court is not None:
                    # Court-space displacement (meters)
                    disp = np.linalg.norm(court_pos - prev_near_court)
                    # Sanity: ignore teleports > 3m/frame
                    raw["near_court"][i] = disp if disp < 3.0 else 0.0

                    # Bbox area change
                    area_curr = self._bbox_area(near["bbox"])
                    area_prev = self._bbox_area(prev_near["bbox"])
                    if area_prev > 0:
                        raw["near_bbox"][i] = abs(area_curr - area_prev) / area_prev

                    # Joint angular velocity
                    pc = near.get("pose", {})
                    pp = prev_near.get("pose", {})
                    if pc.get("valid") and pp.get("valid"):
                        raw["near_angular"][i] = self._joint_angle_diff(
                            pc.get("joint_angles", {}),
                            pp.get("joint_angles", {}),
                        )
                        # Torso dynamics
                        bc = pc.get("body_angles", {})
                        bp = pp.get("body_angles", {})
                        raw["near_torso"][i] = (
                            abs(bc.get("torso_lean", 0) - bp.get("torso_lean", 0))
                            + abs(bc.get("trunk_flexion", 0) - bp.get("trunk_flexion", 0))
                        )

                prev_near = near
                prev_near_court = court_pos
            else:
                prev_near = None
                prev_near_court = None

            # ── Far player ──
            if far is not None:
                fp = np.array(far["foot_point"])
                court_pos = self._pixel_to_court(fp)
                far_positions[i] = court_pos.tolist()

                dist_to_base = self._distance_to_base(court_pos, "far")
                far_at_base[i] = dist_to_base < READY_RADIUS

                if prev_far is not None and prev_far_court is not None:
                    disp = np.linalg.norm(court_pos - prev_far_court)
                    raw["far_court"][i] = disp if disp < 3.0 else 0.0

                    area_curr = self._bbox_area(far["bbox"])
                    area_prev = self._bbox_area(prev_far["bbox"])
                    if area_prev > 0:
                        raw["far_bbox"][i] = abs(area_curr - area_prev) / area_prev

                    pc = far.get("pose", {})
                    pp = prev_far.get("pose", {})
                    if pc.get("valid") and pp.get("valid"):
                        raw["far_angular"][i] = self._joint_angle_diff(
                            pc.get("joint_angles", {}),
                            pp.get("joint_angles", {}),
                        )
                        bc = pc.get("body_angles", {})
                        bp = pp.get("body_angles", {})
                        raw["far_torso"][i] = (
                            abs(bc.get("torso_lean", 0) - bp.get("torso_lean", 0))
                            + abs(bc.get("trunk_flexion", 0) - bp.get("trunk_flexion", 0))
                        )

                prev_far = far
                prev_far_court = court_pos
            else:
                prev_far = None
                prev_far_court = None

        # ─── Smooth signals ───
        k = self.smoothing_window
        smoothed = {key: self._smooth(val, k) for key, val in raw.items()}

        # Also smooth the base detection to avoid flicker
        near_at_base_s = self._smooth(near_at_base.astype(float), k * 3) > 0.5
        far_at_base_s = self._smooth(far_at_base.astype(float), k * 3) > 0.5

        # ─── Build results ───
        W = self.WEIGHTS
        N = self.NORM
        results = []

        for i, frame in enumerate(frames):
            fm = FrameMotion(
                frame_idx=frame["frame_idx"],
                timestamp_sec=frame["timestamp_sec"],
                near_present=bool(near_present[i]),
                far_present=bool(far_present[i]),
                near_court_disp=float(smoothed["near_court"][i]),
                far_court_disp=float(smoothed["far_court"][i]),
                near_court_pos=near_positions[i],
                far_court_pos=far_positions[i],
                near_at_base=bool(near_at_base_s[i]),
                far_at_base=bool(far_at_base_s[i]),
                both_at_base=bool(near_at_base_s[i] and far_at_base_s[i]),
                near_angular_vel=float(smoothed["near_angular"][i]),
                far_angular_vel=float(smoothed["far_angular"][i]),
                near_bbox_change=float(smoothed["near_bbox"][i]),
                far_bbox_change=float(smoothed["far_bbox"][i]),
                near_torso_rate=float(smoothed["near_torso"][i]),
                far_torso_rate=float(smoothed["far_torso"][i]),
            )

            # Combined energy per player (without frame_diff for now)
            # "not_at_base" signal: 1.0 if away from base, 0.0 if at base
            near_away = 0.0 if fm.near_at_base else 1.0
            far_away = 0.0 if fm.far_at_base else 1.0

            fm.near_energy = min(1.0, (
                W["court_disp"] * min(smoothed["near_court"][i] / N["court_disp"], 1.0)
                + W["angular_vel"] * min(smoothed["near_angular"][i] / N["angular_vel"], 1.0)
                + W["bbox_change"] * min(smoothed["near_bbox"][i] / N["bbox_change"], 1.0)
                + W["torso_rate"] * min(smoothed["near_torso"][i] / N["torso_rate"], 1.0)
                + W["not_at_base"] * near_away
            ))

            fm.far_energy = min(1.0, (
                W["court_disp"] * min(smoothed["far_court"][i] / N["court_disp"], 1.0)
                + W["angular_vel"] * min(smoothed["far_angular"][i] / N["angular_vel"], 1.0)
                + W["bbox_change"] * min(smoothed["far_bbox"][i] / N["bbox_change"], 1.0)
                + W["torso_rate"] * min(smoothed["far_torso"][i] / N["torso_rate"], 1.0)
                + W["not_at_base"] * far_away
            ))

            fm.match_energy = max(fm.near_energy, fm.far_energy)
            results.append(fm)

        print(f"[MotionEnergy] Computed energy for {n} frames (court-space)")
        avg_match = np.mean([f.match_energy for f in results])
        base_pct = 100 * np.mean([f.both_at_base for f in results])
        print(f"[MotionEnergy] Avg match energy: {avg_match:.3f}")
        print(f"[MotionEnergy] Both at base: {base_pct:.1f}% of frames")

        return results

    def add_frame_differencing(
        self,
        video_path: str,
        energies: list[FrameMotion],
        court_mask_path: Optional[str] = None,
    ):
        """
        Compute pixel-level frame differencing and merge into energies.

        Optionally uses a court mask to only measure motion in the court area
        (ignoring crowd, scoreboard, etc.).

        Args:
            video_path: path to original video
            energies: list of FrameMotion (modified in-place)
            court_mask_path: optional path to court_mask.png from Phase 0
        """
        print(f"[FrameDiff] Processing {video_path} ...")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"[FrameDiff] WARNING: Cannot open video, skipping")
            return

        # Load court mask if available
        court_mask = None
        if court_mask_path and Path(court_mask_path).exists():
            court_mask = cv2.imread(court_mask_path, cv2.IMREAD_GRAYSCALE)
            print(f"[FrameDiff] Using court mask from {court_mask_path}")
        else:
            # Generate court mask from homography
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            court_mask = self._generate_court_mask(width, height)
            print(f"[FrameDiff] Generated court mask from homography")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        n = min(len(energies), total_frames)

        raw_diff = np.zeros(n)
        prev_gray = None
        mask_pixels = max(np.sum(court_mask > 0), 1) if court_mask is not None else 1

        for i in range(n):
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (5, 5), 0)

            if prev_gray is not None:
                diff = cv2.absdiff(gray, prev_gray)

                if court_mask is not None:
                    # Only count motion inside court area
                    diff = cv2.bitwise_and(diff, diff, mask=court_mask)
                    raw_diff[i] = np.sum(diff) / mask_pixels
                else:
                    raw_diff[i] = np.mean(diff)

            prev_gray = gray

            if i % 500 == 0 and i > 0:
                print(f"  [FrameDiff] {i}/{n} frames")

        cap.release()

        # Normalize to 0-1
        p99 = np.percentile(raw_diff[raw_diff > 0], 99) if np.any(raw_diff > 0) else 1.0
        norm_diff = np.clip(raw_diff / max(p99, 1e-6), 0, 1)

        # Smooth
        norm_diff = self._smooth(norm_diff, self.smoothing_window)

        # Merge into energies and recompute combined energy
        W = self.WEIGHTS
        N = self.NORM
        for i in range(min(n, len(energies))):
            energies[i].frame_diff_energy = float(norm_diff[i])

            # Recompute combined energies with frame_diff included
            near_away = 0.0 if energies[i].near_at_base else 1.0
            far_away = 0.0 if energies[i].far_at_base else 1.0

            energies[i].near_energy = min(1.0, (
                W["court_disp"] * min(energies[i].near_court_disp / N["court_disp"], 1.0)
                + W["angular_vel"] * min(energies[i].near_angular_vel / N["angular_vel"], 1.0)
                + W["bbox_change"] * min(energies[i].near_bbox_change / N["bbox_change"], 1.0)
                + W["torso_rate"] * min(energies[i].near_torso_rate / N["torso_rate"], 1.0)
                + W["frame_diff"] * norm_diff[i]
                + W["not_at_base"] * near_away
            ))

            energies[i].far_energy = min(1.0, (
                W["court_disp"] * min(energies[i].far_court_disp / N["court_disp"], 1.0)
                + W["angular_vel"] * min(energies[i].far_angular_vel / N["angular_vel"], 1.0)
                + W["bbox_change"] * min(energies[i].far_bbox_change / N["bbox_change"], 1.0)
                + W["torso_rate"] * min(energies[i].far_torso_rate / N["torso_rate"], 1.0)
                + W["frame_diff"] * norm_diff[i]
                + W["not_at_base"] * far_away
            ))

            energies[i].match_energy = max(
                energies[i].near_energy, energies[i].far_energy
            )

        avg_diff = np.mean(norm_diff)
        print(f"[FrameDiff] Done. Avg frame diff energy: {avg_diff:.3f}")
        print(f"[FrameDiff] Recomputed combined energies with frame_diff")

    def _generate_court_mask(self, width: int, height: int) -> np.ndarray:
        """Generate court mask from homography (doubles court boundary)."""
        dims = self.court_dims
        w = dims["width_doubles"]
        l = dims["length"]

        # Court corners in court coords
        corners_court = np.array([
            [0, 0], [w, 0], [w, l], [0, l]
        ], dtype=np.float64)

        # Project to pixel coords using inverse of pixel_to_court
        # H_pixel_to_court maps pixel→court, so we need court→pixel
        H_court_to_pixel = np.linalg.inv(self.H_pixel_to_court)
        corners_px = []
        for c in corners_court:
            pt = np.array([c[0], c[1], 1.0])
            proj = H_court_to_pixel @ pt
            proj = proj[:2] / proj[2]
            corners_px.append(proj.astype(np.int32))

        mask = np.zeros((height, width), dtype=np.uint8)
        pts = np.array(corners_px).reshape((-1, 1, 2))
        cv2.fillPoly(mask, [pts], 255)
        return mask

    @staticmethod
    def _smooth(signal: np.ndarray, window: int) -> np.ndarray:
        """Causal moving average."""
        if window <= 1:
            return signal
        kernel = np.ones(window) / window
        padded = np.pad(signal, (window - 1, 0), mode="edge")
        return np.convolve(padded, kernel, mode="valid")

    def save_energy(self, energies: list[FrameMotion], output_path: str):
        """Save motion energy data as JSON."""
        data = {
            "metadata": {
                "fps": self.fps,
                "n_frames": len(energies),
                "near_track_id": self.near_id,
                "far_track_id": self.far_id,
                "smoothing_window": self.smoothing_window,
                "weights": self.WEIGHTS,
                "normalization": self.NORM,
                "ready_positions": {
                    "near": READY_POSITIONS["near"].tolist(),
                    "far": READY_POSITIONS["far"].tolist(),
                    "radius_m": READY_RADIUS,
                },
            },
            "frames": [
                {
                    "frame_idx": e.frame_idx,
                    "t": round(e.timestamp_sec, 3),
                    "near_energy": round(e.near_energy, 4),
                    "far_energy": round(e.far_energy, 4),
                    "match_energy": round(e.match_energy, 4),
                    "near_court_disp": round(e.near_court_disp, 4),
                    "far_court_disp": round(e.far_court_disp, 4),
                    "frame_diff": round(e.frame_diff_energy, 4),
                    "both_at_base": e.both_at_base,
                }
                for e in energies
            ],
        }

        with open(output_path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"[MotionEnergy] Saved to {output_path}")
