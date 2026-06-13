"""
motion_energy.py — Compute per-frame motion energy for each player
from Phase 1 tracks JSON.

Combines multiple signals:
  1. Foot-point displacement (court meters/frame) — primary signal
  2. Joint angular velocity (sum of |Δangle|/frame) — pose-based
  3. Bbox area change rate — shape proxy for lunges/crouches
  4. Torso dynamics (lean + flexion rate) — upper body activity

Each signal is normalized and combined into a single "motion energy"
scalar per player per frame. A combined "match energy" (max of both
players) drives rally detection.
"""

import json
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class FrameMotion:
    """Motion energy for a single frame."""

    frame_idx: int
    timestamp_sec: float

    # Per-player raw signals
    near_foot_disp: float = 0.0       # meters/frame
    far_foot_disp: float = 0.0
    near_angular_vel: float = 0.0     # degrees/frame (sum of all joints)
    far_angular_vel: float = 0.0
    near_bbox_change: float = 0.0     # normalized area change
    far_bbox_change: float = 0.0
    near_torso_rate: float = 0.0      # |Δtorso_lean| + |Δtrunk_flexion|
    far_torso_rate: float = 0.0

    # Combined per-player energy (0-1 normalized)
    near_energy: float = 0.0
    far_energy: float = 0.0

    # Match energy (max of both players)
    match_energy: float = 0.0

    # Player presence
    near_present: bool = False
    far_present: bool = False


class MotionEnergyComputer:
    """
    Computes motion energy from Phase 1 tracks JSON.

    Usage:
        mec = MotionEnergyComputer()
        mec.load_tracks("output/IMG_3525_tracks_players.json")
        energies = mec.compute()
        # energies is a list of FrameMotion objects
    """

    # Signal weights for combining into energy
    WEIGHTS = {
        "foot_disp": 0.45,     # strongest: actual court movement
        "angular_vel": 0.25,   # pose-based: catches arm/leg motion even when feet still
        "bbox_change": 0.15,   # shape change: lunges, crouches
        "torso_rate": 0.15,    # upper body dynamics
    }

    # Normalization thresholds (values above these → energy ≈ 1.0)
    NORM = {
        "foot_disp": 0.15,      # 0.15 m/frame ≈ 4.5 m/s at 30fps (fast movement)
        "angular_vel": 30.0,    # 30 deg/frame total across all joints
        "bbox_change": 0.08,    # 8% bbox area change per frame
        "torso_rate": 10.0,     # 10 deg/frame combined torso dynamics
    }

    def __init__(self, smoothing_window: int = 5):
        """
        Args:
            smoothing_window: frames to smooth raw signals over (reduces noise)
        """
        self.smoothing_window = smoothing_window
        self.tracks_data = None
        self.fps = 30
        self.near_id = None
        self.far_id = None

    def load_tracks(self, tracks_path: str):
        """Load the filtered tracks JSON from Phase 1."""
        with open(tracks_path) as f:
            self.tracks_data = json.load(f)

        self.fps = self.tracks_data["metadata"]["fps"]

        # Detect near/far track IDs from the data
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
        print(f"[MotionEnergy] Near player: ID {self.near_id}")
        print(f"[MotionEnergy] Far player:  ID {self.far_id}")

    def _get_player_data(self, frame: dict, role: str) -> Optional[dict]:
        """Extract player data for a given role from a frame."""
        for p in frame["players"]:
            if p["role"] == role:
                return p
        return None

    def _joint_angle_diff(
        self, angles_curr: dict, angles_prev: dict
    ) -> float:
        """Sum of absolute angle changes across all joints."""
        total = 0.0
        for key in angles_curr:
            if key in angles_prev:
                total += abs(angles_curr[key] - angles_prev[key])
        return total

    def _bbox_area(self, bbox: list) -> float:
        """Compute bounding box area."""
        return (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])

    def compute(self) -> list[FrameMotion]:
        """
        Compute motion energy for every frame.

        Returns:
            List of FrameMotion objects, one per frame.
        """
        if self.tracks_data is None:
            raise RuntimeError("Call load_tracks() first")

        frames = self.tracks_data["frames"]
        n = len(frames)

        # ─── Extract raw signals ───
        raw_near_foot = np.zeros(n)
        raw_far_foot = np.zeros(n)
        raw_near_angular = np.zeros(n)
        raw_far_angular = np.zeros(n)
        raw_near_bbox = np.zeros(n)
        raw_far_bbox = np.zeros(n)
        raw_near_torso = np.zeros(n)
        raw_far_torso = np.zeros(n)
        near_present = np.zeros(n, dtype=bool)
        far_present = np.zeros(n, dtype=bool)

        prev_near = None
        prev_far = None

        for i, frame in enumerate(frames):
            near = self._get_player_data(frame, "near")
            far = self._get_player_data(frame, "far")

            near_present[i] = near is not None
            far_present[i] = far is not None

            # ── Near player signals ──
            if near is not None and prev_near is not None:
                # Foot displacement
                fp_curr = np.array(near["foot_point"])
                fp_prev = np.array(prev_near["foot_point"])
                raw_near_foot[i] = np.linalg.norm(fp_curr - fp_prev)

                # Bbox area change
                area_curr = self._bbox_area(near["bbox"])
                area_prev = self._bbox_area(prev_near["bbox"])
                if area_prev > 0:
                    raw_near_bbox[i] = abs(area_curr - area_prev) / area_prev

                # Joint angular velocity
                pose_curr = near.get("pose", {})
                pose_prev = prev_near.get("pose", {})
                if (
                    pose_curr.get("valid")
                    and pose_prev.get("valid")
                ):
                    ja_curr = pose_curr.get("joint_angles", {})
                    ja_prev = pose_prev.get("joint_angles", {})
                    raw_near_angular[i] = self._joint_angle_diff(
                        ja_curr, ja_prev
                    )

                    # Torso dynamics
                    ba_curr = pose_curr.get("body_angles", {})
                    ba_prev = pose_prev.get("body_angles", {})
                    torso_d = abs(
                        ba_curr.get("torso_lean", 0)
                        - ba_prev.get("torso_lean", 0)
                    )
                    trunk_d = abs(
                        ba_curr.get("trunk_flexion", 0)
                        - ba_prev.get("trunk_flexion", 0)
                    )
                    raw_near_torso[i] = torso_d + trunk_d

            prev_near = near

            # ── Far player signals ──
            if far is not None and prev_far is not None:
                fp_curr = np.array(far["foot_point"])
                fp_prev = np.array(prev_far["foot_point"])
                raw_far_foot[i] = np.linalg.norm(fp_curr - fp_prev)

                area_curr = self._bbox_area(far["bbox"])
                area_prev = self._bbox_area(prev_far["bbox"])
                if area_prev > 0:
                    raw_far_bbox[i] = abs(area_curr - area_prev) / area_prev

                pose_curr = far.get("pose", {})
                pose_prev = prev_far.get("pose", {})
                if (
                    pose_curr.get("valid")
                    and pose_prev.get("valid")
                ):
                    ja_curr = pose_curr.get("joint_angles", {})
                    ja_prev = pose_prev.get("joint_angles", {})
                    raw_far_angular[i] = self._joint_angle_diff(
                        ja_curr, ja_prev
                    )

                    ba_curr = pose_curr.get("body_angles", {})
                    ba_prev = pose_prev.get("body_angles", {})
                    torso_d = abs(
                        ba_curr.get("torso_lean", 0)
                        - ba_prev.get("torso_lean", 0)
                    )
                    trunk_d = abs(
                        ba_curr.get("trunk_flexion", 0)
                        - ba_prev.get("trunk_flexion", 0)
                    )
                    raw_far_torso[i] = torso_d + trunk_d

            prev_far = far

        # ─── Smooth signals ───
        k = self.smoothing_window
        near_foot_s = self._smooth(raw_near_foot, k)
        far_foot_s = self._smooth(raw_far_foot, k)
        near_ang_s = self._smooth(raw_near_angular, k)
        far_ang_s = self._smooth(raw_far_angular, k)
        near_bbox_s = self._smooth(raw_near_bbox, k)
        far_bbox_s = self._smooth(raw_far_bbox, k)
        near_torso_s = self._smooth(raw_near_torso, k)
        far_torso_s = self._smooth(raw_far_torso, k)

        # ─── Normalize & combine ───
        W = self.WEIGHTS
        N = self.NORM

        results = []
        for i, frame in enumerate(frames):
            fm = FrameMotion(
                frame_idx=frame["frame_idx"],
                timestamp_sec=frame["timestamp_sec"],
                near_present=bool(near_present[i]),
                far_present=bool(far_present[i]),
                near_foot_disp=float(near_foot_s[i]),
                far_foot_disp=float(far_foot_s[i]),
                near_angular_vel=float(near_ang_s[i]),
                far_angular_vel=float(far_ang_s[i]),
                near_bbox_change=float(near_bbox_s[i]),
                far_bbox_change=float(far_bbox_s[i]),
                near_torso_rate=float(near_torso_s[i]),
                far_torso_rate=float(far_torso_s[i]),
            )

            # Combined energy per player
            fm.near_energy = min(1.0, (
                W["foot_disp"] * min(near_foot_s[i] / N["foot_disp"], 1.0)
                + W["angular_vel"] * min(near_ang_s[i] / N["angular_vel"], 1.0)
                + W["bbox_change"] * min(near_bbox_s[i] / N["bbox_change"], 1.0)
                + W["torso_rate"] * min(near_torso_s[i] / N["torso_rate"], 1.0)
            ))

            fm.far_energy = min(1.0, (
                W["foot_disp"] * min(far_foot_s[i] / N["foot_disp"], 1.0)
                + W["angular_vel"] * min(far_ang_s[i] / N["angular_vel"], 1.0)
                + W["bbox_change"] * min(far_bbox_s[i] / N["bbox_change"], 1.0)
                + W["torso_rate"] * min(far_torso_s[i] / N["torso_rate"], 1.0)
            ))

            # Match energy = max of both players
            fm.match_energy = max(fm.near_energy, fm.far_energy)

            results.append(fm)

        print(f"[MotionEnergy] Computed energy for {n} frames")
        avg_match = np.mean([f.match_energy for f in results])
        print(f"[MotionEnergy] Average match energy: {avg_match:.3f}")

        return results

    @staticmethod
    def _smooth(signal: np.ndarray, window: int) -> np.ndarray:
        """Apply causal moving average (no lookahead)."""
        if window <= 1:
            return signal
        kernel = np.ones(window) / window
        # Pad to avoid edge effects, use 'edge' mode
        padded = np.pad(signal, (window - 1, 0), mode="edge")
        smoothed = np.convolve(padded, kernel, mode="valid")
        return smoothed

    def save_energy(self, energies: list[FrameMotion], output_path: str):
        """Save motion energy data as JSON for downstream use."""
        data = {
            "metadata": {
                "fps": self.fps,
                "n_frames": len(energies),
                "near_track_id": self.near_id,
                "far_track_id": self.far_id,
                "smoothing_window": self.smoothing_window,
                "weights": self.WEIGHTS,
                "normalization": self.NORM,
            },
            "frames": [
                {
                    "frame_idx": e.frame_idx,
                    "t": round(e.timestamp_sec, 3),
                    "near_energy": round(e.near_energy, 4),
                    "far_energy": round(e.far_energy, 4),
                    "match_energy": round(e.match_energy, 4),
                    "near_foot": round(e.near_foot_disp, 4),
                    "far_foot": round(e.far_foot_disp, 4),
                }
                for e in energies
            ],
        }

        with open(output_path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"[MotionEnergy] Saved to {output_path}")
