"""
motion_energy.py — Dual-channel break/rally detection.

Two independent channels computed from different signal groups:

  CHANNEL A — Break Score (things that ONLY happen during breaks):
    A1. Both players at ready/base position
    A2. Net approach (picking shuttle)
    A3. Service box diagonal (pre-serve positioning)
    A4. Both walking or still (smooth, low-speed)
    A5. Players close together (net area shuttle pickup)
    A6. Arm raised (server holding shuttle)

  CHANNEL B — Rally Energy (things that ONLY happen during rallies):
    B1. Explosive court movement (high speed + high acceleration)
    B2. High joint angular velocity (arm/leg swings)
    B3. Deep body angle deviation (lunges, reaches, crouches)
    B4. High frame differencing (court-masked scene motion)
    B5. High torso dynamics (rotation, lean changes)
    B6. Players far apart and both moving

  COMBINED — State Confidence:
    Both channels are 0-1. Combined into:
      rally_confidence = rally_energy × (1 - break_score)
      break_confidence = break_score × (1 - rally_energy)
      ambiguity = 1 - |rally_confidence - break_confidence|

    When both agree (high break + low rally = definite break), confidence
    is very high. When they disagree → transition zone.

    Final state_score: -1.0 (definite break) to +1.0 (definite rally)
"""

import json
import cv2
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional


# ─── Court geometry constants ─────────────────────────────────────
READY_POSITIONS = {
    "near": np.array([3.05, 3.0]),
    "far": np.array([3.05, 10.4]),
}
READY_RADIUS = 1.5

SERVICE_BOXES = {
    "near_even": {"center": np.array([4.575, 3.5]), "radius": 1.5},
    "near_odd":  {"center": np.array([1.525, 3.5]), "radius": 1.5},
    "far_even":  {"center": np.array([1.525, 9.9]), "radius": 1.5},
    "far_odd":   {"center": np.array([4.575, 9.9]), "radius": 1.5},
}

NET_ZONE_Y = (5.5, 7.9)
WALK_SPEED_MAX = 1.8
WALK_ACCEL_MAX = 2.0

# Thresholds for rally-specific signals
EXPLOSIVE_SPEED = 2.5       # m/s — above this is rally-only movement
EXPLOSIVE_ACCEL = 4.0       # m/s² — sharp direction changes
HIGH_ANGULAR_VEL = 15.0     # deg/frame — fast joint swings
DEEP_BODY_DEV = 15.0        # deg — deep lunge/reach deviation
FAR_APART_DIST = 8.0        # meters — rally spacing


@dataclass
class FrameMotion:
    """All signals for a single frame."""

    frame_idx: int
    timestamp_sec: float

    # ── Raw signals (for debugging/plotting) ──
    near_court_disp: float = 0.0
    far_court_disp: float = 0.0
    near_court_pos: Optional[list] = None
    far_court_pos: Optional[list] = None
    near_speed: float = 0.0
    far_speed: float = 0.0
    near_accel: float = 0.0
    far_accel: float = 0.0
    inter_player_dist: float = 10.0
    near_angular_vel: float = 0.0
    far_angular_vel: float = 0.0
    near_body_angle_dev: float = 0.0
    far_body_angle_dev: float = 0.0
    near_torso_rate: float = 0.0
    far_torso_rate: float = 0.0
    near_leg_stretch: float = 0.0    # leg_spread angle (higher = deeper lunge)
    far_leg_stretch: float = 0.0
    near_bbox_change: float = 0.0
    far_bbox_change: float = 0.0
    frame_diff_energy: float = 0.0

    # ── Boolean indicators ──
    near_at_base: bool = False
    far_at_base: bool = False
    both_at_base: bool = False
    near_at_net: bool = False
    far_at_net: bool = False
    either_at_net: bool = False
    service_diagonal: bool = False
    near_arm_raised: bool = False
    far_arm_raised: bool = False
    near_is_walking: bool = False
    far_is_walking: bool = False
    both_walking_or_still: bool = False
    near_explosive: bool = False
    far_explosive: bool = False
    either_explosive: bool = False
    players_far_apart: bool = False

    # ── Dual channels (0-1 each, computed independently) ──
    break_score: float = 0.0     # Channel A: break indicators
    rally_energy: float = 0.0    # Channel B: rally indicators

    # ── Combined state ──
    rally_confidence: float = 0.0     # high when rally_energy high AND break_score low
    break_confidence: float = 0.0     # high when break_score high AND rally_energy low
    state_score: float = 0.0          # -1.0 (break) to +1.0 (rally)
    match_energy: float = 0.0         # alias for rally_confidence (backward compat)

    near_present: bool = False
    far_present: bool = False


class MotionEnergyComputer:
    """Dual-channel motion energy: break_score + rally_energy computed independently."""

    # ── Channel A: Break indicator weights ──
    BREAK_WEIGHTS = {
        "both_at_base":     0.22,   # strongest break signal
        "net_approach":     0.18,   # only during breaks
        "both_walk_still":  0.18,   # smooth/still movement
        "service_diagonal": 0.15,   # pre-serve positioning
        "players_close":    0.14,   # close together at net
        "arm_raised":       0.13,   # server holding shuttle
    }

    # ── Channel B: Rally indicator weights ──
    RALLY_WEIGHTS = {
        "explosive_move":   0.20,   # high speed + acceleration
        "high_angular_vel": 0.16,   # fast joint swings
        "deep_body_dev":    0.14,   # lunges, reaches, crouches (torso lean)
        "deep_leg_stretch": 0.12,   # wide leg spread (lunges, splits, net kills)
        "high_frame_diff":  0.14,   # scene motion
        "high_torso_dyn":   0.10,   # rapid upper body rotation
        "far_apart_moving": 0.14,   # both far and in motion
    }

    # Normalization ceilings for continuous rally signals
    RALLY_NORM = {
        "speed": 4.0,          # m/s
        "accel": 8.0,          # m/s²
        "angular_vel": 40.0,   # deg/frame
        "body_dev": 30.0,      # deg
        "leg_stretch": 80.0,   # deg — standing ~30°, deep lunge ~100°+
        "frame_diff": 1.0,
        "torso_rate": 15.0,    # deg/frame
    }

    UPRIGHT = {
        "torso_lean": 0.0,
        "trunk_flexion": 170.0,
        "shoulder_tilt": 90.0,
    }

    def __init__(self, court_config_path: str, smoothing_window: int = 5):
        self.smoothing_window = smoothing_window

        with open(court_config_path) as f:
            cc = json.load(f)

        self.H_pixel_to_court = np.array(cc["homography_pixel_to_court"], dtype=np.float64)
        self.court_dims = cc["court_dimensions"]
        print(f"[MotionEnergy] Dual-channel mode. Loaded homography.")

        self.tracks_data = None
        self.fps = 30
        self.near_id = None
        self.far_id = None

    # ─── Helpers ──────────────────────────────────────────────────

    def _pixel_to_court(self, px: np.ndarray) -> np.ndarray:
        pt = np.array([px[0], px[1], 1.0])
        proj = self.H_pixel_to_court @ pt
        return proj[:2] / proj[2]

    def _dist_to_base(self, pos: np.ndarray, role: str) -> float:
        base = READY_POSITIONS.get(role)
        return float(np.linalg.norm(pos - base)) if base is not None else 99.0

    def _is_at_net(self, pos: np.ndarray) -> bool:
        return NET_ZONE_Y[0] <= pos[1] <= NET_ZONE_Y[1]

    def _check_service_diagonal(self, near_pos, far_pos) -> bool:
        for nb_name, fb_name in [("near_even","far_odd"), ("near_odd","far_even")]:
            nb, fb = SERVICE_BOXES[nb_name], SERVICE_BOXES[fb_name]
            if (np.linalg.norm(near_pos - nb["center"]) < nb["radius"] and
                np.linalg.norm(far_pos - fb["center"]) < fb["radius"]):
                return True
            if (np.linalg.norm(far_pos - nb["center"]) < nb["radius"] and
                np.linalg.norm(near_pos - fb["center"]) < fb["radius"]):
                return True
        return False

    def _check_arm_raised(self, pose: dict) -> bool:
        if not pose.get("valid"):
            return False
        landmarks = pose.get("landmarks_xy") or pose.get("landmarks")
        if not landmarks:
            return False
        vis = pose.get("landmarks_vis", [1.0] * 33)
        try:
            if isinstance(landmarks[0], dict):
                lm = {l["name"]: l for l in landmarks}
                ls_y = lm.get("left_shoulder",{}).get("y",9999)
                rs_y = lm.get("right_shoulder",{}).get("y",9999)
                lw_y = lm.get("left_wrist",{}).get("y",9999)
                rw_y = lm.get("right_wrist",{}).get("y",9999)
            else:
                ls_y, rs_y = landmarks[11][1], landmarks[12][1]
                lw_y, rw_y = landmarks[15][1], landmarks[16][1]
            thresh = min(ls_y, rs_y) - 20
            return (lw_y < thresh and vis[15] > 0.4) or (rw_y < thresh and vis[16] > 0.4)
        except (IndexError, KeyError, TypeError):
            return False

    def _body_angle_deviation(self, ba: dict) -> float:
        return sum(abs(ba.get(k, v) - v) for k, v in self.UPRIGHT.items())

    def _joint_angle_diff(self, curr: dict, prev: dict) -> float:
        return sum(abs(curr[k] - prev[k]) for k in curr if k in prev)

    def _bbox_area(self, bbox: list) -> float:
        return (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])

    # ─── Load ─────────────────────────────────────────────────────

    def load_tracks(self, tracks_path: str):
        with open(tracks_path) as f:
            self.tracks_data = json.load(f)
        self.fps = self.tracks_data["metadata"]["fps"]

        id_roles = {}
        for fr in self.tracks_data["frames"]:
            for p in fr["players"]:
                id_roles[p["track_id"]] = p["role"]
        for tid, role in id_roles.items():
            if role == "near": self.near_id = tid
            elif role == "far": self.far_id = tid

        print(f"[MotionEnergy] {len(self.tracks_data['frames'])} frames @ {self.fps}fps")
        print(f"[MotionEnergy] Near: ID {self.near_id}, Far: ID {self.far_id}")

    def _get_player(self, frame: dict, role: str) -> Optional[dict]:
        for p in frame["players"]:
            if p["role"] == role:
                return p
        return None

    # ─── Main compute ─────────────────────────────────────────────

    def compute(self) -> list[FrameMotion]:
        if self.tracks_data is None:
            raise RuntimeError("Call load_tracks() first")

        frames = self.tracks_data["frames"]
        n = len(frames)
        dt = 1.0 / self.fps

        # ── Raw signal arrays ──
        r_near_court = np.zeros(n)
        r_far_court = np.zeros(n)
        r_near_ang = np.zeros(n)
        r_far_ang = np.zeros(n)
        r_near_body = np.zeros(n)
        r_far_body = np.zeros(n)
        r_near_leg = np.zeros(n)
        r_far_leg = np.zeros(n)
        r_near_bbox = np.zeros(n)
        r_far_bbox = np.zeros(n)
        r_near_torso = np.zeros(n)
        r_far_torso = np.zeros(n)
        r_near_speed = np.zeros(n)
        r_far_speed = np.zeros(n)
        r_near_accel = np.zeros(n)
        r_far_accel = np.zeros(n)

        near_present = np.zeros(n, dtype=bool)
        far_present = np.zeros(n, dtype=bool)
        near_at_base = np.zeros(n, dtype=bool)
        far_at_base = np.zeros(n, dtype=bool)
        near_at_net = np.zeros(n, dtype=bool)
        far_at_net = np.zeros(n, dtype=bool)
        svc_diag = np.zeros(n, dtype=bool)
        near_arm = np.zeros(n, dtype=bool)
        far_arm = np.zeros(n, dtype=bool)
        inter_dist = np.full(n, 10.0)
        near_pos_arr = [None] * n
        far_pos_arr = [None] * n

        prev = {"near": None, "near_court": None, "near_speed": 0.0,
                "far": None, "far_court": None, "far_speed": 0.0}

        for i, frame in enumerate(frames):
            near = self._get_player(frame, "near")
            far = self._get_player(frame, "far")
            near_present[i] = near is not None
            far_present[i] = far is not None

            nc, fc = None, None

            for role, player, prefix in [("near", near, "near"), ("far", far, "far")]:
                if player is None:
                    prev[f"{prefix}"] = None
                    prev[f"{prefix}_court"] = None
                    prev[f"{prefix}_speed"] = 0.0
                    continue

                fp = np.array(player["foot_point"])
                cpos = self._pixel_to_court(fp)
                if prefix == "near":
                    nc = cpos
                    near_pos_arr[i] = cpos.tolist()
                    near_at_base[i] = self._dist_to_base(cpos, "near") < READY_RADIUS
                    near_at_net[i] = self._is_at_net(cpos)
                else:
                    fc = cpos
                    far_pos_arr[i] = cpos.tolist()
                    far_at_base[i] = self._dist_to_base(cpos, "far") < READY_RADIUS
                    far_at_net[i] = self._is_at_net(cpos)

                # Body angle + leg stretch + arm raised (no prev needed)
                pc = player.get("pose", {})
                if pc.get("valid"):
                    ba = pc.get("body_angles", {})
                    dev = self._body_angle_deviation(ba)
                    arm = self._check_arm_raised(pc)
                    # Leg stretch: leg_spread angle, baseline ~30° standing
                    leg = max(0, ba.get("leg_spread", 30.0) - 30.0)
                    if prefix == "near":
                        r_near_body[i] = dev
                        r_near_leg[i] = leg
                        near_arm[i] = arm
                    else:
                        r_far_body[i] = dev
                        r_far_leg[i] = leg
                        far_arm[i] = arm

                # Temporal signals (need prev frame)
                pp = prev[prefix]
                pc_prev = prev[f"{prefix}_court"]
                if pp is not None and pc_prev is not None:
                    disp = np.linalg.norm(cpos - pc_prev)
                    if disp > 3.0:
                        disp = 0.0  # teleport guard

                    speed = disp / dt
                    accel = abs(speed - prev[f"{prefix}_speed"]) / dt

                    if prefix == "near":
                        r_near_court[i] = disp
                        r_near_speed[i] = speed
                        r_near_accel[i] = accel
                    else:
                        r_far_court[i] = disp
                        r_far_speed[i] = speed
                        r_far_accel[i] = accel

                    area_c = self._bbox_area(player["bbox"])
                    area_p = self._bbox_area(pp["bbox"])
                    if area_p > 0:
                        bx = abs(area_c - area_p) / area_p
                        if prefix == "near": r_near_bbox[i] = bx
                        else: r_far_bbox[i] = bx

                    pp_pose = pp.get("pose", {})
                    if pc.get("valid") and pp_pose.get("valid"):
                        ang_d = self._joint_angle_diff(
                            pc.get("joint_angles", {}), pp_pose.get("joint_angles", {}))
                        bc_c = pc.get("body_angles", {})
                        bc_p = pp_pose.get("body_angles", {})
                        torso_d = (abs(bc_c.get("torso_lean",0) - bc_p.get("torso_lean",0))
                                 + abs(bc_c.get("trunk_flexion",0) - bc_p.get("trunk_flexion",0)))
                        if prefix == "near":
                            r_near_ang[i] = ang_d
                            r_near_torso[i] = torso_d
                        else:
                            r_far_ang[i] = ang_d
                            r_far_torso[i] = torso_d

                    prev[f"{prefix}_speed"] = speed
                else:
                    prev[f"{prefix}_speed"] = 0.0

                prev[prefix] = player
                prev[f"{prefix}_court"] = cpos

            # Inter-player
            if nc is not None and fc is not None:
                inter_dist[i] = float(np.linalg.norm(nc - fc))
                svc_diag[i] = self._check_service_diagonal(nc, fc)

        # ─── Smooth ───
        k = self.smoothing_window
        kb = k * 3  # boolean smoothing window

        s = {name: self._smooth(arr, k) for name, arr in [
            ("nc", r_near_court), ("fc", r_far_court),
            ("na", r_near_ang), ("fa", r_far_ang),
            ("nb", r_near_body), ("fb", r_far_body),
            ("nl", r_near_leg), ("fl", r_far_leg),
            ("nbx", r_near_bbox), ("fbx", r_far_bbox),
            ("nt", r_near_torso), ("ft", r_far_torso),
            ("ns", r_near_speed), ("fs", r_far_speed),
            ("nac", r_near_accel), ("fac", r_far_accel),
            ("id", inter_dist),
        ]}

        # Smooth booleans
        b_near_base = self._smooth(near_at_base.astype(float), kb) > 0.5
        b_far_base = self._smooth(far_at_base.astype(float), kb) > 0.5
        b_near_net = self._smooth(near_at_net.astype(float), kb) > 0.4
        b_far_net = self._smooth(far_at_net.astype(float), kb) > 0.4
        b_svc = self._smooth(svc_diag.astype(float), kb) > 0.4
        b_near_arm = self._smooth(near_arm.astype(float), k) > 0.3
        b_far_arm = self._smooth(far_arm.astype(float), k) > 0.3

        # Walking classifier
        near_walk = (s["ns"] < WALK_SPEED_MAX) & (s["nac"] < WALK_ACCEL_MAX)
        far_walk = (s["fs"] < WALK_SPEED_MAX) & (s["fac"] < WALK_ACCEL_MAX)

        # Explosive classifier
        near_expl = (s["ns"] > EXPLOSIVE_SPEED) | (s["nac"] > EXPLOSIVE_ACCEL)
        far_expl = (s["fs"] > EXPLOSIVE_SPEED) | (s["fac"] > EXPLOSIVE_ACCEL)

        # ─── Build dual-channel scores ───
        BW = self.BREAK_WEIGHTS
        RW = self.RALLY_WEIGHTS
        RN = self.RALLY_NORM
        results = []

        for i, frame in enumerate(frames):
            fm = FrameMotion(
                frame_idx=frame["frame_idx"],
                timestamp_sec=frame["timestamp_sec"],
                near_present=bool(near_present[i]),
                far_present=bool(far_present[i]),
                near_court_disp=float(s["nc"][i]),
                far_court_disp=float(s["fc"][i]),
                near_court_pos=near_pos_arr[i],
                far_court_pos=far_pos_arr[i],
                near_speed=float(s["ns"][i]),
                far_speed=float(s["fs"][i]),
                near_accel=float(s["nac"][i]),
                far_accel=float(s["fac"][i]),
                inter_player_dist=float(s["id"][i]),
                near_angular_vel=float(s["na"][i]),
                far_angular_vel=float(s["fa"][i]),
                near_body_angle_dev=float(s["nb"][i]),
                far_body_angle_dev=float(s["fb"][i]),
                near_torso_rate=float(s["nt"][i]),
                far_torso_rate=float(s["ft"][i]),
                near_leg_stretch=float(s["nl"][i]),
                far_leg_stretch=float(s["fl"][i]),
                near_bbox_change=float(s["nbx"][i]),
                far_bbox_change=float(s["fbx"][i]),
                # Booleans
                near_at_base=bool(b_near_base[i]),
                far_at_base=bool(b_far_base[i]),
                both_at_base=bool(b_near_base[i] and b_far_base[i]),
                near_at_net=bool(b_near_net[i]),
                far_at_net=bool(b_far_net[i]),
                either_at_net=bool(b_near_net[i] or b_far_net[i]),
                service_diagonal=bool(b_svc[i]),
                near_arm_raised=bool(b_near_arm[i]),
                far_arm_raised=bool(b_far_arm[i]),
                near_is_walking=bool(near_walk[i]),
                far_is_walking=bool(far_walk[i]),
                both_walking_or_still=bool(near_walk[i] and far_walk[i]),
                near_explosive=bool(near_expl[i]),
                far_explosive=bool(far_expl[i]),
                either_explosive=bool(near_expl[i] or far_expl[i]),
                players_far_apart=bool(s["id"][i] > FAR_APART_DIST),
            )

            # ═══════════════════════════════════════════════════════
            # CHANNEL A: Break Score (0=not-break, 1=definite-break)
            # Signals that ONLY happen during breaks
            # ═══════════════════════════════════════════════════════

            a_base = 1.0 if fm.both_at_base else 0.0
            a_net = 1.0 if fm.either_at_net else 0.0
            a_walk = 1.0 if fm.both_walking_or_still else 0.0
            a_svc = 1.0 if fm.service_diagonal else 0.0
            a_close = max(0, 1.0 - s["id"][i] / 6.0) if s["id"][i] < 6.0 else 0.0
            a_arm = 1.0 if (fm.near_arm_raised or fm.far_arm_raised) else 0.0

            fm.break_score = min(1.0, (
                BW["both_at_base"] * a_base
                + BW["net_approach"] * a_net
                + BW["both_walk_still"] * a_walk
                + BW["service_diagonal"] * a_svc
                + BW["players_close"] * a_close
                + BW["arm_raised"] * a_arm
            ))

            # ═══════════════════════════════════════════════════════
            # CHANNEL B: Rally Energy (0=not-rally, 1=definite-rally)
            # Signals that ONLY happen during rallies
            # ═══════════════════════════════════════════════════════

            max_speed = max(s["ns"][i], s["fs"][i])
            max_accel = max(s["nac"][i], s["fac"][i])
            b_explosive = min(1.0,
                0.5 * min(max_speed / RN["speed"], 1.0)
                + 0.5 * min(max_accel / RN["accel"], 1.0)
            )

            avg_ang = (s["na"][i] + s["fa"][i]) / 2
            b_angular = min(avg_ang / RN["angular_vel"], 1.0)

            avg_body = (s["nb"][i] + s["fb"][i]) / 2
            b_body = min(avg_body / RN["body_dev"], 1.0)

            max_leg = max(s["nl"][i], s["fl"][i])
            b_leg = min(max_leg / RN["leg_stretch"], 1.0)

            b_framediff = fm.frame_diff_energy  # set later if video

            avg_torso = (s["nt"][i] + s["ft"][i]) / 2
            b_torso = min(avg_torso / RN["torso_rate"], 1.0)

            # Far apart AND both moving
            both_moving = (s["ns"][i] > 0.5 and s["fs"][i] > 0.5)
            b_far_moving = 1.0 if (fm.players_far_apart and both_moving) else 0.0

            fm.rally_energy = min(1.0, (
                RW["explosive_move"] * b_explosive
                + RW["high_angular_vel"] * b_angular
                + RW["deep_body_dev"] * b_body
                + RW["deep_leg_stretch"] * b_leg
                + RW["high_frame_diff"] * b_framediff
                + RW["high_torso_dyn"] * b_torso
                + RW["far_apart_moving"] * b_far_moving
            ))

            # ═══════════════════════════════════════════════════════
            # COMBINED: State Score
            # rally_confidence: high rally AND low break
            # break_confidence: high break AND low rally
            # state_score: -1 (break) to +1 (rally)
            # ═══════════════════════════════════════════════════════

            fm.rally_confidence = fm.rally_energy * (1.0 - fm.break_score)
            fm.break_confidence = fm.break_score * (1.0 - fm.rally_energy)

            # State score: continuous -1 to +1
            fm.state_score = fm.rally_confidence - fm.break_confidence

            # Backward compatibility
            fm.match_energy = fm.rally_confidence

            results.append(fm)

        # ─── Stats ───
        avg_break = np.mean([f.break_score for f in results])
        avg_rally = np.mean([f.rally_energy for f in results])
        avg_state = np.mean([f.state_score for f in results])
        agree_pct = 100 * np.mean([
            1.0 if (f.break_score > 0.5) != (f.rally_energy > 0.3) else 0.0
            for f in results
        ])

        print(f"\n[MotionEnergy] Dual-channel results for {n} frames:")
        print(f"  Avg break_score:     {avg_break:.3f}")
        print(f"  Avg rally_energy:    {avg_rally:.3f}")
        print(f"  Avg state_score:     {avg_state:+.3f}")
        print(f"  Channels agree:      {agree_pct:.1f}%")
        print(f"  Both at base:        {100*np.mean([f.both_at_base for f in results]):.1f}%")
        print(f"  Either explosive:    {100*np.mean([f.either_explosive for f in results]):.1f}%")

        return results

    # ─── Frame differencing ───────────────────────────────────────

    def add_frame_differencing(
        self, video_path: str, energies: list[FrameMotion],
        court_mask_path: Optional[str] = None,
    ):
        """Compute frame diff and recompute rally_energy + combined scores."""
        print(f"[FrameDiff] Processing {video_path} ...")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"[FrameDiff] WARNING: Cannot open video")
            return

        court_mask = None
        if court_mask_path and Path(court_mask_path).exists():
            court_mask = cv2.imread(court_mask_path, cv2.IMREAD_GRAYSCALE)
        else:
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            court_mask = self._generate_court_mask(w, h)

        n = min(len(energies), int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        raw_diff = np.zeros(n)
        prev_gray = None
        mask_px = max(np.sum(court_mask > 0), 1)

        for i in range(n):
            ret, frame = cap.read()
            if not ret: break
            gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5,5), 0)
            if prev_gray is not None:
                diff = cv2.absdiff(gray, prev_gray)
                if court_mask is not None:
                    diff = cv2.bitwise_and(diff, diff, mask=court_mask)
                    raw_diff[i] = np.sum(diff) / mask_px
                else:
                    raw_diff[i] = np.mean(diff)
            prev_gray = gray
            if i % 500 == 0 and i > 0:
                print(f"  [FrameDiff] {i}/{n}")

        cap.release()

        p99 = np.percentile(raw_diff[raw_diff > 0], 99) if np.any(raw_diff > 0) else 1.0
        norm_diff = np.clip(raw_diff / max(p99, 1e-6), 0, 1)
        norm_diff = self._smooth(norm_diff, self.smoothing_window)

        # Recompute rally_energy with frame_diff and combined scores
        RW = self.RALLY_WEIGHTS
        RN = self.RALLY_NORM

        for i in range(min(n, len(energies))):
            e = energies[i]
            e.frame_diff_energy = float(norm_diff[i])

            # Recompute rally channel with frame diff
            max_speed = max(e.near_speed, e.far_speed)
            max_accel = max(e.near_accel, e.far_accel)
            b_explosive = min(1.0,
                0.5 * min(max_speed / RN["speed"], 1.0)
                + 0.5 * min(max_accel / RN["accel"], 1.0))
            avg_ang = (e.near_angular_vel + e.far_angular_vel) / 2
            b_angular = min(avg_ang / RN["angular_vel"], 1.0)
            avg_body = (e.near_body_angle_dev + e.far_body_angle_dev) / 2
            b_body = min(avg_body / RN["body_dev"], 1.0)
            max_leg = max(e.near_leg_stretch, e.far_leg_stretch)
            b_leg = min(max_leg / RN["leg_stretch"], 1.0)
            b_framediff = norm_diff[i]
            avg_torso = (e.near_torso_rate + e.far_torso_rate) / 2
            b_torso = min(avg_torso / RN["torso_rate"], 1.0)
            both_moving = e.near_speed > 0.5 and e.far_speed > 0.5
            b_far_moving = 1.0 if (e.players_far_apart and both_moving) else 0.0

            e.rally_energy = min(1.0, (
                RW["explosive_move"] * b_explosive
                + RW["high_angular_vel"] * b_angular
                + RW["deep_body_dev"] * b_body
                + RW["deep_leg_stretch"] * b_leg
                + RW["high_frame_diff"] * b_framediff
                + RW["high_torso_dyn"] * b_torso
                + RW["far_apart_moving"] * b_far_moving
            ))

            # Recompute combined
            e.rally_confidence = e.rally_energy * (1.0 - e.break_score)
            e.break_confidence = e.break_score * (1.0 - e.rally_energy)
            e.state_score = e.rally_confidence - e.break_confidence
            e.match_energy = e.rally_confidence

        print(f"[FrameDiff] Updated rally_energy + combined scores")

    def _generate_court_mask(self, width, height):
        d = self.court_dims
        corners = np.array([[0,0],[d["width_doubles"],0],
                           [d["width_doubles"],d["length"]],[0,d["length"]]], dtype=np.float64)
        H_inv = np.linalg.inv(self.H_pixel_to_court)
        px = []
        for c in corners:
            pt = H_inv @ np.array([c[0], c[1], 1.0])
            px.append((pt[:2] / pt[2]).astype(np.int32))
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(mask, [np.array(px).reshape((-1,1,2))], 255)
        return mask

    @staticmethod
    def _smooth(signal, window):
        if window <= 1: return signal
        kernel = np.ones(window) / window
        padded = np.pad(signal, (window - 1, 0), mode="edge")
        return np.convolve(padded, kernel, mode="valid")

    def save_energy(self, energies: list[FrameMotion], output_path: str):
        data = {
            "metadata": {
                "fps": self.fps,
                "n_frames": len(energies),
                "near_track_id": self.near_id,
                "far_track_id": self.far_id,
                "approach": "dual_channel",
                "break_weights": self.BREAK_WEIGHTS,
                "rally_weights": self.RALLY_WEIGHTS,
            },
            "frames": [
                {
                    "frame_idx": e.frame_idx,
                    "t": round(e.timestamp_sec, 3),
                    "break_score": round(e.break_score, 4),
                    "rally_energy": round(e.rally_energy, 4),
                    "state_score": round(e.state_score, 4),
                    "rally_conf": round(e.rally_confidence, 4),
                    "break_conf": round(e.break_confidence, 4),
                    "inter_dist": round(e.inter_player_dist, 2),
                    "frame_diff": round(e.frame_diff_energy, 4),
                    "both_at_base": e.both_at_base,
                    "either_explosive": e.either_explosive,
                }
                for e in energies
            ],
        }
        with open(output_path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"[MotionEnergy] Saved to {output_path}")
