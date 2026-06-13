"""
motion_energy_v2.py — Dual-channel break/rally detection (exp005 improved signals).

Modified copy of phase2/motion_energy.py with 6 targeted changes:
  1. New fields: wrist velocity, knee flexion, arm elevation
  2. EXPLOSIVE_SPEED threshold raised 2.5→4.0 m/s (less false positives from walking)
  3. Boolean smoothing window reduced kb=k*3→kb=k (cuts ~40f lag to ~12f)
  4. Wrist velocity + knee flexion computed per-frame from MediaPipe landmarks
  5. New smoothed signals + booleans: high_wrist_speed, deep_knee_bend, standing_knees, high_arm_elevation
  6. New signals wired into FrameMotion, BREAK_WEIGHTS, RALLY_WEIGHTS, channel scores

All changes marked with # EXP005 comment for easy auditing.

Two independent channels computed from different signal groups:

  CHANNEL A — Break Score (things that ONLY happen during breaks):
    A1. Both players at ready/base position
    A2. Net approach (picking shuttle)
    A3. Service box diagonal (pre-serve positioning)
    A4. Both walking or still (smooth, low-speed)
    A5. Players close together (net area shuttle pickup)
    A6. Arm raised (server holding shuttle)
    A7. [EXP005] Standing knees (straight legs = not active)

  CHANNEL B — Rally Energy (things that ONLY happen during rallies):
    B1. Explosive court movement (high speed + high acceleration)
    B2. High joint angular velocity (arm/leg swings)
    B3. Deep body angle deviation (lunges, reaches, crouches)
    B4. High frame differencing (court-masked scene motion)
    B5. High torso dynamics (rotation, lean changes)
    B6. Players far apart and both moving
    B7. [EXP005] High wrist speed (arm swing — strongest rally signal)
    B8. [EXP005] High arm elevation (overhead shot position)
    B9. [EXP005] Deep knee bend (bent knees = active play)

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

# Singles service box bounds for serve-position signal
# y=0 at near baseline, net at 6.7m, y=13.4 at far baseline
SERVE_BOX_NEAR_Y       = (0.76, 4.72)   # near: back service line → short service line
SERVE_BOX_FAR_Y        = (8.68, 12.64)  # far:  short service line → back service line
SERVE_BOX_NEAR_UPPER_Y = (2.74, 4.72)   # upper half of near box (closer to net)
SERVE_BOX_FAR_UPPER_Y  = (8.68, 10.66)  # upper half of far box  (closer to net)
SERVE_CENTER_X         = 3.05           # center line
STILL_THRESH_SERVE     = 0.30           # m/s — receiver "at rest"

WALK_SPEED_MAX = 1.8
WALK_ACCEL_MAX = 2.0

# Thresholds for rally-specific signals
# EXP005: Raised from 2.5→4.0 m/s (2.5 caught walking, which fires in breaks)
EXPLOSIVE_SPEED = 4.0       # m/s — above this is rally-only movement (real sprint)
EXPLOSIVE_ACCEL = 6.0       # m/s² — raised from 4.0 (sharper direction changes only)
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
    one_still_one_moving: bool = False  # one player still, other walking
    low_angular_velocity: bool = False  # both players have low joint angular vel
    both_upright: bool = False          # both players in upright posture
    near_explosive: bool = False
    far_explosive: bool = False
    either_explosive: bool = False
    players_far_apart: bool = False

    # ── Shuttle detection ──
    shuttle_state: str = "not_visible"     # in_flight, on_ground, at_net, not_visible
    shuttle_position: Optional[list] = None
    shuttle_confidence: float = 0.0
    shuttle_speed: float = 0.0
    shuttle_in_play: bool = False          # in_flight = True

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

    # ── Serve position signal (0–1) ──
    serve_pos_score: float = 0.0

    # ── EXP005: New signals ──
    near_wrist_speed: float = 0.0      # max(left_wrist, right_wrist) px/frame near player
    far_wrist_speed: float = 0.0       # max(left_wrist, right_wrist) px/frame far player
    wrist_speed_max: float = 0.0       # max across all 4 wrists
    high_wrist_speed: bool = False     # wrist_speed_max > 25px/frame

    knee_flexion_avg: float = 170.0    # avg knee angle (°) across both players, both knees
    deep_knee_bend: bool = False       # knee_flexion_avg < 150° (bent = active)
    standing_knees: bool = False       # knee_flexion_avg > 160° (straight = break)

    arm_elevation_max: float = 0.0     # max(near, far) left_arm_elevation from body_angles
    high_arm_elevation: bool = False   # arm_elevation_max > 50°


class MotionEnergyComputerV2:
    """Dual-channel motion energy: break_score + rally_energy computed independently.

    exp005 version — includes wrist velocity, knee flexion, arm elevation signals,
    fixed EXPLOSIVE_SPEED threshold, and reduced boolean smoothing window.
    """

    # ── Channel A: Break indicator weights ──
    # Key insight: walking to collect shuttle generates frame motion
    # but has LOW angular velocity, upright posture, and often only
    # ONE player is moving while the other waits.
    # EXP005: standing_knees added; both_walk_still and net_approach reduced to make room
    BREAK_WEIGHTS = {
        "both_at_base":        0.12,
        "shuttle_grounded":    0.15,
        "net_approach":        0.06,   # EXP005: reduced 0.08→0.06
        "both_walk_still":     0.07,   # EXP005: reduced 0.10→0.07
        "one_still_one_move":  0.12,
        "low_angular_vel":     0.08,   # EXP005: reduced 0.12→0.08 (weakened signal)
        "upright_posture":     0.10,
        "service_diagonal":    0.08,
        "players_close":       0.06,
        "arm_raised":          0.07,
        "serve_position":      0.10,
        "standing_knees":      0.10,   # EXP005: new signal
    }

    # ── Channel B: Rally indicator weights ──
    # Reduced frame_diff weight — walking generates MORE frame diff than rallies
    # EXP005: wrist speed + arm elevation + deep knee bend added;
    # explosive_move and far_apart_moving reduced to make room
    RALLY_WEIGHTS = {
        "explosive_move":      0.08,   # EXP005: reduced 0.18→0.08 (threshold fixed but deprioritised)
        "shuttle_in_flight":   0.15,
        "high_angular_vel":    0.14,   # EXP005: reduced 0.16→0.14
        "deep_body_dev":       0.12,   # EXP005: reduced 0.14→0.12
        "deep_leg_stretch":    0.08,   # EXP005: reduced 0.10→0.08
        "high_frame_diff":     0.05,
        "high_torso_dyn":      0.08,   # EXP005: reduced 0.10→0.08
        "far_apart_moving":    0.08,   # EXP005: reduced 0.12→0.08
        "high_wrist_speed":    0.20,   # EXP005: new — strongest rally signal
        "high_arm_elevation":  0.08,   # EXP005: new — overhead shot position
        "deep_knee_bend":      0.06,   # EXP005: new — bent knees = active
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
        print(f"[MotionEnergyV2] Dual-channel mode (exp005). Loaded homography.")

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

    @staticmethod
    def _serve_position_score(
        near_pos: Optional[list],
        far_pos: Optional[list],
        far_speed_10: float,
    ) -> float:
        """
        Score 0–1 indicating pre-serve service-box positioning.

        +0.4  both players present and inside their singles service boxes
              (near: y in [0.76, 4.72], far: y in [8.68, 12.64])
        +0.3  both in UPPER half of their box (closer to short service line /
              net, NOT near the back boundary)
        +0.2  players on OPPOSITE sides of the center line (x = 3.05 m)
        +0.1  far player (receiver) speed ≈ 0 over last 10 frames
        """
        if near_pos is None or far_pos is None:
            return 0.0

        nx, ny = near_pos[0], near_pos[1]
        fx, fy = far_pos[0], far_pos[1]
        score = 0.0

        # +0.4 — both in their respective service boxes
        near_in_box = SERVE_BOX_NEAR_Y[0] <= ny <= SERVE_BOX_NEAR_Y[1]
        far_in_box  = SERVE_BOX_FAR_Y[0]  <= fy <= SERVE_BOX_FAR_Y[1]
        if near_in_box and far_in_box:
            score += 0.4

            # +0.3 — both in upper half (closer to front service line / net)
            near_upper = SERVE_BOX_NEAR_UPPER_Y[0] <= ny <= SERVE_BOX_NEAR_UPPER_Y[1]
            far_upper  = SERVE_BOX_FAR_UPPER_Y[0]  <= fy <= SERVE_BOX_FAR_UPPER_Y[1]
            if near_upper and far_upper:
                score += 0.3

        # +0.2 — players on opposite sides of center line
        if (nx < SERVE_CENTER_X) != (fx < SERVE_CENTER_X):
            score += 0.2

        # +0.1 — receiver (far player) nearly stationary over last 10 frames
        if far_speed_10 < STILL_THRESH_SERVE:
            score += 0.1

        return score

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

        print(f"[MotionEnergyV2] {len(self.tracks_data['frames'])} frames @ {self.fps}fps")
        print(f"[MotionEnergyV2] Near: ID {self.near_id}, Far: ID {self.far_id}")

    def _get_player(self, frame: dict, role: str) -> Optional[dict]:
        for p in frame["players"]:
            if p["role"] == role:
                return p
        return None

    # ─── Main compute ─────────────────────────────────────────────

    def compute(self) -> list:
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
        r_near_torso_lean = np.zeros(n)   # raw torso_lean for upright check
        r_far_torso_lean = np.zeros(n)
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

        # EXP005: wrist position arrays for velocity computation
        r_near_lw = np.zeros((n, 2))   # near left wrist pixel xy
        r_near_rw = np.zeros((n, 2))   # near right wrist pixel xy
        r_far_lw  = np.zeros((n, 2))
        r_far_rw  = np.zeros((n, 2))
        r_near_wrist_speed = np.zeros(n)
        r_far_wrist_speed  = np.zeros(n)
        r_near_knee_avg    = np.full(n, 170.0)
        r_far_knee_avg     = np.full(n, 170.0)
        r_near_arm_elev    = np.zeros(n)
        r_far_arm_elev     = np.zeros(n)
        # EXP005: previous frame wrist positions
        prev_wrist = {"near_lw": None, "near_rw": None, "far_lw": None, "far_rw": None}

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
                        r_near_torso_lean[i] = abs(ba.get("torso_lean", 0.0))
                    else:
                        r_far_body[i] = dev
                        r_far_leg[i] = leg
                        far_arm[i] = arm
                        r_far_torso_lean[i] = abs(ba.get("torso_lean", 0.0))

                # EXP005: wrist velocity (from landmarks_xy)
                # MediaPipe landmark indices: left_wrist=15, right_wrist=16
                lms = pc.get("landmarks_xy") if pc.get("valid") else None
                if lms and len(lms) >= 17:
                    lw = np.array(lms[15])
                    rw = np.array(lms[16])
                    pw_lw = prev_wrist[f"{prefix}_lw"]
                    pw_rw = prev_wrist[f"{prefix}_rw"]
                    lw_spd = float(np.linalg.norm(lw - pw_lw)) if pw_lw is not None else 0.0
                    rw_spd = float(np.linalg.norm(rw - pw_rw)) if pw_rw is not None else 0.0
                    wrist_spd = max(lw_spd, rw_spd)
                    prev_wrist[f"{prefix}_lw"] = lw
                    prev_wrist[f"{prefix}_rw"] = rw
                    if prefix == "near":
                        r_near_wrist_speed[i] = wrist_spd
                    else:
                        r_far_wrist_speed[i] = wrist_spd

                # EXP005: knee flexion depth (static value, not velocity)
                ja = pc.get("joint_angles", {}) if pc.get("valid") else {}
                if ja:
                    lk = ja.get("left_knee", 170.0)
                    rk = ja.get("right_knee", 170.0)
                    knee_avg = (lk + rk) / 2.0
                    if prefix == "near":
                        r_near_knee_avg[i] = knee_avg
                    else:
                        r_far_knee_avg[i] = knee_avg

                # EXP005: arm elevation (already stored in body_angles, never used before)
                if pc.get("valid"):
                    elev = pc.get("body_angles", {}).get("left_arm_elevation", 0.0)
                    if prefix == "near":
                        r_near_arm_elev[i] = abs(elev)
                    else:
                        r_far_arm_elev[i] = abs(elev)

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
        # EXP005: Reduced from k*3 to k*1 — cuts transition lag from ~40f to ~12f
        kb = k  # was: k * 3

        s = {name: self._smooth(arr, k) for name, arr in [
            ("nc", r_near_court), ("fc", r_far_court),
            ("na", r_near_ang), ("fa", r_far_ang),
            ("nb", r_near_body), ("fb", r_far_body),
            ("nl", r_near_leg), ("fl", r_far_leg),
            ("nbx", r_near_bbox), ("fbx", r_far_bbox),
            ("nt", r_near_torso), ("ft", r_far_torso),
            ("ntl", r_near_torso_lean), ("ftl", r_far_torso_lean),
            ("ns", r_near_speed), ("fs", r_far_speed),
            ("nac", r_near_accel), ("fac", r_far_accel),
            ("id", inter_dist),
        ]}

        # 10-frame avg far speed — used by serve_position_score receiver-still check
        far_speed_10 = self._smooth(r_far_speed, 10)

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

        # Explosive classifier — EXP005: threshold raised to 4.0 m/s + 6.0 m/s²
        near_expl = (s["ns"] > EXPLOSIVE_SPEED) | (s["nac"] > EXPLOSIVE_ACCEL)
        far_expl = (s["fs"] > EXPLOSIVE_SPEED) | (s["fac"] > EXPLOSIVE_ACCEL)

        # One still, one moving: key break signal during shuttle collection
        # One player barely moving (< 0.5 m/s), other walking/moving
        STILL_THRESH = 0.5  # m/s
        one_still_one_move = (
            ((s["ns"] < STILL_THRESH) & (s["fs"] > STILL_THRESH)) |
            ((s["fs"] < STILL_THRESH) & (s["ns"] > STILL_THRESH))
        )

        # Low angular velocity: sum of ALL joint angle changes < threshold
        # 12 joints × ~3°/frame each when walking = ~36° total
        # During rally swings: 12 joints × ~10°+ = 120°+
        LOW_ANG_VEL = 40.0  # sum across 12 joints
        low_ang_vel = (s["na"] < LOW_ANG_VEL) & (s["fa"] < LOW_ANG_VEL)

        # Upright posture: both players have low torso_lean (close to vertical)
        # torso_lean: 0° = upright, 15° = slight lean, 30°+ = lunge
        UPRIGHT_THRESH = 15.0  # degrees torso_lean
        both_upright = (s["ntl"] < UPRIGHT_THRESH) & (s["ftl"] < UPRIGHT_THRESH)

        # EXP005: smooth new signals
        s_nwrist = self._smooth(r_near_wrist_speed, k)
        s_fwrist = self._smooth(r_far_wrist_speed, k)
        s_near_knee = self._smooth(r_near_knee_avg, k)
        s_far_knee  = self._smooth(r_far_knee_avg,  k)
        s_near_elev = self._smooth(r_near_arm_elev, k)
        s_far_elev  = self._smooth(r_far_arm_elev,  k)

        WRIST_SPEED_RALLY = 25.0   # px/frame — arm swing threshold
        KNEE_BEND_RALLY   = 150.0  # degrees  — bent = active
        KNEE_STAND_BREAK  = 160.0  # degrees  — straight = break
        ARM_ELEV_RALLY    = 50.0   # degrees  — overhead position

        wrist_speed_max    = np.maximum(s_nwrist, s_fwrist)
        high_wrist_speed   = wrist_speed_max > WRIST_SPEED_RALLY
        knee_avg_all       = (s_near_knee + s_far_knee) / 2.0
        deep_knee_bend     = knee_avg_all < KNEE_BEND_RALLY
        standing_knees     = knee_avg_all > KNEE_STAND_BREAK
        arm_elev_max       = np.maximum(s_near_elev, s_far_elev)
        high_arm_elevation = arm_elev_max > ARM_ELEV_RALLY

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
                one_still_one_moving=bool(one_still_one_move[i]),
                low_angular_velocity=bool(low_ang_vel[i]),
                both_upright=bool(both_upright[i]),
                near_explosive=bool(near_expl[i]),
                far_explosive=bool(far_expl[i]),
                either_explosive=bool(near_expl[i] or far_expl[i]),
                players_far_apart=bool(s["id"][i] > FAR_APART_DIST),
                # EXP005: new signal fields
                near_wrist_speed=float(s_nwrist[i]),
                far_wrist_speed=float(s_fwrist[i]),
                wrist_speed_max=float(wrist_speed_max[i]),
                high_wrist_speed=bool(high_wrist_speed[i]),
                knee_flexion_avg=float(knee_avg_all[i]),
                deep_knee_bend=bool(deep_knee_bend[i]),
                standing_knees=bool(standing_knees[i]),
                arm_elevation_max=float(arm_elev_max[i]),
                high_arm_elevation=bool(high_arm_elevation[i]),
            )

            # Serve position score (position-only, stored for reuse in add_video_signals)
            fm.serve_pos_score = self._serve_position_score(
                near_pos_arr[i], far_pos_arr[i], float(far_speed_10[i])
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
            # Break signals
            a_one_still = 1.0 if fm.one_still_one_moving else 0.0
            a_low_ang = 1.0 if fm.low_angular_velocity else 0.0
            a_upright = 1.0 if fm.both_upright else 0.0
            # Shuttle (updated by add_video_signals)
            a_shuttle = 0.0
            # EXP005: knee posture break signal
            a_standing_knees = 1.0 if fm.standing_knees else 0.0

            fm.break_score = min(1.0, (
                BW["both_at_base"] * a_base
                + BW["shuttle_grounded"] * a_shuttle
                + BW["net_approach"] * a_net
                + BW["both_walk_still"] * a_walk
                + BW["one_still_one_move"] * a_one_still
                + BW["low_angular_vel"] * a_low_ang
                + BW["upright_posture"] * a_upright
                + BW["service_diagonal"] * a_svc
                + BW["players_close"] * a_close
                + BW["arm_raised"] * a_arm
                + BW["serve_position"] * fm.serve_pos_score
                + BW["standing_knees"] * a_standing_knees  # EXP005: new signal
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

            # Shuttle in flight = rally (updated by add_shuttle_tracking)
            b_shuttle = 0.0  # default: no shuttle data yet

            # EXP005: wrist speed rally signal
            b_wrist = min(wrist_speed_max[i] / 60.0, 1.0)  # normalize: 60px/frame = full swing

            # EXP005: arm elevation rally signal
            b_arm_elev = min(arm_elev_max[i] / 90.0, 1.0)  # normalize: 90° = fully raised

            # EXP005: deep knee bend rally signal
            b_knee_bend = 1.0 if fm.deep_knee_bend else 0.0

            fm.rally_energy = min(1.0, (
                RW["explosive_move"] * b_explosive
                + RW["shuttle_in_flight"] * b_shuttle
                + RW["high_angular_vel"] * b_angular
                + RW["deep_body_dev"] * b_body
                + RW["deep_leg_stretch"] * b_leg
                + RW["high_frame_diff"] * b_framediff
                + RW["high_torso_dyn"] * b_torso
                + RW["far_apart_moving"] * b_far_moving
                + RW["high_wrist_speed"] * b_wrist        # EXP005: new signal
                + RW["high_arm_elevation"] * b_arm_elev   # EXP005: new signal
                + RW["deep_knee_bend"] * b_knee_bend      # EXP005: new signal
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

        print(f"\n[MotionEnergyV2] Dual-channel results for {n} frames:")
        print(f"  Avg break_score:     {avg_break:.3f}")
        print(f"  Avg rally_energy:    {avg_rally:.3f}")
        print(f"  Avg state_score:     {avg_state:+.3f}")
        print(f"  Channels agree:      {agree_pct:.1f}%")
        print(f"  Both at base:        {100*np.mean([f.both_at_base for f in results]):.1f}%")
        print(f"  One still/one move:  {100*np.mean([f.one_still_one_moving for f in results]):.1f}%")
        print(f"  Low angular vel:     {100*np.mean([f.low_angular_velocity for f in results]):.1f}%")
        print(f"  Both upright:        {100*np.mean([f.both_upright for f in results]):.1f}%")
        print(f"  Either explosive:    {100*np.mean([f.either_explosive for f in results]):.1f}%")
        avg_sps = np.mean([f.serve_pos_score for f in results])
        full_sps = 100 * np.mean([f.serve_pos_score >= 0.4 for f in results])
        print(f"  Serve pos score:     avg={avg_sps:.3f}, ≥0.4 (in-box): {full_sps:.1f}%")
        # EXP005: new signal stats
        print(f"  High wrist speed:    {100*np.mean([f.high_wrist_speed for f in results]):.1f}%")
        print(f"  Deep knee bend:      {100*np.mean([f.deep_knee_bend for f in results]):.1f}%")
        print(f"  Standing knees:      {100*np.mean([f.standing_knees for f in results]):.1f}%")
        print(f"  High arm elevation:  {100*np.mean([f.high_arm_elevation for f in results]):.1f}%")

        return results

    # ─── Frame differencing ───────────────────────────────────────

    def add_video_signals(
        self, video_path: str, energies: list,
        court_config_path: str,
        court_mask_path: Optional[str] = None,
        enable_shuttle: bool = True,
        tracknet_path: str = None,
        inpaintnet_path: str = None,
        shuttle_output_dir: str = "output",
    ):
        """
        Process video for frame differencing + TrackNetV3 shuttle tracking.
        Two passes: (1) TrackNetV3 on full video, (2) frame differencing.
        Then recompute both channels with all signals.
        """
        n = len(energies)
        print(f"[VideoSignalsV2] Processing {video_path} ({n} frames)")

        # ═══ Pass 1: TrackNetV3 shuttle detection (full video) ═══
        shuttle_results = None
        has_shuttle = False

        if enable_shuttle:
            _phase2_dir = Path(__file__).parent.parent.parent / "phase2"
            tracknet_file  = Path(tracknet_path)  if tracknet_path  else _phase2_dir / "TrackNetV3/ckpts/TrackNet_best.pt"
            inpaint_file   = Path(inpaintnet_path) if inpaintnet_path else _phase2_dir / "TrackNetV3/ckpts/InpaintNet_best.pt"
            tracknet_repo = tracknet_file.parent.parent

            if tracknet_file.exists() and inpaint_file.exists():
                import sys
                sys.path.insert(0, str(_phase2_dir))
                from shuttle_detector import ShuttleDetector, ShuttleState

                shuttle_det = ShuttleDetector(
                    court_config_path=court_config_path,
                    tracknet_repo=str(tracknet_repo),
                    tracknet_ckpt=str(tracknet_file),
                    inpaintnet_ckpt=str(inpaint_file),
                )
                video_stem = Path(video_path).stem
                Path(shuttle_output_dir).mkdir(parents=True, exist_ok=True)
                save_csv_path = str(Path(shuttle_output_dir) / f"{video_stem}_shuttle.csv")

                shuttle_results = shuttle_det.detect_video(
                    video_path, max_frames=n, save_csv=save_csv_path
                )
                has_shuttle = True
                self._shuttle_results = shuttle_results
                self._shuttle_det = shuttle_det
                print(f"[VideoSignalsV2] TrackNetV3: {len(shuttle_results)} frame results")
            else:
                print(f"[VideoSignalsV2] TrackNetV3 weights not found — shuttle detection SKIPPED")
        else:
            print(f"[VideoSignalsV2] Shuttle detection disabled")

        # Store shuttle results in FrameMotion
        shuttle_in_flight = np.zeros(n, dtype=bool)
        shuttle_grounded = np.zeros(n, dtype=bool)
        shuttle_states = ["not_tracked"] * n

        if has_shuttle and shuttle_results:
            import sys
            _phase2_dir = Path(__file__).parent.parent.parent / "phase2"
            if str(_phase2_dir) not in sys.path:
                sys.path.insert(0, str(_phase2_dir))
            from shuttle_detector import ShuttleState
            for i in range(min(n, len(shuttle_results))):
                sd = shuttle_results[i]
                energies[i].shuttle_state = sd.state.value
                energies[i].shuttle_position = (
                    sd.position.tolist() if sd.position is not None else None
                )
                energies[i].shuttle_confidence = sd.confidence
                energies[i].shuttle_speed = sd.speed_px
                energies[i].shuttle_in_play = (sd.state == ShuttleState.IN_FLIGHT)

                shuttle_states[i] = sd.state.value
                if sd.state == ShuttleState.IN_FLIGHT:
                    shuttle_in_flight[i] = True
                elif sd.state in (ShuttleState.ON_GROUND, ShuttleState.AT_NET):
                    shuttle_grounded[i] = True

        # ═══ Pass 2: Frame differencing ═══
        print(f"\n[VideoSignalsV2] Frame differencing pass...")
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"[VideoSignalsV2] WARNING: Cannot open video for frame diff")
            return

        court_mask = None
        if court_mask_path and Path(court_mask_path).exists():
            court_mask = cv2.imread(court_mask_path, cv2.IMREAD_GRAYSCALE)
        else:
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            court_mask = self._generate_court_mask(w, h)

        raw_diff = np.zeros(n)
        prev_gray = None
        mask_px = max(np.sum(court_mask > 0), 1)

        for i in range(n):
            ret, frame_img = cap.read()
            if not ret:
                break
            gray = cv2.GaussianBlur(
                cv2.cvtColor(frame_img, cv2.COLOR_BGR2GRAY), (5, 5), 0
            )
            if prev_gray is not None:
                diff = cv2.absdiff(gray, prev_gray)
                diff = cv2.bitwise_and(diff, diff, mask=court_mask)
                raw_diff[i] = np.sum(diff) / mask_px
            prev_gray = gray

            if i % 500 == 0 and i > 0:
                print(f"  [FrameDiff] {i}/{n}")

        cap.release()

        # Normalize frame diff
        p99 = np.percentile(raw_diff[raw_diff > 0], 99) if np.any(raw_diff > 0) else 1.0
        norm_diff = np.clip(raw_diff / max(p99, 1e-6), 0, 1)
        norm_diff = self._smooth(norm_diff, self.smoothing_window)

        # ═══ Smooth shuttle signals ═══
        k = self.smoothing_window
        if has_shuttle:
            s_in_flight = self._smooth(shuttle_in_flight.astype(float), k * 2) > 0.3
            s_grounded = self._smooth(shuttle_grounded.astype(float), k * 3) > 0.3
            s_not_visible = np.zeros(n, dtype=bool)
            not_vis_count = 0
            for i in range(n):
                if shuttle_states[i] == "not_visible":
                    not_vis_count += 1
                else:
                    not_vis_count = 0
                s_not_visible[i] = not_vis_count > self.fps

        # ═══ Recompute BOTH channels with all signals ═══
        print(f"\n[VideoSignalsV2] Recomputing dual channels...")
        BW = self.BREAK_WEIGHTS
        RW = self.RALLY_WEIGHTS
        RN = self.RALLY_NORM

        for i in range(n):
            e = energies[i]
            e.frame_diff_energy = float(norm_diff[i])

            # ── Channel A: Break score ──
            a_base = 1.0 if e.both_at_base else 0.0
            a_net = 1.0 if e.either_at_net else 0.0
            a_walk = 1.0 if e.both_walking_or_still else 0.0
            a_svc = 1.0 if e.service_diagonal else 0.0
            a_close = max(0, 1.0 - e.inter_player_dist / 6.0) if e.inter_player_dist < 6.0 else 0.0
            a_arm = 1.0 if (e.near_arm_raised or e.far_arm_raised) else 0.0
            a_one_still = 1.0 if e.one_still_one_moving else 0.0
            a_low_ang = 1.0 if e.low_angular_velocity else 0.0
            a_upright = 1.0 if e.both_upright else 0.0
            # EXP005: knee posture break signal
            a_standing_knees = 1.0 if e.standing_knees else 0.0

            if has_shuttle:
                if s_grounded[i]:
                    a_shuttle = 1.0
                elif s_not_visible[i]:
                    a_shuttle = 0.7
                else:
                    a_shuttle = 0.0
            else:
                a_shuttle = 0.0

            e.break_score = min(1.0, (
                BW["both_at_base"] * a_base
                + BW["shuttle_grounded"] * a_shuttle
                + BW["net_approach"] * a_net
                + BW["both_walk_still"] * a_walk
                + BW["one_still_one_move"] * a_one_still
                + BW["low_angular_vel"] * a_low_ang
                + BW["upright_posture"] * a_upright
                + BW["service_diagonal"] * a_svc
                + BW["players_close"] * a_close
                + BW["arm_raised"] * a_arm
                + BW["serve_position"] * e.serve_pos_score
                + BW["standing_knees"] * a_standing_knees  # EXP005: new signal
            ))

            # ── Channel B: Rally energy ──
            max_speed = max(e.near_speed, e.far_speed)
            max_accel = max(e.near_accel, e.far_accel)
            b_explosive = min(1.0,
                0.5 * min(max_speed / RN["speed"], 1.0)
                + 0.5 * min(max_accel / RN["accel"], 1.0))

            b_shuttle = 1.0 if (has_shuttle and s_in_flight[i]) else 0.0

            avg_ang = (e.near_angular_vel + e.far_angular_vel) / 2
            b_angular = min(avg_ang / RN["angular_vel"], 1.0)
            avg_body = (e.near_body_angle_dev + e.far_body_angle_dev) / 2
            b_body = min(avg_body / RN["body_dev"], 1.0)
            max_leg = max(e.near_leg_stretch, e.far_leg_stretch)
            b_leg = min(max_leg / RN["leg_stretch"], 1.0)
            b_framediff = norm_diff[i]
            avg_torso = (e.near_torso_rate + e.far_torso_rate) / 2
            b_torso = min(avg_torso / RN["torso_rate"], 1.0)
            both_moving_e = e.near_speed > 0.5 and e.far_speed > 0.5
            b_far_moving = 1.0 if (e.players_far_apart and both_moving_e) else 0.0

            # EXP005: wrist speed rally signal
            b_wrist = min(e.wrist_speed_max / 60.0, 1.0)

            # EXP005: arm elevation rally signal
            b_arm_elev = min(e.arm_elevation_max / 90.0, 1.0)

            # EXP005: deep knee bend rally signal
            b_knee_bend = 1.0 if e.deep_knee_bend else 0.0

            e.rally_energy = min(1.0, (
                RW["explosive_move"] * b_explosive
                + RW["shuttle_in_flight"] * b_shuttle
                + RW["high_angular_vel"] * b_angular
                + RW["deep_body_dev"] * b_body
                + RW["deep_leg_stretch"] * b_leg
                + RW["high_frame_diff"] * b_framediff
                + RW["high_torso_dyn"] * b_torso
                + RW["far_apart_moving"] * b_far_moving
                + RW["high_wrist_speed"] * b_wrist        # EXP005: new signal
                + RW["high_arm_elevation"] * b_arm_elev   # EXP005: new signal
                + RW["deep_knee_bend"] * b_knee_bend      # EXP005: new signal
            ))

            # EXP005: shuttle veto — confirmed in-flight shuttle dominates all other signals
            # When shuttle confidence > 0.7 and in-flight, clamp rally_energy to max(current, 0.8)
            if has_shuttle and s_in_flight[i] and e.shuttle_confidence > 0.7:
                e.rally_energy = max(e.rally_energy, 0.8)

            # ── Combined ──
            e.rally_confidence = e.rally_energy * (1.0 - e.break_score)
            e.break_confidence = e.break_score * (1.0 - e.rally_energy)
            e.state_score = e.rally_confidence - e.break_confidence
            e.match_energy = e.rally_confidence

        # ── Stats ──
        avg_diff = np.mean(norm_diff)
        print(f"\n[VideoSignalsV2] Frame diff avg: {avg_diff:.3f}")
        if has_shuttle:
            flight_pct = 100 * np.mean(shuttle_in_flight)
            ground_pct = 100 * np.mean(shuttle_grounded)
            not_vis_pct = 100 * np.mean([1 if s == "not_visible" else 0 for s in shuttle_states])
            print(f"[VideoSignalsV2] Shuttle: in-flight={flight_pct:.1f}%, "
                  f"grounded={ground_pct:.1f}%, not-visible={not_vis_pct:.1f}%")
        print(f"[VideoSignalsV2] Both channels recomputed with all video signals (exp005)")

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

    def save_energy(self, energies: list, output_path: str):
        data = {
            "metadata": {
                "fps": self.fps,
                "n_frames": len(energies),
                "near_track_id": self.near_id,
                "far_track_id": self.far_id,
                "approach": "dual_channel_v2_exp005",
                "break_weights": self.BREAK_WEIGHTS,
                "rally_weights": self.RALLY_WEIGHTS,
                "exp005_changes": [
                    "explosive_speed_4ms",
                    "smoothing_kb_reduced",
                    "wrist_velocity",
                    "knee_flexion",
                    "arm_elevation",
                    "standing_knees_break_signal",
                    "shuttle_veto",
                ],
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
                    "one_still_one_moving": e.one_still_one_moving,
                    "low_angular_vel": e.low_angular_velocity,
                    "both_upright": e.both_upright,
                    "either_explosive": e.either_explosive,
                    # EXP005: new fields in saved JSON
                    "high_wrist_speed": e.high_wrist_speed,
                    "wrist_speed_max": round(e.wrist_speed_max, 2),
                    "deep_knee_bend": e.deep_knee_bend,
                    "standing_knees": e.standing_knees,
                    "knee_flexion_avg": round(e.knee_flexion_avg, 1),
                    "high_arm_elevation": e.high_arm_elevation,
                    "arm_elevation_max": round(e.arm_elevation_max, 1),
                }
                for e in energies
            ],
        }
        with open(output_path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"[MotionEnergyV2] Saved to {output_path}")
