"""
compute_features.py — MS-TCN feature extraction (any video)

Usage:
  python scripts/compute_features.py \
    --rtmpose  <path/to/rtmpose_all_frames.json> \
    --labels   <path/to/frame_labels.json> \
    --court    <path/to/court_config.json> \
    --out      <path/to/output_features.npy> \
    [--shuttle <path/to/shuttle_filtered.csv>]

Examples:
  # IMG_3525 (V1)
  python scripts/compute_features.py \
    --rtmpose output/IMG_3525_rtmpose_all_frames.json \
    --labels  output/IMG_3525_frame_labels.json \
    --court   /home/ubuntu/vjepa2/prolens/phase0/court_config.json \
    --out     output/IMG_3525_features.npy

  # match2 (V2)
  python scripts/compute_features.py \
    --rtmpose output/match2_rtmpose_all_frames.json \
    --labels  output/match2_frame_labels.json \
    --court   /home/ubuntu/vjepa2/prolens/phase0/output/match2/court_config.json \
    --out     output/match2_features.npy

  # matchSaiPushkar (V3)
  python scripts/compute_features.py \
    --rtmpose output/matchSaiPushkar_rtmpose_all_frames.json \
    --labels  output/matchSaiPushkar_frame_labels.json \
    --court   /home/ubuntu/vjepa2/prolens/results/c5112ee1-f25/court_config.json \
    --out     output/matchSaiPushkar_features.npy

Outputs:
  - <--out>                shape [T, 289] float32  (279 without shuttle, 284 with shuttle, 289 with contact)
  - output/feature_names.json   list of channel names (same for all videos)

Feature layout (289 channels total):
  [  0: 113]  near player existing (113 channels)
  [113: 226]  far  player existing (113 channels)
  [226: 230]  inter-player (4 channels)
  [230: 242]  near player 12 new biomechanical features
  [242: 254]  far  player 12 new biomechanical features
  [254: 267]  13 composite break/rally + receiver-reaction features
  [267: 278]  prev_shot one-hot (11 shot types, alphabetical)
  [278]       shot_number_norm (shot index in rally / 10.0)
  [279: 284]  shuttle (5 channels — zeros if CSV not provided):
              [279] shuttle_detected  (0 or 1)
              [280] shuttle_x         (X / frame_width,  0 if not visible)
              [281] shuttle_y         (Y / frame_height, 0 if not visible)
              [282] shuttle_vx        (X[t] - X[t-1],    0 if either not visible)
              [283] shuttle_vy        (Y[t] - Y[t-1],    0 if either not visible)
  [284: 289]  contact/derived features (5 channels):
              [284] shuttle_reversal      (0 or 1: vy sign change within ±3f AND speed>3px)
              [285] near_wrist_angular_vel (|dom_elbow_angle[t]-[t-1]| deg/frame)
              [286] far_wrist_angular_vel  (|dom_elbow_angle[t]-[t-1]| deg/frame)
              [287] near_shuttle_proximity (0 or 1: shuttle within 60px of near bbox)
              [288] far_shuttle_proximity  (0 or 1: shuttle within 60px of far bbox)

Per-player existing (113 channels):
  [  0:  34]  normalised joint positions  (17 joints × x/bw, y/bh)
  [ 34:  68]  joint velocities            (17 joints × vx/bw, vy/bh)
  [ 68: 102]  joint accelerations         (17 joints × ax, ay)
  [102: 108]  key joint angles            (6 angles, degrees)
  [108]       wrist-shoulder height ratio
  [109]       arm extension ratio
  [110]       player visible flag
  [111: 113]  court position              (court_x, court_y)

Per-player new 12 features (index within block):
  [0]  dom_wrist_vy          signed dominant wrist y-velocity (norm by bh)
  [1]  dom_wrist_traj_angle  atan2(vy, vx) of dominant wrist velocity (radians)
  [2]  dom_wrist_height_chg  dom_wy_norm[t+3] - dom_wy_norm[t]  (positive=drops)
  [3]  dom_decel_ratio       vel[t] / (vel[t-3] + 1e-6), clipped [0,10]
  [4]  trunk_lean_angle      atan2(sh_x-hip_x, -(sh_y-hip_y)) in degrees
  [5]  shoulder_rot_speed    frame-diff of (dom_shx_norm - nd_shx_norm)
  [6]  lunge_depth           dom_knee_angle - nd_knee_angle (degrees)
  [7]  wrist_height_rel      (dom_wy - hip_y) / (sh_y - hip_y + 1e-9)
  [8]  arm_symmetry          |dom_vel - nd_vel| / (dom_vel + 1e-6)
  [9]  foot_movement_5f      court-metres displacement over 5 frames
  [10] hip_vy                hip midpoint y-velocity (norm by bh)
  [11] wrist_vel_2deriv      dom_vel[t] - 2*dom_vel[t-1] + dom_vel[t-2]

Inter-player (4 channels):
  [226]  pixel distance between foot points
  [227]  court_y difference (|near_y - far_y|)
  [228]  both_visible flag
  [229]  court distance metres (Euclidean)

Handedness (once per video):
  For each player (near/far), across shot frames (not break/rally):
    Sum right_wrist_vel and left_wrist_vel across all shot frames.
    Higher sum = dominant hand for the entire video.
  All subsequent new features use dominant/non-dominant terminology.
"""

import argparse
import json
from pathlib import Path

import numpy as np

EXP       = Path(__file__).parent.parent
OUT_NAMES = EXP / "output/feature_names.json"

# COCO 17 keypoint index → name
KP_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]
ANGLE_DEFS = [
    ("right_elbow",    "right_shoulder", "right_elbow",    "right_wrist"),
    ("left_elbow",     "left_shoulder",  "left_elbow",     "left_wrist"),
    ("right_shoulder", "right_hip",      "right_shoulder", "right_elbow"),
    ("left_shoulder",  "left_hip",       "left_shoulder",  "left_elbow"),
    ("right_knee",     "right_hip",      "right_knee",     "right_ankle"),
    ("left_knee",      "left_hip",       "left_knee",      "left_ankle"),
]
KP_IDX = {n: i for i, n in enumerate(KP_NAMES)}

NEW_FEAT_NAMES = [
    "dom_wrist_vy",
    "dom_wrist_traj_angle",
    "dom_wrist_height_chg",
    "dom_decel_ratio",
    "trunk_lean_angle",
    "shoulder_rot_speed",
    "lunge_depth",
    "wrist_height_rel",
    "arm_symmetry",
    "foot_movement_5f",
    "hip_vy",
    "wrist_vel_2deriv",
]

# ── 13 composite features [254:267] ───────────────────────────────────────────
# Group A (6): break/rally composites using court position + pose
# Group B (7): receiver reaction in t+3..t+20 window (urgency_ratio dropped)
_SERVE_BOX_NEAR_Y = (0.76,  4.72)   # from motion_energy.py SERVE_BOX_NEAR_Y
_SERVE_BOX_FAR_Y  = (8.68, 12.64)   # from motion_energy.py SERVE_BOX_FAR_Y

COMPOSITE_FEAT_NAMES = [
    # Group A
    "both_at_base",               # 0  binary: near y<3m AND far y>10.4m
    "one_still_one_move",         # 1  |near_vel - far_vel| / max_vel
    "upright_both",               # 2  binary: both |trunk_lean| < 10°
    "serve_ready",                # 3  binary: player in service box with arm raised
    "explosive_asymmetry",        # 4  max_accel/min_accel court-space, clipped 0-10
    "net_approach",               # 5  max directional court-y vel toward 6.7m
    # Group B
    "receiver_max_court_disp",    # 6  metres, receiver in t+3..t+20 window
    "receiver_court_y_at_peak",   # 7  court_y of receiver at peak displacement frame
    "receiver_court_x_at_peak",   # 8  court_x of receiver at peak displacement frame
    "receiver_frames_to_peak_norm", # 9  frames_to_peak / 20
    "receiver_max_wrist_accel",   # 10 max |dom_wvel[t+1]-dom_wvel[t]| in window
    "receiver_max_trunk_change",  # 11 max |trunk_lean[t+1]-trunk_lean[t]| in window
    "receiver_direction",         # 12 cy_at_peak - cy_at_t (signed)
]
assert len(COMPOSITE_FEAT_NAMES) == 13

# ── Sequence context features [267:279] ───────────────────────────────────────
# 11 channels: prev_shot one-hot (alphabetical, matching S3 class order)
#  1 channel:  shot_number / 10 within the current rally
SHOT_TYPES_11 = [
    "block", "clear", "drive", "drop", "flick_serve",
    "high_serve", "lift", "low_serve", "net_kill", "net_shot", "smash",
]
SEQ_FEAT_NAMES = [f"prev_{s}" for s in SHOT_TYPES_11] + ["shot_number_norm"]
assert len(SEQ_FEAT_NAMES) == 12

# ── Shuttle features [279:284] ─────────────────────────────────────────────────
SHUTTLE_FEAT_NAMES = [
    "shuttle_detected",   # 0  Visibility (0 or 1)
    "shuttle_x",          # 1  X / frame_width  (0 if not visible)
    "shuttle_y",          # 2  Y / frame_height (0 if not visible)
    "shuttle_vx",         # 3  X[t] - X[t-1]   (0 if either not visible)
    "shuttle_vy",         # 4  Y[t] - Y[t-1]   (0 if either not visible)
]
assert len(SHUTTLE_FEAT_NAMES) == 5

# ── Contact / derived features [284:289] ──────────────────────────────────────
CONTACT_FEAT_NAMES = [
    "shuttle_reversal",           # 0  vy sign change ±3f + speed>3px/f
    "near_wrist_angular_vel",     # 1  |near_dom_elbow_angle[t] - [t-1]| deg/frame
    "far_wrist_angular_vel",      # 2  |far_dom_elbow_angle[t] - [t-1]| deg/frame
    "near_shuttle_proximity",     # 3  1 if shuttle within 60px of near bbox
    "far_shuttle_proximity",      # 4  1 if shuttle within 60px of far bbox
]
assert len(CONTACT_FEAT_NAMES) == 5


# ── Feature names ──────────────────────────────────────────────────────────────
def build_feature_names() -> list[str]:
    names = []
    for role in ("near", "far"):
        for j in KP_NAMES:
            names += [f"{role}_{j}_x_norm", f"{role}_{j}_y_norm"]
        for j in KP_NAMES:
            names += [f"{role}_{j}_vx", f"{role}_{j}_vy"]
        for j in KP_NAMES:
            names += [f"{role}_{j}_ax", f"{role}_{j}_ay"]
        for angle_name, _, _, _ in ANGLE_DEFS:
            names.append(f"{role}_angle_{angle_name}")
        names.append(f"{role}_wrist_shoulder_ratio")
        names.append(f"{role}_arm_extension_ratio")
        names.append(f"{role}_visible")
        names += [f"{role}_court_x", f"{role}_court_y"]
    names += ["pixel_distance", "court_y_diff", "both_visible", "court_distance_m"]
    for role in ("near", "far"):
        for fn in NEW_FEAT_NAMES:
            names.append(f"{role}_{fn}")
    for fn in COMPOSITE_FEAT_NAMES:
        names.append(fn)
    assert len(names) == 267, f"Expected 267, got {len(names)}"
    names += SEQ_FEAT_NAMES
    assert len(names) == 279, f"Expected 279, got {len(names)}"
    names += SHUTTLE_FEAT_NAMES
    assert len(names) == 284, f"Expected 284, got {len(names)}"
    names += CONTACT_FEAT_NAMES
    assert len(names) == 289, f"Expected 289, got {len(names)}"
    return names


# ── Homography helper ──────────────────────────────────────────────────────────
def pixel_to_court(H: np.ndarray, px: float, py: float):
    pt = np.array([px, py, 1.0], dtype=np.float64)
    ct = H @ pt
    if abs(ct[2]) < 1e-9:
        return 0.0, 0.0
    return float(ct[0] / ct[2]), float(ct[1] / ct[2])


# ── Angle helper ──────────────────────────────────────────────────────────────
def compute_angle(a: np.ndarray, v: np.ndarray, b: np.ndarray) -> float:
    ra = a - v
    rb = b - v
    norm_a = np.linalg.norm(ra)
    norm_b = np.linalg.norm(rb)
    if norm_a < 1e-6 or norm_b < 1e-6:
        return 0.0
    return float(np.degrees(np.arccos(np.clip(np.dot(ra, rb) / (norm_a * norm_b), -1.0, 1.0))))


# ── Per-player feature block (113 channels, unchanged) ────────────────────────
def player_features(kpts_curr, bbox_curr, kpts_prev, kpts_prev2, H) -> np.ndarray:
    feat = np.zeros(113, dtype=np.float32)
    if kpts_curr is None or bbox_curr is None:
        return feat

    kp   = np.array(kpts_curr, dtype=np.float32)
    xy   = kp[:, :2]
    conf = kp[:, 2]

    x1, y1, x2, y2 = bbox_curr
    bw = max(x2 - x1, 1.0); bh = max(y2 - y1, 1.0)
    cx = (x1 + x2) / 2.0;   cy = (y1 + y2) / 2.0

    feat[0:34] = ((xy - np.array([cx, cy])) / np.array([bw, bh])).ravel()

    if kpts_prev is not None:
        kp_prev = np.array(kpts_prev, dtype=np.float32)
        feat[34:68] = ((xy - kp_prev[:, :2]) / np.array([bw, bh])).ravel()

    if kpts_prev is not None and kpts_prev2 is not None:
        kp_prev  = np.array(kpts_prev,  dtype=np.float32)
        kp_prev2 = np.array(kpts_prev2, dtype=np.float32)
        vel_curr = (xy             - kp_prev[:, :2])  / np.array([bw, bh])
        vel_prev = (kp_prev[:, :2] - kp_prev2[:, :2]) / np.array([bw, bh])
        feat[68:102] = (vel_curr - vel_prev).ravel()

    for i, (_, a_name, v_name, b_name) in enumerate(ANGLE_DEFS):
        ai, vi, bi = KP_IDX[a_name], KP_IDX[v_name], KP_IDX[b_name]
        if conf[ai] > 0.3 and conf[vi] > 0.3 and conf[bi] > 0.3:
            feat[102 + i] = compute_angle(xy[ai], xy[vi], xy[bi])

    rs_idx, rw_idx = KP_IDX["right_shoulder"], KP_IDX["right_wrist"]
    ls_idx, lw_idx = KP_IDX["left_shoulder"],  KP_IDX["left_wrist"]
    if conf[rs_idx] > 0.3 and conf[rw_idx] > 0.3 and bh > 0:
        feat[108] = (xy[rs_idx, 1] - xy[rw_idx, 1]) / bh
    elif conf[ls_idx] > 0.3 and conf[lw_idx] > 0.3 and bh > 0:
        feat[108] = (xy[ls_idx, 1] - xy[lw_idx, 1]) / bh

    re_idx = KP_IDX["right_elbow"]
    if conf[rs_idx] > 0.3 and conf[re_idx] > 0.3 and conf[rw_idx] > 0.3:
        upper = np.linalg.norm(xy[rs_idx] - xy[re_idx])
        lower = np.linalg.norm(xy[re_idx] - xy[rw_idx])
        total = upper + lower
        if total > 1e-3:
            feat[109] = np.linalg.norm(xy[rs_idx] - xy[rw_idx]) / total

    feat[110] = 1.0

    la_idx, ra_idx = KP_IDX["left_ankle"], KP_IDX["right_ankle"]
    if conf[la_idx] > 0.5 and conf[ra_idx] > 0.5:
        foot_px = float((xy[la_idx, 0] + xy[ra_idx, 0]) / 2)
        foot_py = float((xy[la_idx, 1] + xy[ra_idx, 1]) / 2)
    elif conf[la_idx] > 0.5:
        foot_px, foot_py = float(xy[la_idx, 0]), float(xy[la_idx, 1])
    elif conf[ra_idx] > 0.5:
        foot_px, foot_py = float(xy[ra_idx, 0]), float(xy[ra_idx, 1])
    else:
        foot_px = cx; foot_py = float(y2)

    court_x, court_y = pixel_to_court(H, foot_px, foot_py)
    feat[111] = np.clip(court_x, -10.0, 10.0)
    feat[112] = np.clip(court_y, -2.0, 16.0)
    return feat


# ── Handedness detection ───────────────────────────────────────────────────────
def compute_handedness(kpts_by_frame, bbox_by_frame, labels, T):
    """
    For each player (near/far), sum wrist velocity magnitude across all shot
    frames (labels not in {break, rally}).  Higher total → dominant hand.
    Returns {"near": "right"/"left", "far": "right"/"left"}.
    """
    acc = {role: {"right": 0.0, "left": 0.0, "n": 0} for role in ("near", "far")}
    shot_bg = {"break", "rally"}

    for t in range(1, T):
        if labels[t] in shot_bg:
            continue
        kc = kpts_by_frame[t]
        kp = kpts_by_frame[t - 1]
        bb = bbox_by_frame[t]
        if kc is None or kp is None or bb is None:
            continue

        for role in ("near", "far"):
            kc_r = kc.get(role)
            kp_r = kp.get(role)
            bb_r = bb.get(role)
            if kc_r is None or kp_r is None or bb_r is None:
                continue
            kca = np.array(kc_r, dtype=np.float32)
            kpa = np.array(kp_r, dtype=np.float32)
            x1, y1, x2, y2 = bb_r
            bw = max(x2 - x1, 1.0); bh = max(y2 - y1, 1.0)

            # Right wrist (COCO idx 10)
            rv = np.sqrt(((kca[10, 0] - kpa[10, 0]) / bw) ** 2 +
                         ((kca[10, 1] - kpa[10, 1]) / bh) ** 2)
            # Left wrist (COCO idx 9)
            lv = np.sqrt(((kca[9, 0] - kpa[9, 0]) / bw) ** 2 +
                         ((kca[9, 1] - kpa[9, 1]) / bh) ** 2)
            acc[role]["right"] += rv
            acc[role]["left"]  += lv
            acc[role]["n"]     += 1

    handedness = {}
    print("\n── Handedness detection (shot frames only) ──")
    for role in ("near", "far"):
        r = acc[role]["right"]
        l = acc[role]["left"]
        n = acc[role]["n"]
        dom = "right" if r >= l else "left"
        r_pct = r / (r + l + 1e-9) * 100
        print(f"  {role:4s}: right={r:.3f}  left={l:.3f}  → {dom.upper()}-handed"
              f"  (right {r_pct:.1f}%,  n={n} shot frames)")
        handedness[role] = dom

    return handedness


# ── 24 new biomechanical features from the existing 230-channel array ─────────
def compute_new_features(feat230: np.ndarray, handedness: dict) -> np.ndarray:
    """
    Takes the completed (T, 230) array and handedness dict.
    Returns (T, 24) float32 — 12 features × 2 players (near then far).

    All features use dominant/non-dominant, not left/right:
      right-handed player: dominant = right joints
      left-handed player:  dominant = left joints

    Channel key (per-player block of 113):
      position: joint j → [j*2, j*2+1]     (x/bw, y/bh, relative to bbox centre)
      velocity: joint j → [34+j*2, 34+j*2+1]
      accel:    joint j → [68+j*2, 68+j*2+1]
      angles:   [102..107] = right_elbow, left_elbow, right_sh, left_sh,
                             right_knee, left_knee
    """
    T = feat230.shape[0]
    new_f = np.zeros((T, 24), dtype=np.float32)

    for role_i, role in enumerate(("near", "far")):
        off  = role_i * 113   # channel offset in feat230
        base = role_i * 12    # channel offset in new_f
        right = (handedness[role] == "right")

        # Joint indices
        dw_i = 10 if right else 9    # dominant wrist
        nw_i =  9 if right else 10   # non-dominant wrist
        ds_i =  6 if right else 5    # dominant shoulder
        ns_i =  5 if right else 6    # non-dominant shoulder
        dh_i = 12 if right else 11   # dominant hip
        # Angle block: ANGLE_DEFS[4]=right_knee, [5]=left_knee
        dk_a =  4 if right else 5    # dominant knee angle index
        nk_a =  5 if right else 4    # non-dominant knee angle index

        vis = feat230[:, off + 110] > 0   # (T,) bool

        # Dominant wrist velocity (vel block: [34 + j*2, 34 + j*2+1])
        dom_wvx  = feat230[:, off + 34 + dw_i * 2]
        dom_wvy  = feat230[:, off + 34 + dw_i * 2 + 1]
        dom_wvel = np.sqrt(dom_wvx ** 2 + dom_wvy ** 2)

        # Non-dominant wrist velocity
        nd_wvx  = feat230[:, off + 34 + nw_i * 2]
        nd_wvy  = feat230[:, off + 34 + nw_i * 2 + 1]
        nd_wvel = np.sqrt(nd_wvx ** 2 + nd_wvy ** 2)

        # Position block values (x/bw, y/bh relative to bbox centre)
        dom_wy   = feat230[:, off + dw_i * 2 + 1]   # dominant wrist y_norm
        dom_shx  = feat230[:, off + ds_i * 2]
        dom_shy  = feat230[:, off + ds_i * 2 + 1]
        nd_shx   = feat230[:, off + ns_i * 2]
        dom_hipx = feat230[:, off + dh_i * 2]
        dom_hipy = feat230[:, off + dh_i * 2 + 1]

        # Hip midpoint vy (for feature 10)
        lhip_vy = feat230[:, off + 34 + 11 * 2 + 1]
        rhip_vy = feat230[:, off + 34 + 12 * 2 + 1]
        hip_vy  = (lhip_vy + rhip_vy) / 2

        # Court position (metres) — for foot movement
        court_x = feat230[:, off + 111]
        court_y = feat230[:, off + 112]

        # Knee angles (degrees)
        dom_knee = feat230[:, off + 102 + dk_a]
        nd_knee  = feat230[:, off + 102 + nk_a]

        # ── 0: dominant wrist vy (signed, norm by bh) ─────────────────────────
        new_f[:, base + 0] = np.where(vis, dom_wvy, 0.0)

        # ── 1: dominant wrist trajectory angle (radians) ──────────────────────
        traj = np.arctan2(dom_wvy, dom_wvx + 1e-9)
        new_f[:, base + 1] = np.where(vis, traj, 0.0)

        # ── 2: contact height change (lookahead 3 frames) ─────────────────────
        # dom_wy[t+3] - dom_wy[t]: positive = wrist drops (smash followthrough)
        hchg = np.zeros(T, dtype=np.float32)
        hchg[:T - 3] = dom_wy[3:] - dom_wy[:T - 3]
        for t_e in range(T - 3, T):                     # last 3 frames: use lookback
            t_ref = max(0, t_e - 3)
            hchg[t_e] = dom_wy[t_e] - dom_wy[t_ref]
        new_f[:, base + 2] = np.where(vis, hchg, 0.0)

        # ── 3: deceleration ratio vel[t] / vel[t-3] ──────────────────────────
        decel = np.ones(T, dtype=np.float32)
        decel[3:] = dom_wvel[3:] / (dom_wvel[:-3] + 1e-6)
        new_f[:, base + 3] = np.where(vis, np.clip(decel, 0.0, 10.0), 0.0)

        # ── 4: trunk lean angle (degrees) ─────────────────────────────────────
        # Hip→shoulder vector vs vertical; x uses bw-normalised, y uses bh-normalised
        trunk_dy = dom_shy - dom_hipy   # negative when shoulder above hip
        trunk_dx = dom_shx - dom_hipx
        trunk_ang = np.degrees(np.arctan2(trunk_dx, -(trunk_dy + 1e-9)))
        new_f[:, base + 4] = np.where(vis, trunk_ang, 0.0)

        # ── 5: shoulder rotation speed ────────────────────────────────────────
        sh_diff     = dom_shx - nd_shx
        sh_rot      = np.zeros(T, dtype=np.float32)
        sh_rot[1:]  = sh_diff[1:] - sh_diff[:-1]
        new_f[:, base + 5] = np.where(vis, sh_rot, 0.0)

        # ── 6: lunge depth (dom_knee - nd_knee, degrees) ──────────────────────
        new_f[:, base + 6] = np.where(vis, dom_knee - nd_knee, 0.0)

        # ── 7: wrist height relative ──────────────────────────────────────────
        # (dom_wy - dom_hipy) / (dom_shy - dom_hipy + 1e-9)
        # >1.5 = overhead, ~0 = near hip, <0 = below hip (underarm)
        wh_rel = (dom_wy - dom_hipy) / (dom_shy - dom_hipy + 1e-9)
        new_f[:, base + 7] = np.where(vis, np.clip(wh_rel, -5.0, 5.0), 0.0)

        # ── 8: arm symmetry ───────────────────────────────────────────────────
        asym = np.abs(dom_wvel - nd_wvel) / (dom_wvel + 1e-6)
        new_f[:, base + 8] = np.where(vis, np.clip(asym, 0.0, 10.0), 0.0)

        # ── 9: foot movement over 5 frames (court metres) ─────────────────────
        foot_m = np.zeros(T, dtype=np.float32)
        foot_m[5:] = np.sqrt((court_x[5:] - court_x[:-5]) ** 2 +
                              (court_y[5:] - court_y[:-5]) ** 2)
        for t_e in range(1, min(5, T)):
            foot_m[t_e] = np.sqrt((court_x[t_e] - court_x[0]) ** 2 +
                                   (court_y[t_e] - court_y[0]) ** 2)
        new_f[:, base + 9] = np.where(vis, foot_m, 0.0)

        # ── 10: hip vy signed (already normalised by bh) ──────────────────────
        new_f[:, base + 10] = np.where(vis, hip_vy, 0.0)

        # ── 11: velocity curve shape (2nd derivative) ─────────────────────────
        vel2d = np.zeros(T, dtype=np.float32)
        vel2d[2:] = dom_wvel[2:] - 2 * dom_wvel[1:-1] + dom_wvel[:-2]
        new_f[:, base + 11] = np.where(vis, vel2d, 0.0)

    return new_f


# ── 13 composite + receiver-reaction features from the 254-channel array ──────
def compute_composite_features(feat254: np.ndarray, handedness: dict) -> np.ndarray:
    """
    Compute 13 composite channels from the completed (T, 254) feature array.
    Returns (T, 13) float32.

    Requires handedness dict {"near": "right"/"left", "far": "right"/"left"}
    to resolve dominant wrist indices.

    Channel layout (indices within returned array):
      GROUP A — break/rally composites:
        [0]  both_at_base            binary: near court_y<3m AND far court_y>10.4m
        [1]  one_still_one_move      |near_vel - far_vel| / max(near_vel, far_vel)
        [2]  upright_both            binary: both |trunk_lean| < 10°
        [3]  serve_ready             binary: player in service box with arm raised
        [4]  explosive_asymmetry     max_accel/min_accel court-space, clipped 0-10
        [5]  net_approach            max directional court-y velocity toward 6.7m
      GROUP B — receiver reaction (window t+3 to t+20; last 20 frames = zeros):
        [6]  receiver_max_court_disp    metres
        [7]  receiver_court_y_at_peak
        [8]  receiver_court_x_at_peak
        [9]  receiver_frames_to_peak_norm  (frames_to_peak)/20
        [10] receiver_max_wrist_accel
        [11] receiver_max_trunk_change
        [12] receiver_direction          cy_at_peak - cy_at_t (signed)
    """
    T = feat254.shape[0]
    new_f = np.zeros((T, 13), dtype=np.float32)

    # ── Shared extractions ────────────────────────────────────────────────────
    NEAR_OFF = 0
    FAR_OFF  = 113

    near_cx  = feat254[:, 111]          # near court_x metres
    near_cy  = feat254[:, 112]          # near court_y metres
    far_cx   = feat254[:, FAR_OFF + 111]  # = 224
    far_cy   = feat254[:, FAR_OFF + 112]  # = 225
    near_vis = feat254[:, 110]          # near visible flag
    far_vis  = feat254[:, FAR_OFF + 110]  # = 223
    # trunk_lean is new-bio feature index 4: near at ch 234, far at ch 246
    near_trunk = feat254[:, 234]
    far_trunk  = feat254[:, 246]

    # Dominant wrist indices (COCO: right=10, left=9)
    dw_near = 10 if handedness["near"] == "right" else 9
    dw_far  = 10 if handedness["far"]  == "right" else 9

    near_dom_wvx  = feat254[:, NEAR_OFF + 34 + dw_near * 2]
    near_dom_wvy  = feat254[:, NEAR_OFF + 34 + dw_near * 2 + 1]
    near_dom_wvel = np.sqrt(near_dom_wvx ** 2 + near_dom_wvy ** 2)

    far_dom_wvx   = feat254[:, FAR_OFF  + 34 + dw_far  * 2]
    far_dom_wvy   = feat254[:, FAR_OFF  + 34 + dw_far  * 2 + 1]
    far_dom_wvel  = np.sqrt(far_dom_wvx ** 2 + far_dom_wvy ** 2)

    # Court-space velocity (m/frame) and acceleration (m/frame²)
    near_vel = np.zeros(T, dtype=np.float32)
    near_vel[1:] = np.sqrt((near_cx[1:] - near_cx[:-1]) ** 2 +
                            (near_cy[1:] - near_cy[:-1]) ** 2)
    far_vel = np.zeros(T, dtype=np.float32)
    far_vel[1:]  = np.sqrt((far_cx[1:]  - far_cx[:-1])  ** 2 +
                            (far_cy[1:]  - far_cy[:-1])  ** 2)

    near_accel = np.zeros(T, dtype=np.float32)
    near_accel[2:] = np.abs(near_vel[2:] - near_vel[1:-1])
    far_accel = np.zeros(T, dtype=np.float32)
    far_accel[2:]  = np.abs(far_vel[2:]  - far_vel[1:-1])

    # Wrist velocity magnitude acceleration (for receiver reaction)
    near_waccel = np.zeros(T, dtype=np.float32)
    near_waccel[1:] = np.abs(near_dom_wvel[1:] - near_dom_wvel[:-1])
    far_waccel = np.zeros(T, dtype=np.float32)
    far_waccel[1:]  = np.abs(far_dom_wvel[1:]  - far_dom_wvel[:-1])

    # Trunk angle change per frame
    near_trunk_ch = np.zeros(T, dtype=np.float32)
    near_trunk_ch[1:] = np.abs(near_trunk[1:] - near_trunk[:-1])
    far_trunk_ch = np.zeros(T, dtype=np.float32)
    far_trunk_ch[1:]  = np.abs(far_trunk[1:]  - far_trunk[:-1])

    # ── GROUP A ───────────────────────────────────────────────────────────────

    # [0] both_at_base: near y<3m AND far y>10.4m, both visible
    new_f[:, 0] = ((near_cy < 3.0) & (far_cy > 10.4) &
                   (near_vis > 0) & (far_vis > 0)).astype(np.float32)

    # [1] one_still_one_move: |near_vel - far_vel| / max(near_vel, far_vel)
    vel_max = np.maximum(near_vel, far_vel)
    new_f[:, 1] = np.abs(near_vel - far_vel) / (vel_max + 1e-6)

    # [2] upright_both: both |trunk_lean| < 10°, both visible
    new_f[:, 2] = ((np.abs(near_trunk) < 10.0) & (np.abs(far_trunk) < 10.0) &
                   (near_vis > 0) & (far_vis > 0)).astype(np.float32)

    # [3] serve_ready: player in service box AND either wrist above shoulder
    # Positions are (y - bbox_cy) / bh; wrist above shoulder → wrist_y_norm < shoulder_y_norm
    # COCO: left_shoulder=5, right_shoulder=6, left_wrist=9, right_wrist=10
    near_rs_y = feat254[:, NEAR_OFF + 6  * 2 + 1]   # right shoulder y_norm
    near_ls_y = feat254[:, NEAR_OFF + 5  * 2 + 1]   # left  shoulder y_norm
    near_rw_y = feat254[:, NEAR_OFF + 10 * 2 + 1]   # right wrist   y_norm
    near_lw_y = feat254[:, NEAR_OFF + 9  * 2 + 1]   # left  wrist   y_norm
    far_rs_y  = feat254[:, FAR_OFF  + 6  * 2 + 1]
    far_ls_y  = feat254[:, FAR_OFF  + 5  * 2 + 1]
    far_rw_y  = feat254[:, FAR_OFF  + 10 * 2 + 1]
    far_lw_y  = feat254[:, FAR_OFF  + 9  * 2 + 1]

    near_arm_raised = (near_rw_y < near_rs_y) | (near_lw_y < near_ls_y)
    far_arm_raised  = (far_rw_y  < far_rs_y)  | (far_lw_y  < far_ls_y)

    near_in_box = ((near_cy >= _SERVE_BOX_NEAR_Y[0]) & (near_cy <= _SERVE_BOX_NEAR_Y[1]) &
                   (near_vis > 0))
    far_in_box  = ((far_cy  >= _SERVE_BOX_FAR_Y[0])  & (far_cy  <= _SERVE_BOX_FAR_Y[1]) &
                   (far_vis  > 0))

    new_f[:, 3] = ((near_in_box & near_arm_raised) | (far_in_box & far_arm_raised)).astype(np.float32)

    # [4] explosive_asymmetry: max(near_accel, far_accel) / min, clipped 0-10
    max_acc = np.maximum(near_accel, far_accel)
    min_acc = np.minimum(near_accel, far_accel)
    new_f[:, 4] = np.clip(max_acc / (min_acc + 1e-6), 0.0, 10.0)

    # [5] net_approach: max directional court-y velocity toward net (y=6.7m)
    # near player: toward net = +delta_cy (y increases toward net from near baseline)
    # far  player: toward net = -delta_cy (y decreases toward net from far baseline)
    near_toward_net = np.zeros(T, dtype=np.float32)
    near_toward_net[1:] = near_cy[1:] - near_cy[:-1]
    far_toward_net = np.zeros(T, dtype=np.float32)
    far_toward_net[1:]  = -(far_cy[1:] - far_cy[:-1])
    new_f[:, 5] = np.maximum(near_toward_net, far_toward_net)

    # ── GROUP B — receiver reaction ───────────────────────────────────────────
    WIN_S = 3    # window start offset from t
    WIN_E = 20   # window end offset from t (inclusive)

    for t in range(T - WIN_E):   # last WIN_E frames = zeros
        w_s = t + WIN_S
        w_e = min(t + WIN_E + 1, T)
        if w_s >= T:
            break

        # Hitter = player with higher dominant wrist velocity at frame t
        # Receiver = other player
        if near_dom_wvel[t] >= far_dom_wvel[t]:
            # near is hitter, far is receiver
            rec_cx_win  = far_cx[w_s:w_e]
            rec_cy_win  = far_cy[w_s:w_e]
            rec_waccel  = far_waccel[w_s:w_e]
            rec_trunk   = far_trunk_ch[w_s:w_e]
            rec_cx_base = far_cx[t]
            rec_cy_base = far_cy[t]
            rec_vis     = far_vis[t]
        else:
            # far is hitter, near is receiver
            rec_cx_win  = near_cx[w_s:w_e]
            rec_cy_win  = near_cy[w_s:w_e]
            rec_waccel  = near_waccel[w_s:w_e]
            rec_trunk   = near_trunk_ch[w_s:w_e]
            rec_cx_base = near_cx[t]
            rec_cy_base = near_cy[t]
            rec_vis     = near_vis[t]

        if rec_vis == 0 or len(rec_cx_win) == 0:
            continue   # missing receiver → zeros

        displacements = np.sqrt((rec_cx_win - rec_cx_base) ** 2 +
                                (rec_cy_win - rec_cy_base) ** 2)
        peak_idx = int(np.argmax(displacements))

        new_f[t, 6]  = displacements[peak_idx]
        new_f[t, 7]  = rec_cy_win[peak_idx]
        new_f[t, 8]  = rec_cx_win[peak_idx]
        new_f[t, 9]  = (peak_idx + WIN_S) / 20.0       # frames_to_peak / 20
        new_f[t, 10] = float(np.max(rec_waccel)) if len(rec_waccel) > 0 else 0.0
        new_f[t, 11] = float(np.max(rec_trunk))  if len(rec_trunk)  > 0 else 0.0
        new_f[t, 12] = rec_cy_win[peak_idx] - rec_cy_base   # signed direction

    return new_f


# ── 12 sequence context features [267:279] ────────────────────────────────────
def compute_sequence_features(labels: list, T: int) -> np.ndarray:
    """
    Build 12 sequence context channels per frame.

    Channels:
      [0:11]  prev_shot one-hot (11 classes, SHOT_TYPES_11 alphabetical order)
      [11]    shot_number_norm = shot_number_in_rally / 10.0

    Rules:
      break  → reset all state; this frame = zeros
      rally  → carry forward prev context; if transitioning OUT of a shot,
               update prev_shot_vec to that shot's one-hot first
      shot_X → if new shot started: update prev_shot_vec from old current_shot;
               fill with (prev_shot_vec, shot_number/10)
    """
    feat = np.zeros((T, 12), dtype=np.float32)

    SHOT_SET  = set(SHOT_TYPES_11)
    shot_idx  = {s: i for i, s in enumerate(SHOT_TYPES_11)}

    prev_shot_vec = np.zeros(11, dtype=np.float32)
    shot_number   = 0
    current_shot  = None   # shot type we are currently inside

    for t in range(T):
        lbl = labels[t]

        if lbl == "break":
            prev_shot_vec = np.zeros(11, dtype=np.float32)
            shot_number   = 0
            current_shot  = None
            # feat[t] stays zeros

        elif lbl == "rally":
            if current_shot is not None:
                # We just transitioned from a shot into a rally gap —
                # record that shot as the "previous" shot going forward
                prev_shot_vec = np.zeros(11, dtype=np.float32)
                prev_shot_vec[shot_idx[current_shot]] = 1.0
                current_shot = None
            feat[t, :11] = prev_shot_vec
            feat[t, 11]  = shot_number / 10.0

        else:  # shot frame
            if lbl not in SHOT_SET:
                # Unknown label (shouldn't happen after GT generation, but be safe)
                feat[t, :11] = prev_shot_vec
                feat[t, 11]  = shot_number / 10.0
                continue

            if lbl != current_shot:
                # New shot starting
                if current_shot is not None:
                    # Transitioned directly from one shot to the next (no rally gap)
                    prev_shot_vec = np.zeros(11, dtype=np.float32)
                    prev_shot_vec[shot_idx[current_shot]] = 1.0
                # else: first shot in this rally → prev_shot_vec already zeros
                shot_number  += 1
                current_shot  = lbl

            feat[t, :11] = prev_shot_vec
            feat[t, 11]  = shot_number / 10.0

    return feat


# ── 5 shuttle features [279:284] ──────────────────────────────────────────────
def load_shuttle_csv(csv_path: str, T: int, frame_w: int, frame_h: int) -> np.ndarray:
    """
    Load TrackNetV3 filtered CSV and build (T, 5) shuttle feature array.

    CSV columns: Frame, Visibility, X, Y  (X/Y in original video pixels)

    Channels:
      0  shuttle_detected  Visibility (0 or 1)
      1  shuttle_x         X / frame_w  (0 if not visible)
      2  shuttle_y         Y / frame_h  (0 if not visible)
      3  shuttle_vx        X[t] - X[t-1]  (0 if either frame not visible)
      4  shuttle_vy        Y[t] - Y[t-1]  (0 if either frame not visible)

    If csv_path is None or the file does not exist, returns all-zeros (T, 5).
    """
    import csv as _csv

    feat = np.zeros((T, 5), dtype=np.float32)

    if csv_path is None or not Path(csv_path).exists():
        return feat

    # raw_x / raw_y indexed by frame; None where not visible
    raw_x: list = [None] * T
    raw_y: list = [None] * T

    with open(csv_path, newline="") as fh:
        reader = _csv.DictReader(fh)
        for row in reader:
            fi  = int(row["Frame"])
            vis = int(row["Visibility"])
            if fi < 0 or fi >= T:
                continue
            if vis == 1:
                raw_x[fi] = float(row["X"])
                raw_y[fi] = float(row["Y"])

    for t in range(T):
        if raw_x[t] is None:
            continue                          # not visible — channels stay 0
        feat[t, 0] = 1.0                      # shuttle_detected
        feat[t, 1] = raw_x[t] / frame_w      # shuttle_x  (normalised)
        feat[t, 2] = raw_y[t] / frame_h      # shuttle_y  (normalised)
        if t > 0 and raw_x[t - 1] is not None:
            feat[t, 3] = raw_x[t] - raw_x[t - 1]   # shuttle_vx  (pixels)
            feat[t, 4] = raw_y[t] - raw_y[t - 1]   # shuttle_vy  (pixels)

    visible = int(feat[:, 0].sum())
    print(f"  Shuttle CSV: {visible}/{T} frames detected "
          f"({100 * visible / T:.1f}%)  — {Path(csv_path).name}")
    return feat


# ── 5 contact / derived features [284:289] ────────────────────────────────────
def compute_contact_features(
    feats267: np.ndarray,
    shuttle: np.ndarray,
    handedness: dict,
    bbox_by_frame: list,
    frame_w: int,
    frame_h: int,
) -> np.ndarray:
    """
    Compute 5 contact-detection features from pose + shuttle data.

    Args:
        feats267:     (T, 267) base feature array (for elbow angle channels)
        shuttle:      (T, 5)   shuttle features (detected, x_norm, y_norm, vx_pix, vy_pix)
        handedness:   {"near": "right"/"left", "far": "right"/"left"}
        bbox_by_frame: list[dict|None] — raw pixel bboxes per frame
        frame_w / frame_h: original video resolution (for de-normalising shuttle xy)

    Returns (T, 5) float32:
        [0] shuttle_reversal:       contact indicator (vy sign-flip ±3f + speed>3px)
        [1] near_wrist_angular_vel: |dom_elbow_angle[t] - angle[t-1]| deg/frame
        [2] far_wrist_angular_vel:  same for far player
        [3] near_shuttle_proximity: 1 if shuttle within 60px of near bbox
        [4] far_shuttle_proximity:  1 if shuttle within 60px of far bbox
    """
    T   = feats267.shape[0]
    out = np.zeros((T, 5), dtype=np.float32)

    detected = shuttle[:, 0] > 0.5          # (T,) bool
    svx_pix  = shuttle[:, 3]                 # shuttle vx in pixels/frame
    svy_pix  = shuttle[:, 4]                 # shuttle vy in pixels/frame
    speed    = np.sqrt(svx_pix ** 2 + svy_pix ** 2)   # (T,)
    sx_pix   = shuttle[:, 1] * frame_w       # raw shuttle x (pixels)
    sy_pix   = shuttle[:, 2] * frame_h       # raw shuttle y (pixels)

    # ── [0] shuttle_reversal ─────────────────────────────────────────────────
    # 1 if, within ±3 frames of t, shuttle_vy changes sign AND any detected
    # frame in that window has speed > 3.0 px/frame.
    WINDOW      = 3
    SPEED_THRESH = 3.0
    for t in range(T):
        if not detected[t]:
            continue
        w_s = max(0, t - WINDOW)
        w_e = min(T, t + WINDOW + 1)
        wmask = detected[w_s:w_e]
        if wmask.sum() < 2:
            continue
        wvy   = svy_pix[w_s:w_e][wmask]
        wspd  = speed   [w_s:w_e][wmask]
        if wvy.max() > 0 and wvy.min() < 0 and wspd.max() > SPEED_THRESH:
            out[t, 0] = 1.0

    # ── [1, 2] wrist_angular_velocity (dominant elbow angle change) ──────────
    # ANGLE_DEFS order: [0]=right_elbow, [1]=left_elbow → channels [102], [103]
    # Near player: off=0,  Far player: off=113
    for role_i, role in enumerate(("near", "far")):
        off   = role_i * 113
        right = (handedness[role] == "right")
        # dominant elbow: right_elbow=index 0 → ch 102, left_elbow=index 1 → ch 103
        angle_ch = off + 102 + (0 if right else 1)
        angles   = feats267[:, angle_ch]
        vis      = feats267[:, off + 110] > 0   # player visible flag

        ang_vel       = np.zeros(T, dtype=np.float32)
        ang_vel[1:]   = np.abs(angles[1:] - angles[:-1])
        out[:, 1 + role_i] = np.where(vis, ang_vel, 0.0)

    # ── [3, 4] shuttle_player_proximity ──────────────────────────────────────
    PROX = 60.0
    for t in range(T):
        if not detected[t]:
            continue
        sx = sx_pix[t]
        sy = sy_pix[t]
        bb = bbox_by_frame[t]
        if bb is None:
            continue
        for role_i, role in enumerate(("near", "far")):
            bbox = bb.get(role) if isinstance(bb, dict) else None
            if bbox is None:
                continue
            x1, y1, x2, y2 = bbox
            if x1 - PROX <= sx <= x2 + PROX and y1 - PROX <= sy <= y2 + PROX:
                out[t, 3 + role_i] = 1.0

    reversal_cnt = int(out[:, 0].sum())
    prox_near    = int(out[:, 3].sum())
    prox_far     = int(out[:, 4].sum())
    print(f"  Contact features: reversal={reversal_cnt}  prox_near={prox_near}  prox_far={prox_far}")
    return out


# ── Label generation from ground_truth.json ───────────────────────────────────
def generate_labels_from_gt(gt_path: str, T: int) -> list:
    """
    Build a per-frame label list from a ground_truth.json file.

    Label priority (highest to lowest):
      shot_type  >  rally  >  break
    """
    with open(gt_path) as f:
        gt = json.load(f)
    labels = ["break"] * T
    for seg in gt["segments"]:
        if seg["type"] == "rally":
            for fi in range(seg["start_frame"], min(seg["end_frame"], T)):
                labels[fi] = "rally"
            for shot in seg.get("shots", []):
                for fi in range(shot["clip_start_frame"], min(shot["clip_end_frame"], T)):
                    labels[fi] = shot["shot_type"]
    return labels


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rtmpose", required=True,
                        help="Tracking JSON: source_tracks_players.json (new pipeline) "
                             "or rtmpose_all_frames.json (old format)")
    parser.add_argument("--labels",  default=None, help="Per-frame labels JSON (old path)")
    parser.add_argument("--gt",      default=None, help="ground_truth.json (generates labels)")
    parser.add_argument("--court",   required=True, help="court_config.json (homography)")
    parser.add_argument("--out",     required=True, help="Output .npy path")
    parser.add_argument("--shuttle", default=None,  help="TrackNetV3 filtered shuttle CSV (Frame,Visibility,X,Y)")
    args = parser.parse_args()

    if args.labels is None and args.gt is None:
        parser.error("Provide either --labels or --gt")

    RTMPOSE_F = Path(args.rtmpose)
    COURT_F   = Path(args.court)
    OUT_NPY   = Path(args.out)

    print("Loading data...")
    with open(RTMPOSE_F) as f:
        rtm = json.load(f)
    with open(COURT_F) as f:
        court = json.load(f)

    H      = np.array(court["homography_pixel_to_court"], dtype=np.float64)
    frames = rtm["frames"]
    T      = len(frames)
    print(f"Video: {T} frames")

    if args.gt is not None:
        labels = generate_labels_from_gt(args.gt, T)
        print(f"Labels from GT: {dict(sorted({l: labels.count(l) for l in set(labels)}.items()))}")
        # Save generated labels alongside the output .npy
        labels_out = OUT_NPY.with_suffix("").parent / (OUT_NPY.stem.replace("_features", "") + "_frame_labels.json")
        labels_out.parent.mkdir(exist_ok=True)
        with open(labels_out, "w") as f:
            json.dump({"total_frames": T, "labels": labels}, f)
        print(f"Labels saved  → {labels_out}")
    else:
        with open(Path(args.labels)) as f:
            labels = json.load(f)["labels"]

    # ── Detect input format ───────────────────────────────────────────────────
    # New pipeline format: frames[i]["players"] is a list of player dicts with "role"
    # Old RTMPose format:  frames[i]["players"] is a dict with "near"/"far" keys
    is_new_format = isinstance(frames[0]["players"], list)
    print(f"Input format: {'new pipeline (source_tracks_players)' if is_new_format else 'old RTMPose'}")

    kpts_by_frame: list = [None] * T
    bbox_by_frame: list = [None] * T
    for fr in frames:
        idx = fr["frame_idx"]
        if is_new_format:
            # New format: players is a list; each player has role, bbox, pose
            near_kpts = far_kpts = None
            near_bbox = far_bbox = None
            for p in fr["players"]:
                role = p.get("role")
                if role not in ("near", "far"):
                    continue
                pose = p.get("pose")
                if pose and pose.get("valid", False) and pose.get("landmarks_xy"):
                    xy  = pose["landmarks_xy"]   # [[x, y], ...] — 17 COCO kps
                    vis = pose["landmarks_vis"]   # [v, ...] — 17 visibility scores
                    kpts = [[xy[i][0], xy[i][1], vis[i]] for i in range(len(xy))]
                    if role == "near":
                        near_kpts, near_bbox = kpts, p["bbox"]
                    else:
                        far_kpts,  far_bbox  = kpts, p["bbox"]
            kpts_by_frame[idx] = {"near": near_kpts, "far": far_kpts}
            bbox_by_frame[idx] = {"near": near_bbox, "far": far_bbox}
        else:
            # Old RTMPose format: players is always a dict with both roles present
            kpts_by_frame[idx] = {
                "near": fr["players"]["near"]["keypoints"],
                "far":  fr["players"]["far"]["keypoints"],
            }
            bbox_by_frame[idx] = {
                "near": fr["players"]["near"]["bbox"],
                "far":  fr["players"]["far"]["bbox"],
            }

    # ── Step 0: Handedness detection ──────────────────────────────────────────
    handedness = compute_handedness(kpts_by_frame, bbox_by_frame, labels, T)

    # ── Step 1: Existing 230-channel features ─────────────────────────────────
    features_230 = np.zeros((T, 230), dtype=np.float32)
    issues = 0
    for t in range(T):
        kp_curr  = kpts_by_frame[t]
        kp_prev  = kpts_by_frame[t - 1] if t >= 1 else None
        kp_prev2 = kpts_by_frame[t - 2] if t >= 2 else None
        bb_curr  = bbox_by_frame[t]

        for i, role in enumerate(("near", "far")):
            off = i * 113
            features_230[t, off:off + 113] = player_features(
                kp_curr[role]  if kp_curr  else None,
                bb_curr[role]  if bb_curr  else None,
                kp_prev[role]  if kp_prev  else None,
                kp_prev2[role] if kp_prev2 else None,
                H,
            )

        near_vis = features_230[t, 110]
        far_vis  = features_230[t, 113 + 110]
        both_vis = float(near_vis > 0 and far_vis > 0)
        features_230[t, 228] = both_vis

        if both_vis:
            def fp(bb):
                x1, y1, x2, y2 = bb
                return (x1 + x2) / 2.0, float(y2)
            npx, npy = fp(bb_curr["near"])
            fpx, fpy = fp(bb_curr["far"])
            features_230[t, 226] = float(np.sqrt((npx - fpx) ** 2 + (npy - fpy) ** 2))
            n_cy = features_230[t, 112]; f_cy = features_230[t, 113 + 112]
            n_cx = features_230[t, 111]; f_cx = features_230[t, 113 + 111]
            features_230[t, 227] = abs(n_cy - f_cy)
            features_230[t, 229] = float(np.sqrt((n_cx - f_cx) ** 2 + (n_cy - f_cy) ** 2))

        if not np.all(np.isfinite(features_230[t])):
            features_230[t] = np.nan_to_num(features_230[t], nan=0.0, posinf=0.0, neginf=0.0)
            issues += 1

        if t % 300 == 0 and t > 0:
            print(f"  {t}/{T} frames processed...")

    print(f"230-channel pass done. Issues: {issues}")

    # ── Step 2: 24 new biomechanical features ─────────────────────────────────
    features_24 = compute_new_features(features_230, handedness)

    # NaN/inf clean-up on new features
    issues2 = 0
    for t in range(T):
        if not np.all(np.isfinite(features_24[t])):
            features_24[t] = np.nan_to_num(features_24[t], nan=0.0, posinf=0.0, neginf=0.0)
            issues2 += 1
    if issues2:
        print(f"Fixed {issues2} NaN/inf frames in new (bio) features.")

    # ── Step 3: Assemble 254-channel array ────────────────────────────────────
    features_254 = np.concatenate([features_230, features_24], axis=1)
    assert features_254.shape == (T, 254), f"Expected (T,254), got {features_254.shape}"

    # ── Step 4: 13 composite + receiver-reaction features ─────────────────────
    features_13 = compute_composite_features(features_254, handedness)

    issues3 = 0
    for t in range(T):
        if not np.all(np.isfinite(features_13[t])):
            features_13[t] = np.nan_to_num(features_13[t], nan=0.0, posinf=0.0, neginf=0.0)
            issues3 += 1
    if issues3:
        print(f"Fixed {issues3} NaN/inf frames in composite features.")

    # ── Step 5: Assemble 267-channel base array ───────────────────────────────
    features_267 = np.concatenate([features_254, features_13], axis=1)
    assert features_267.shape == (T, 267), f"Expected (T,267), got {features_267.shape}"

    # ── Step 6: 12 sequence context features (appended WITHOUT normalisation) ─
    features_12 = compute_sequence_features(labels, T)
    assert features_12.shape == (T, 12)

    features_279 = np.concatenate([features_267, features_12], axis=1)
    assert features_279.shape == (T, 279), f"Expected (T,279), got {features_279.shape}"

    # ── Step 7: 5 shuttle features (appended WITHOUT normalisation) ───────────
    frame_w = court.get("frame_size", {}).get("width",  1920)
    frame_h = court.get("frame_size", {}).get("height", 1080)
    features_5_shuttle = load_shuttle_csv(args.shuttle, T, frame_w, frame_h)
    assert features_5_shuttle.shape == (T, 5)

    # ── Step 8: 5 contact / derived features ──────────────────────────────────
    features_5_contact = compute_contact_features(
        features_267, features_5_shuttle, handedness, bbox_by_frame, frame_w, frame_h
    )
    assert features_5_contact.shape == (T, 5)

    features = np.concatenate([features_279, features_5_shuttle, features_5_contact], axis=1)
    assert features.shape == (T, 289), f"Expected (T,289), got {features.shape}"

    OUT_NPY.parent.mkdir(exist_ok=True)
    np.save(str(OUT_NPY), features)
    print(f"Saved features → {OUT_NPY}  shape={features.shape}")

    feat_names = build_feature_names()
    with open(OUT_NAMES, "w") as f:
        json.dump(feat_names, f, indent=2)
    print(f"Saved names   → {OUT_NAMES}")

    # ── Sanity check ──────────────────────────────────────────────────────────
    label_arr = np.array(labels)
    rw_vx_ch  = 34 + 10 * 2
    rw_vy_ch  = rw_vx_ch + 1
    wrist_vel = np.sqrt(features[:, rw_vx_ch] ** 2 + features[:, rw_vy_ch] ** 2)
    smash_m   = label_arr == "smash"
    break_m   = label_arr == "break"
    print("\n── Sanity check: near player right_wrist velocity ──")
    print(f"  smash ({smash_m.sum()}): mean={wrist_vel[smash_m].mean():.4f}"
          f"  max={wrist_vel[smash_m].max():.4f}")
    print(f"  break ({break_m.sum()}): mean={wrist_vel[break_m].mean():.4f}"
          f"  max={wrist_vel[break_m].max():.4f}")

    print("\n── Per-label frame counts ──")
    unique, cnts = np.unique(label_arr, return_counts=True)
    for u, c in sorted(zip(unique, cnts), key=lambda x: -x[1]):
        print(f"  {u:<14} {c:>5} frames")


if __name__ == "__main__":
    main()
