"""
mstcn_inference.py — MS-TCN shot classifier for lane3_mstcn and lane1_rule_based.

TWO MODES:

1. Full cascade (lane3_mstcn — default):
   Reads tracks_players.json, computes 267-ch base features + 5 shuttle channels, runs S1→S2→S3 cascade.
   Outputs: "rallies" (from S1) + "shots" with shot_type (from S2+S3).

   conda run -n vjepa2 python experiments/exp007_rtmpose/mstcn_inference.py \\
     --tracks  results/{job_id}/phase1/{stem}_tracks_players.json \\
     --court   results/{job_id}/court_config.json \\
     --output  results/{job_id}/mstcn_track/{stem}_mstcn_shots.json

2. Stage-3-only (lane1_rule_based — shot classification only):
   Takes Phase 3 rule-based shots, runs S3 on a ±15-frame window around
   each contact frame, majority-vote → shot_type. No S1/S2 needed.
   Outputs: same shots with shot_type + shot_type_confidence added.

   conda run -n vjepa2 python experiments/exp007_rtmpose/mstcn_inference.py \\
     --tracks  results/{job_id}/phase1/{stem}_tracks_players.json \\
     --court   results/{job_id}/court_config.json \\
     --shots   results/{job_id}/phase3/{stem}_shots.json \\
     --stage3-only \\
     --output  results/{job_id}/phase3/{stem}_classified_shots.json
"""

import argparse
import json
import sys
import numpy as np
import torch
from collections import Counter
from pathlib import Path

# Import feature computation from exp007 scripts
EXP = Path(__file__).parent
sys.path.insert(0, str(EXP / "scripts"))
from ms_tcn import MSTCN, predict
from compute_features import (player_features, compute_new_features,
                               compute_composite_features, SHOT_TYPES_11,
                               load_shuttle_csv, compute_contact_features)

EXP_MODELS  = EXP / "models"
SERVE_TYPES = {"low_serve", "high_serve", "flick_serve", "drive_serve"}
MIN_SEG_LEN = 5   # minimum frames for a valid shot segment
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Fallback half-width for --stage3-only when a shot has no clip_range.
# Primary window comes from each shot's clip_range (Phase 3 output) which
# adapts per shot automatically. This constant is only used when clip_range
# is missing. Based on training data: median seg=33 frames, p25=26, p75=48.
STAGE3_WINDOW = 20


# ── Format adapter ─────────────────────────────────────────────────────────────

def load_tracks(tracks_path: str):
    """
    Read tracks_players.json and return:
      kpts_by_frame: list[dict|None]  — {role: [[x,y,conf]×17]}
      bbox_by_frame: list[dict|None]  — {role: [x1,y1,x2,y2]}
      T:             int              — total frames
      fps:           float
      frame_w:       int              — video frame width  (for shuttle normalisation)
      frame_h:       int              — video frame height (for shuttle normalisation)
    """
    with open(tracks_path) as f:
        data = json.load(f)

    frames = data["frames"]
    T      = len(frames)
    meta   = data.get("metadata", {})
    fps    = meta.get("fps", 30.0)
    res    = meta.get("resolution", [1920, 1080])
    frame_w, frame_h = int(res[0]), int(res[1])

    kpts_by_frame: list = [None] * T
    bbox_by_frame: list = [None] * T

    for fr in frames:
        idx = fr.get("frame_idx", 0)
        if idx >= T:
            continue

        kpts_entry: dict = {}
        bbox_entry: dict = {}

        for player in fr.get("players", []):
            role = player.get("role")
            if role not in ("near", "far"):
                continue
            bbox = player.get("bbox")
            pose = player.get("pose", {})
            if not pose or not pose.get("valid", False) or not bbox:
                continue
            lxy  = pose.get("landmarks_xy", [])
            lvis = pose.get("landmarks_vis", [])
            if len(lxy) == 17 and len(lvis) == 17:
                # Convert [[x,y], vis] → [[x,y,conf]]
                kpts_entry[role] = [[xy[0], xy[1], vis]
                                    for xy, vis in zip(lxy, lvis)]
                bbox_entry[role] = bbox

        kpts_by_frame[idx] = kpts_entry or None
        bbox_by_frame[idx] = bbox_entry or None

    return kpts_by_frame, bbox_by_frame, T, fps, frame_w, frame_h


# ── Handedness inference ───────────────────────────────────────────────────────

def infer_handedness(kpts_by_frame, bbox_by_frame, T):
    """
    Estimate dominant (racket) arm without ground-truth labels by summing
    wrist velocity across ALL frames — the racket hand moves more overall.
    Returns {"near": "right"/"left", "far": "right"/"left"}.
    """
    acc = {r: {"right": 0.0, "left": 0.0} for r in ("near", "far")}

    for t in range(1, T):
        kc = kpts_by_frame[t]
        kp = kpts_by_frame[t - 1]
        bb = bbox_by_frame[t]
        if kc is None or kp is None or bb is None:
            continue
        for role in ("near", "far"):
            if role not in kc or role not in kp or role not in bb:
                continue
            kca = np.array(kc[role], dtype=np.float32)
            kpa = np.array(kp[role], dtype=np.float32)
            x1, y1, x2, y2 = bb[role]
            bw = max(x2 - x1, 1.0)
            bh = max(y2 - y1, 1.0)
            # COCO: right_wrist=10, left_wrist=9
            rv = float(np.sqrt(((kca[10, 0] - kpa[10, 0]) / bw) ** 2 +
                               ((kca[10, 1] - kpa[10, 1]) / bh) ** 2))
            lv = float(np.sqrt(((kca[9,  0] - kpa[9,  0]) / bw) ** 2 +
                               ((kca[9,  1] - kpa[9,  1]) / bh) ** 2))
            acc[role]["right"] += rv
            acc[role]["left"]  += lv

    handedness = {}
    for role in ("near", "far"):
        r, l  = acc[role]["right"], acc[role]["left"]
        dom   = "right" if r >= l else "left"
        r_pct = r / (r + l + 1e-9) * 100
        print(f"  {role}: right={r:.1f}  left={l:.1f}  → {dom.upper()} ({r_pct:.1f}% right)")
        handedness[role] = dom

    return handedness


# ── Feature computation ────────────────────────────────────────────────────────

def compute_254_features(kpts_by_frame, bbox_by_frame, T, H_p2c, handedness):
    """Compute 267-channel feature array, matching compute_features.py exactly."""
    features_230 = np.zeros((T, 230), dtype=np.float32)
    issues = 0

    for t in range(T):
        kp_curr  = kpts_by_frame[t]
        kp_prev  = kpts_by_frame[t - 1] if t >= 1 else None
        kp_prev2 = kpts_by_frame[t - 2] if t >= 2 else None
        bb_curr  = bbox_by_frame[t]

        for i_role, role in enumerate(("near", "far")):
            off = i_role * 113
            features_230[t, off:off + 113] = player_features(
                kp_curr [role] if kp_curr  and role in kp_curr  else None,
                bb_curr [role] if bb_curr  and role in bb_curr  else None,
                kp_prev [role] if kp_prev  and role in kp_prev  else None,
                kp_prev2[role] if kp_prev2 and role in kp_prev2 else None,
                H_p2c,
            )

        near_vis = features_230[t, 110]
        far_vis  = features_230[t, 113 + 110]
        both_vis = float(near_vis > 0 and far_vis > 0)
        features_230[t, 228] = both_vis

        if both_vis and bb_curr:
            def foot_pt(bb):
                x1, y1, x2, y2 = bb
                return (x1 + x2) / 2.0, float(y2)
            npx, npy = foot_pt(bb_curr["near"])
            fpx, fpy = foot_pt(bb_curr["far"])
            features_230[t, 226] = float(np.sqrt((npx - fpx) ** 2 + (npy - fpy) ** 2))
            n_cx = features_230[t, 111]; n_cy = features_230[t, 112]
            f_cx = features_230[t, 113 + 111]; f_cy = features_230[t, 113 + 112]
            features_230[t, 227] = abs(n_cy - f_cy)
            features_230[t, 229] = float(np.sqrt((n_cx - f_cx) ** 2 + (n_cy - f_cy) ** 2))

        if not np.all(np.isfinite(features_230[t])):
            features_230[t] = np.nan_to_num(features_230[t], nan=0.0, posinf=0.0, neginf=0.0)
            issues += 1

    if issues:
        print(f"  Fixed {issues} non-finite frames in 230-ch features.")

    features_24 = compute_new_features(features_230, handedness)
    for t in range(T):
        if not np.all(np.isfinite(features_24[t])):
            features_24[t] = np.nan_to_num(features_24[t], nan=0.0, posinf=0.0, neginf=0.0)

    features_254 = np.concatenate([features_230, features_24], axis=1)

    features_13 = compute_composite_features(features_254, handedness)
    for t in range(T):
        if not np.all(np.isfinite(features_13[t])):
            features_13[t] = np.nan_to_num(features_13[t], nan=0.0, posinf=0.0, neginf=0.0)

    return np.concatenate([features_254, features_13], axis=1)


# ── Model loading ──────────────────────────────────────────────────────────────

def load_models():
    """Load final MS-TCN models and training-set normalisation stats."""
    stats = np.load(EXP_MODELS / "training_stats.npz")
    mean  = stats["mean"]
    std   = stats["std"]

    def _load(path):
        ckpt = torch.load(path, map_location="cpu")
        m = MSTCN(ckpt["in_channels"], ckpt["hidden"], ckpt["num_classes"],
                  ckpt["dilations"], ckpt["kernel_size"], dropout=0.3)
        m.load_state_dict(ckpt["state_dict"])
        m.eval().to(DEVICE)
        return m, ckpt["classes"]

    m1, _       = _load(EXP_MODELS / "ms_tcn_final_stage1.pt")
    m2, _       = _load(EXP_MODELS / "ms_tcn_final_stage2.pt")
    m3, s3_cls  = _load(EXP_MODELS / "ms_tcn_final_stage3.pt")
    return m1, m2, m3, s3_cls, mean, std


# ── Cascade inference ──────────────────────────────────────────────────────────

def run_cascade(feats_norm, m1, m2, m3, s3_classes, shuttle: np.ndarray, contact: np.ndarray):
    """
    3-stage cascade → per-frame label strings.

    feats_norm: (T, 267) — base features already normalised.
    shuttle:    (T, 5)   — shuttle features (un-normalised); zeros if unavailable.
    contact:    (T, 5)   — contact/derived features (un-normalised); contact[:, :3] used by S2.

    Stage input channels (matching training):
      S1: 261 normalised base + 5 shuttle = 266 ch
      S2: 267 normalised base + 5 shuttle + 3 contact = 275 ch
      S3: 267 base + 12 sequential context + 5 shuttle = 284 ch
    """
    T          = feats_norm.shape[0]
    all_idx    = list(range(T))

    feats_t_s1 = torch.tensor(
        np.concatenate([feats_norm[:, :261], shuttle], axis=1),
        dtype=torch.float32).unsqueeze(0).to(DEVICE)   # (1, T, 266)
    feats_t_s2 = torch.tensor(
        np.concatenate([feats_norm, shuttle, contact[:, :3]], axis=1),
        dtype=torch.float32).unsqueeze(0).to(DEVICE)   # (1, T, 275)

    # S1 — break vs active
    s1_out  = predict(m1, feats_t_s1, all_idx)
    act_idx = [i for i, p in enumerate(s1_out) if p == 1]

    # S2 — rally vs shot (on active frames only)
    s2_map: dict = {}
    if act_idx:
        s2_out = predict(m2, feats_t_s2, act_idx)
        s2_map = dict(zip(act_idx, s2_out.tolist()))

    shot_frames_set = {i for i, p in s2_map.items() if p == 1}

    # Assign rally index to each active frame (new rally each time S1 breaks)
    frame_to_rally: dict = {}
    r_idx    = 0
    in_break = True
    for i in range(T):
        if s1_out[i] == 0:
            in_break = True
        else:
            if in_break:
                r_idx   += 1
                in_break = False
            frame_to_rally[i] = r_idx

    # Group shot frames into contiguous segments
    shot_segs: list = []   # [(seg_start, seg_end, rally_idx), ...]
    sorted_shots = sorted(shot_frames_set)
    if sorted_shots:
        s0 = sorted_shots[0]
        seg_start = seg_end = s0
        for fi in sorted_shots[1:]:
            if fi == seg_end + 1:
                seg_end = fi
            else:
                shot_segs.append((seg_start, seg_end, frame_to_rally.get(seg_start, 0)))
                seg_start = seg_end = fi
        shot_segs.append((seg_start, seg_end, frame_to_rally.get(seg_start, 0)))

    # Sequential S3 inference — process shots in temporal order, per rally
    shot_idx_map = {s: i for i, s in enumerate(SHOT_TYPES_11)}
    s3_map: dict = {}                      # frame_idx → s3 class index
    rally_state:  dict = {}                # r_idx → (prev_shot_vec, shot_number)

    for seg_start, seg_end, r in shot_segs:
        if r not in rally_state:
            rally_state[r] = (np.zeros(11, dtype=np.float32), 0)
        prev_vec, shot_num = rally_state[r]
        shot_num += 1
        N = seg_end - seg_start + 1

        # Build 12-ch context for this shot (same for every frame in the segment)
        ctx           = np.zeros((N, 12), dtype=np.float32)
        ctx[:, :11]   = prev_vec
        ctx[:, 11]    = shot_num / 10.0

        seg_raw     = feats_norm[seg_start:seg_end + 1]
        seg_shuttle = shuttle[seg_start:seg_end + 1]
        # InstanceNorm requires ≥2 spatial elements — pad single-frame segments
        if N == 1:
            seg_raw     = np.concatenate([seg_raw,     seg_raw],     axis=0)
            ctx         = np.concatenate([ctx,         ctx],         axis=0)
            seg_shuttle = np.concatenate([seg_shuttle, seg_shuttle], axis=0)
        seg_feats = np.concatenate([seg_raw, ctx, seg_shuttle], axis=1)  # (N_eff, 284)
        seg_t     = torch.tensor(seg_feats, dtype=torch.float32).unsqueeze(0).to(DEVICE)

        s3_preds  = predict(m3, seg_t, list(range(seg_feats.shape[0])))  # indices into s3_classes
        s3_preds  = s3_preds[:N]   # trim back if padded
        for local_i, fi in enumerate(range(seg_start, seg_end + 1)):
            s3_map[fi] = int(s3_preds[local_i])

        # Majority vote over the segment → update prev_shot for the next shot
        counts    = Counter(s3_preds.tolist())
        best_cls  = counts.most_common(1)[0][0]
        new_prev  = np.zeros(11, dtype=np.float32)
        shot_name = s3_classes[best_cls]
        if shot_name in shot_idx_map:
            new_prev[shot_idx_map[shot_name]] = 1.0
        rally_state[r] = (new_prev, shot_num)

    # Build per-frame label list
    labels = []
    for i in range(T):
        if s1_out[i] == 0:
            labels.append("break")
        elif s2_map.get(i, 0) == 0:
            labels.append("rally")
        else:
            labels.append(s3_classes[s3_map.get(i, 0)])
    return labels


# ── Per-frame labels → rally segments (S1 output) ─────────────────────────────

def labels_to_rallies(labels, fps):
    """
    Extract S1 break/active segments → rally candidates.

    Any run of non-break labels (rally or shot_type) is an active segment.
    Minimum length: 0.5 seconds.
    """
    T   = len(labels)
    MIN_RALLY_FRAMES = max(1, int(fps * 0.5))
    rallies = []
    i = 0
    while i < T:
        if labels[i] == "break":
            i += 1
            continue
        j = i
        while j < T and labels[j] != "break":
            j += 1
        seg_len = j - i
        if seg_len >= MIN_RALLY_FRAMES:
            rallies.append({
                "rally_idx":    len(rallies) + 1,
                "start_frame":  i,
                "end_frame":    j,
                "start_sec":    round(i / fps, 2),
                "end_sec":      round(j / fps, 2),
                "duration_sec": round(seg_len / fps, 2),
                "source":       "mstcn_s1",
            })
        i = j
    return rallies


# ── Per-frame → shot events ────────────────────────────────────────────────────

def labels_to_shots(labels, feats, fps, mstcn_rallies, handedness):
    """
    Segment per-frame label list into shot events.

    Contact frame  = midpoint of segment.
    Player         = assigned per-rally via Viterbi on strict alternation:
                     both possible starting players are scored using each shot's
                     dominant-wrist velocity evidence; the higher-scoring sequence
                     is kept, guaranteeing near/far/near/far alternation.
    Confidence     = segment_length / 30, clipped to [0, 1].
    rally_idx      = assigned from mstcn_rallies (S1 output).
    """
    T = len(labels)

    # Build frame → rally_idx lookup from MS-TCN's own S1 rally segments
    frame_to_rally: dict = {}
    for rally in mstcn_rallies:
        ri = rally["rally_idx"]
        for f in range(rally["start_frame"], min(rally["end_frame"] + 1, T)):
            frame_to_rally[f] = ri

    # Wrist velocity channel indices in the 267-ch (unnormalised) feature array.
    # Layout: [0:34] near positions, [34:68] near velocities, ... + 113 for far.
    # COCO keypoint indices: left_wrist=9, right_wrist=10
    # velocity slot for kp k: [34 + k*2, 34 + k*2 + 1]
    NEAR_LVX, NEAR_LVY = 34 + 9 * 2,       34 + 9 * 2 + 1   # 52, 53
    NEAR_RVX, NEAR_RVY = 34 + 10 * 2,      34 + 10 * 2 + 1  # 54, 55
    FAR_LVX,  FAR_LVY  = 34 + 9 * 2 + 113, 34 + 9 * 2 + 114 # 165, 166
    FAR_RVX,  FAR_RVY  = 34 + 10 * 2 + 113, 34 + 10 * 2 + 114  # 167, 168

    # Pick dominant (racket) wrist channels per player from handedness
    if handedness.get("near") == "left":
        NEAR_DVX, NEAR_DVY = NEAR_LVX, NEAR_LVY
    else:
        NEAR_DVX, NEAR_DVY = NEAR_RVX, NEAR_RVY
    if handedness.get("far") == "left":
        FAR_DVX, FAR_DVY = FAR_LVX, FAR_LVY
    else:
        FAR_DVX, FAR_DVY = FAR_RVX, FAR_RVY

    def _wrist_score(contact_frame: int, vx: int, vy: int) -> float:
        """Mean dominant-wrist speed over contact_frame ± 3 frames."""
        ws = max(0, contact_frame - 3)
        we = min(T, contact_frame + 4)
        return float(np.mean(np.sqrt(feats[ws:we, vx] ** 2 +
                                     feats[ws:we, vy] ** 2)))

    # ── Pass 1: collect raw shot records (no player assigned yet) ────────────
    # S3 produces per-frame labels; consecutive frames with the same S3 class
    # form one candidate shot. S2 segments are too coarse (6–17s spans) to
    # serve as shot boundaries — S3 label transitions are the actual boundaries.
    raw_shots = []
    i = 0
    while i < T:
        if labels[i] in ("break", "rally"):
            i += 1
            continue

        shot_type = labels[i]
        j = i
        while j < T and labels[j] == shot_type:
            j += 1
        seg_len = j - i

        if seg_len >= MIN_SEG_LEN:
            contact_frame = (i + j) // 2
            near_spd = _wrist_score(contact_frame, NEAR_DVX, NEAR_DVY)
            far_spd  = _wrist_score(contact_frame, FAR_DVX,  FAR_DVY)
            raw_shots.append({
                "contact_frame":    contact_frame,
                "seg_len":          seg_len,
                "shot_type":        shot_type,
                "s3_confidence":    1.0,   # single S3 class per segment by construction
                "rally_idx":        frame_to_rally.get(contact_frame, 0),
                "near_spd":         near_spd,
                "far_spd":          far_spd,
                "clip_range":       [max(0, i - 10), min(T - 1, j + 10)],
            })

        i = j

    # ── Pass 2: per-rally Viterbi — strict alternation ────────────────────────
    # Group shots by rally_idx
    from collections import defaultdict
    rally_shots: dict = defaultdict(list)
    for s in raw_shots:
        rally_shots[s["rally_idx"]].append(s)

    # For each rally score seq_A (starts near) vs seq_B (starts far)
    player_map: dict = {}  # contact_frame → "near"/"far"
    for ri, rshots in rally_shots.items():
        N = len(rshots)
        near_log = np.log(np.array([s["near_spd"] for s in rshots]) + 1e-8)
        far_log  = np.log(np.array([s["far_spd"]  for s in rshots]) + 1e-8)

        score_A = score_B = 0.0
        for k in range(N):
            if k % 2 == 0:
                score_A += near_log[k]   # seq_A even → near
                score_B += far_log[k]    # seq_B even → far
            else:
                score_A += far_log[k]    # seq_A odd  → far
                score_B += near_log[k]   # seq_B odd  → near

        if score_A >= score_B:
            seq = ["near" if k % 2 == 0 else "far" for k in range(N)]
        else:
            seq = ["far" if k % 2 == 0 else "near" for k in range(N)]

        for k, s in enumerate(rshots):
            player_map[s["contact_frame"]] = seq[k]

    # ── Pass 3: build final shot list ─────────────────────────────────────────
    shots = []
    for s in raw_shots:
        shots.append({
            "shot_idx":         len(shots) + 1,
            "rally_idx":        s["rally_idx"],
            "contact_frame":    s["contact_frame"],
            "contact_time_sec": round(s["contact_frame"] / fps, 3),
            "player":           player_map[s["contact_frame"]],
            "is_serve":         s["shot_type"] in SERVE_TYPES,
            "confidence":       round(min(1.0, s["seg_len"] / 30.0), 3),
            "shot_type":        s["shot_type"],
            "clip_range":       s["clip_range"],
            "detection_signals": {
                "mstcn_segment_length": s["seg_len"],
                "s3_majority_conf":     s["s3_confidence"],
                "near_wrist_speed":     round(s["near_spd"], 4),
                "far_wrist_speed":      round(s["far_spd"],  4),
            },
        })

    return shots


# ── Stage-3-only classification (lane1_rule_based) ────────────────────────────

def run_stage3_only(feats_norm, shots_data, m3, s3_classes, fps, shuttle: np.ndarray, contact: np.ndarray):
    """
    Classify Phase 3 rule-based shots using MS-TCN S3 only.

    Window: each shot's clip_range [start, end] from Phase 3. Falls back to
    contact_frame ± STAGE3_WINDOW if clip_range is absent.

    Sequential context: shots are processed in temporal order within each rally.
    Shot N's context = (prev_shot = S3 prediction of shot N-1, shot_number=N/10).
    Shot 1 in a rally gets prev_shot=zeros.

    Returns the shots list with shot_type, shot_type_confidence, and
    shot_type_source fields added in-place.
    """
    T      = feats_norm.shape[0]
    shots  = shots_data.get("shots", [])
    shot_idx_map = {s: i for i, s in enumerate(SHOT_TYPES_11)}

    # Group shots by rally; process each rally in temporal order
    from collections import defaultdict
    rally_shots: dict = defaultdict(list)
    for shot in shots:
        r = shot.get("rally_idx", 0)
        rally_shots[r].append(shot)

    for r_idx in sorted(rally_shots):
        r_shots = sorted(rally_shots[r_idx], key=lambda s: s.get("contact_frame", 0))
        prev_vec   = np.zeros(11, dtype=np.float32)
        shot_num   = 0

        for shot in r_shots:
            cf         = shot.get("contact_frame", 0)
            clip_range = shot.get("clip_range")
            if clip_range and len(clip_range) == 2:
                win_s = max(0, clip_range[0])
                win_e = min(T - 1, clip_range[1])
            else:
                win_s = max(0, cf - STAGE3_WINDOW)
                win_e = min(T - 1, cf + STAGE3_WINDOW)

            if win_s > win_e:
                shot["shot_type"]            = "unknown"
                shot["shot_type_confidence"] = 0.0
                shot["shot_type_source"]     = "mstcn_s3"
                continue

            shot_num += 1
            N = win_e - win_s + 1

            # Build 12-ch context (same for all frames in this window)
            ctx        = np.zeros((N, 12), dtype=np.float32)
            ctx[:, :11] = prev_vec
            ctx[:, 11]  = shot_num / 10.0

            seg_raw     = feats_norm[win_s:win_e + 1]
            seg_shuttle = shuttle[win_s:win_e + 1]
            if N == 1:  # InstanceNorm needs ≥2 spatial elements
                seg_raw     = np.concatenate([seg_raw,     seg_raw],     axis=0)
                ctx         = np.concatenate([ctx,         ctx],         axis=0)
                seg_shuttle = np.concatenate([seg_shuttle, seg_shuttle], axis=0)
            seg_feats = np.concatenate([seg_raw, ctx, seg_shuttle], axis=1)  # (N_eff, 284)
            seg_t     = torch.tensor(seg_feats, dtype=torch.float32).unsqueeze(0).to(DEVICE)

            s3_preds   = predict(m3, seg_t, list(range(seg_feats.shape[0])))
            s3_preds   = s3_preds[:N]   # trim back if padded
            preds_list = s3_preds.tolist() if hasattr(s3_preds, "tolist") else list(s3_preds)
            counts     = Counter(preds_list)
            best_idx, best_count = counts.most_common(1)[0]

            shot["shot_type"]            = s3_classes[best_idx]
            shot["shot_type_confidence"] = round(best_count / len(preds_list), 3)
            shot["shot_type_source"]     = "mstcn_s3"
            shot["is_serve"]             = s3_classes[best_idx] in SERVE_TYPES

            # Update context for next shot in this rally
            prev_vec = np.zeros(11, dtype=np.float32)
            if s3_classes[best_idx] in shot_idx_map:
                prev_vec[shot_idx_map[s3_classes[best_idx]]] = 1.0

    return shots


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="MS-TCN inference — full cascade or stage-3-only")
    ap.add_argument("--tracks",      required=True, help="Phase 1 tracks_players.json")
    ap.add_argument("--court",       required=True, help="court_config.json")
    ap.add_argument("--output",      required=True, help="Output JSON path")
    ap.add_argument("--stage3-only", action="store_true",
                    help="Classify rule-based shots with S3 only (skips S1+S2)")
    ap.add_argument("--shots",       help="Phase 3 shots JSON (required with --stage3-only)")
    ap.add_argument("--shuttle",     help="TrackNetV3 filtered shuttle CSV (Frame,Visibility,X,Y)")
    args = ap.parse_args()

    if args.stage3_only and not args.shots:
        ap.error("--stage3-only requires --shots <phase3_shots.json>")

    print(f"[MS-TCN Inference]  mode={'stage3-only' if args.stage3_only else 'full-cascade'}  device={DEVICE}")

    # Homography
    with open(args.court) as f:
        court = json.load(f)
    H = np.array(court["homography_pixel_to_court"], dtype=np.float64)

    # Load tracks + compute features (shared by both modes)
    print("\nLoading tracks...")
    kpts_by_frame, bbox_by_frame, T, fps, frame_w, frame_h = load_tracks(args.tracks)
    print(f"  {T} frames @ {fps:.1f} fps  ({frame_w}×{frame_h})")

    print("\nHandedness detection:")
    handedness = infer_handedness(kpts_by_frame, bbox_by_frame, T)

    print("\nComputing 267-channel base features...")
    feats = compute_254_features(kpts_by_frame, bbox_by_frame, T, H, handedness)
    print(f"  Features: {feats.shape}")

    # Normalisation: only the 267 base channels (stats shape = (267,))
    # Sequence context channels [267:279] and shuttle [279:284] are NOT normalised.
    stats      = np.load(EXP_MODELS / "training_stats.npz")
    feats_norm = (feats - stats["mean"]) / stats["std"]   # (T, 267) normalised

    # Shuttle features [279:284] — zeros if CSV not provided or TrackNetV3 failed
    print("\nLoading shuttle features...")
    shuttle = load_shuttle_csv(args.shuttle, T, frame_w, frame_h)  # (T, 5)

    # Contact / derived features [284:289]
    print("\nComputing contact features...")
    contact = compute_contact_features(feats, shuttle, handedness, bbox_by_frame, frame_w, frame_h)  # (T, 5)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # ── Stage-3-only mode (lane1_rule_based) ─────────────────────────────────
    if args.stage3_only:
        with open(args.shots) as f:
            shots_data = json.load(f)
        n_shots = len(shots_data.get("shots", []))
        print(f"\nLoading Stage 3 model...")
        ckpt     = torch.load(EXP_MODELS / "ms_tcn_final_stage3.pt", map_location="cpu")
        m3       = MSTCN(ckpt["in_channels"], ckpt["hidden"], ckpt["num_classes"],
                         ckpt["dilations"], ckpt["kernel_size"], dropout=0.3)
        m3.load_state_dict(ckpt["state_dict"])
        m3.eval().to(DEVICE)
        s3_classes = ckpt["classes"]
        print(f"  S3 classes ({len(s3_classes)}): {s3_classes}")

        print(f"\nClassifying {n_shots} Phase 3 shots with MS-TCN S3 (window=clip_range, fallback=±{STAGE3_WINDOW})...")
        shots = run_stage3_only(feats_norm, shots_data, m3, s3_classes, fps, shuttle, contact)

        type_counts = Counter(s["shot_type"] for s in shots)
        print("  Shot types assigned:")
        for stype, cnt in type_counts.most_common():
            print(f"    {stype:<15s} {cnt}")

        out = {
            "metadata": {
                "total_frames": T,
                "fps": fps,
                "total_shots_classified": len(shots),
                "source": "mstcn_stage3_only",
                "model": "ms_tcn_final_stage3.pt",
                "mode": "stage3_only",
            },
            "shots": shots,
        }
        with open(out_path, "w") as f:
            json.dump(out, f)
        print(f"\nSaved → {out_path}")
        return

    # ── Full cascade mode (lane3_mstcn) ──────────────────────────────────────
    print("\nLoading models (S1 + S2 + S3)...")
    m1, m2, m3, s3_classes, mean, std = load_models()
    print(f"  S3 classes ({len(s3_classes)}): {s3_classes}")

    print("\nRunning S1→S2→S3 cascade...")
    labels = run_cascade(feats_norm, m1, m2, m3, s3_classes, shuttle, contact)
    c = Counter(labels)
    print("  Label distribution:")
    for lbl, cnt in c.most_common():
        print(f"    {lbl:<15s} {cnt:6d}  ({cnt/T*100:5.1f}%)")

    rallies = labels_to_rallies(labels, fps)
    print(f"\nDetected {len(rallies)} rally segments (S1):")
    for r in rallies[:10]:
        print(f"  R{r['rally_idx']:2d}  f{r['start_frame']:5d}–{r['end_frame']:5d}  "
              f"{r['duration_sec']:.1f}s")
    if len(rallies) > 10:
        print(f"  ... and {len(rallies) - 10} more")

    shots = labels_to_shots(labels, feats, fps, rallies, handedness)
    print(f"\nDetected {len(shots)} shots (S2+S3):")
    for s in shots[:15]:
        print(f"  R{s['rally_idx']:2d} f{s['contact_frame']:5d}  "
              f"{s['player']:<5s}  {s['shot_type']:<15s}  "
              f"conf={s['confidence']:.2f}  len={s['detection_signals']['mstcn_segment_length']}")
    if len(shots) > 15:
        print(f"  ... and {len(shots) - 15} more")

    out = {
        "metadata": {
            "total_frames": T,
            "fps": fps,
            "total_rallies_detected": len(rallies),
            "total_shots_detected": len(shots),
            "source": "mstcn_hierarchical",
            "models": {
                "stage1": "ms_tcn_final_stage1.pt",
                "stage2": "ms_tcn_final_stage2.pt",
                "stage3": "ms_tcn_final_stage3.pt",
            },
            "test_metrics": {
                "s1_f1": 0.707, "s2_f1": 0.866, "s3_f1": 0.538, "end_acc": 0.555,
                "note": "7 held-out rallies; S1=266-ch, S2=275-ch (267+5shuttle+3contact), S3=284-ch (267+12ctx+5shuttle)",
            },
        },
        "rallies": rallies,
        "shots": shots,
    }
    with open(out_path, "w") as f:
        json.dump(out, f)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
