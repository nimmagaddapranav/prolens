"""
feature_extractor.py — Reads tracks_players.json + optional shuttle CSV
→ computes [T, 15] feature matrix per video, saves as .npy + metadata JSON.

Feature vector (15 dims):
  0:  near_wrist_speed        — max(left_wrist, right_wrist) px/frame (landmarks 15, 16)
  1:  far_wrist_speed         — same for far player
  2:  near_angular_velocity   — sum of abs joint angle changes from prev frame
  3:  far_angular_velocity    — same for far player
  4:  near_body_angle_dev     — sum of abs deviations from upright
  5:  far_body_angle_dev      — same for far player
  6:  near_knee_flexion       — avg(left_knee, right_knee) degrees
  7:  far_knee_flexion        — same for far player
  8:  near_arm_elevation      — abs(body_angles.left_arm_elevation)
  9:  far_arm_elevation       — same for far player
  10: near_court_speed        — meters/sec from foot_point homography
  11: far_court_speed         — same for far player
  12: shuttle_speed           — px/frame from shuttle CSV (0 if missing)
  13: shuttle_in_flight       — 1.0 if visible, 0.0 otherwise
  14: inter_player_dist       — court meters between near and far player

Usage:
    conda run -n vjepa2 python experiments/exp006_tcn_shot_detection/feature_extractor.py --video IMG_3525
    conda run -n vjepa2 python experiments/exp006_tcn_shot_detection/feature_extractor.py --video match2
"""

import argparse
import json
import numpy as np
from pathlib import Path

# ── Path setup ────────────────────────────────────────────────────────────────
PROLENS_ROOT = Path(__file__).parent.parent.parent
EXP006_DIR   = Path(__file__).parent

TRACKS_PATHS = {
    "IMG_3525": PROLENS_ROOT / "phase1" / "output" / "IMG_3525_tracks_players.json",
    "match2":   PROLENS_ROOT / "output" / "match2_tracks_players.json",
}

COURT_CONFIG_PATHS = {
    "IMG_3525": PROLENS_ROOT / "phase0" / "court_config.json",
    "match2":   PROLENS_ROOT / "phase0" / "output" / "match2" / "court_config.json",
}

SHUTTLE_CSV_PATHS = {
    "IMG_3525": PROLENS_ROOT / "phase2" / "output" / "IMG_3525_shuttle_filtered.csv",
    "match2":   PROLENS_ROOT / "phase2" / "output" / "match2_shuttle_filtered.csv",
}

FEATURE_NAMES = [
    "near_wrist_speed",
    "far_wrist_speed",
    "near_angular_velocity",
    "far_angular_velocity",
    "near_body_angle_dev",
    "far_body_angle_dev",
    "near_knee_flexion",
    "far_knee_flexion",
    "near_arm_elevation",
    "far_arm_elevation",
    "near_court_speed",
    "far_court_speed",
    "shuttle_speed",
    "shuttle_in_flight",
    "inter_player_dist",
]

# Upright posture references
UPRIGHT_TORSO_LEAN     = 0.0
UPRIGHT_TRUNK_FLEXION  = 180.0
UPRIGHT_SHOULDER_TILT  = 0.0
KNEE_FLEXION_DEFAULT   = 170.0  # standing default when player missing


def pixel_to_court(foot_xy: list, H: np.ndarray) -> np.ndarray:
    """Apply homography to convert pixel foot_point → court [x, y] in meters."""
    pt = np.array([foot_xy[0], foot_xy[1], 1.0], dtype=np.float64)
    ct = H @ pt
    return np.array([ct[0] / ct[2], ct[1] / ct[2]])


def load_shuttle_csv(csv_path: Path) -> dict:
    """
    Load shuttle CSV → dict mapping frame_idx → (speed_px, in_flight).
    Handles both Phase 2 format (Frame, Visibility, X, Y) and
    exp001 format (frame_idx, x, y, confidence, visible) — case-insensitive.
    Returns empty dict if file does not exist.
    """
    if not csv_path.exists():
        print(f"  [shuttle] CSV not found: {csv_path} — shuttle features will be 0")
        return {}

    import csv
    shuttle = {}
    prev_x, prev_y = None, None
    prev_frame = None

    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        headers_lower = {h.lower(): h for h in reader.fieldnames}

        for row in reader:
            # Normalise header names
            rl = {k.lower(): v for k, v in row.items()}

            # Detect format
            if "frame" in rl and "visibility" in rl:
                # Phase 2 format: Frame, Visibility, X, Y
                frame_idx  = int(rl["frame"])
                visibility = int(rl["visibility"])
                try:
                    x = float(rl["x"]) if visibility else None
                    y = float(rl["y"]) if visibility else None
                except (ValueError, KeyError):
                    x = y = None
            elif "frame_idx" in rl:
                # exp001 format: frame_idx, x, y, confidence, visible
                frame_idx  = int(rl["frame_idx"])
                visible_flag = rl.get("visible", "0").strip()
                visibility = int(float(visible_flag)) if visible_flag else 0
                try:
                    x = float(rl["x"]) if visibility else None
                    y = float(rl["y"]) if visibility else None
                except (ValueError, KeyError):
                    x = y = None
            else:
                continue

            in_flight = visibility == 1

            if in_flight and x is not None and y is not None:
                if prev_x is not None and prev_frame is not None and frame_idx == prev_frame + 1:
                    speed = float(np.sqrt((x - prev_x) ** 2 + (y - prev_y) ** 2))
                else:
                    speed = 0.0
                shuttle[frame_idx] = (speed, 1.0)
                prev_x, prev_y, prev_frame = x, y, frame_idx
            else:
                shuttle[frame_idx] = (0.0, 0.0)
                prev_x = prev_y = prev_frame = None

    print(f"  [shuttle] Loaded {len(shuttle)} rows, "
          f"{sum(1 for v in shuttle.values() if v[1] > 0)} in-flight frames")
    return shuttle


def get_player_features(player: dict, prev_player: dict | None,
                        H: np.ndarray, fps: float) -> tuple:
    """
    Extract the 12 per-player features from a tracks_players frame entry.
    Returns tuple: (wrist_speed, angular_vel, body_angle_dev, knee_flexion,
                    arm_elevation, court_speed, court_pos)
    where court_pos is [x, y] in meters (needed for inter_player_dist).
    """
    # ── Wrist speed (landmarks 15=left_wrist, 16=right_wrist) ────────────────
    wrist_speed = 0.0
    if player is not None:
        pose = player.get("pose", {})
        if pose.get("valid", False):
            lms = pose.get("landmarks_xy", [])
            if len(lms) > 16:
                if prev_player is not None:
                    prev_pose = prev_player.get("pose", {})
                    prev_lms  = prev_pose.get("landmarks_xy", []) if prev_pose.get("valid") else []
                    if len(prev_lms) > 16:
                        lw = float(np.linalg.norm(np.array(lms[15]) - np.array(prev_lms[15])))
                        rw = float(np.linalg.norm(np.array(lms[16]) - np.array(prev_lms[16])))
                        wrist_speed = max(lw, rw)

    # ── Angular velocity (sum of abs joint angle changes) ────────────────────
    angular_vel = 0.0
    if player is not None and prev_player is not None:
        pose      = player.get("pose", {})
        prev_pose = prev_player.get("pose", {})
        if pose.get("valid") and prev_pose.get("valid"):
            ja      = pose.get("joint_angles", {})
            prev_ja = prev_pose.get("joint_angles", {})
            for key in ja:
                if key in prev_ja:
                    angular_vel += abs(ja[key] - prev_ja[key])

    # ── Body angle deviation from upright ────────────────────────────────────
    body_angle_dev = 0.0
    if player is not None:
        pose = player.get("pose", {})
        if pose.get("valid", False):
            ba = pose.get("body_angles", {})
            body_angle_dev += abs(ba.get("torso_lean",    UPRIGHT_TORSO_LEAN)    - UPRIGHT_TORSO_LEAN)
            body_angle_dev += abs(ba.get("trunk_flexion", UPRIGHT_TRUNK_FLEXION) - UPRIGHT_TRUNK_FLEXION)
            body_angle_dev += abs(ba.get("shoulder_tilt", UPRIGHT_SHOULDER_TILT) - UPRIGHT_SHOULDER_TILT)

    # ── Knee flexion (avg of left+right knee) ────────────────────────────────
    knee_flexion = KNEE_FLEXION_DEFAULT
    if player is not None:
        pose = player.get("pose", {})
        if pose.get("valid", False):
            ja = pose.get("joint_angles", {})
            lk = ja.get("left_knee",  KNEE_FLEXION_DEFAULT)
            rk = ja.get("right_knee", KNEE_FLEXION_DEFAULT)
            knee_flexion = (lk + rk) / 2.0

    # ── Arm elevation ─────────────────────────────────────────────────────────
    arm_elevation = 0.0
    if player is not None:
        pose = player.get("pose", {})
        if pose.get("valid", False):
            ba = pose.get("body_angles", {})
            arm_elevation = abs(ba.get("left_arm_elevation", 0.0))

    # ── Court speed (m/s from foot_point homography) ─────────────────────────
    court_speed = 0.0
    court_pos   = None
    if player is not None:
        fp = player.get("foot_point")
        if fp is not None:
            court_pos = pixel_to_court(fp, H)
            if prev_player is not None:
                prev_fp = prev_player.get("foot_point")
                if prev_fp is not None:
                    prev_cp = pixel_to_court(prev_fp, H)
                    dist_m  = float(np.linalg.norm(court_pos - prev_cp))
                    court_speed = dist_m * fps  # m/s

    return (wrist_speed, angular_vel, body_angle_dev, knee_flexion,
            arm_elevation, court_speed, court_pos)


def moving_average(arr: np.ndarray, window: int = 5) -> np.ndarray:
    """Apply a simple moving average along axis 0 (time)."""
    kernel = np.ones(window) / window
    result = np.zeros_like(arr)
    for i in range(arr.shape[1]):
        result[:, i] = np.convolve(arr[:, i], kernel, mode="same")
    return result


def extract_features(video: str) -> None:
    """Main extraction function for a named video."""
    print(f"\n=== exp006 feature_extractor: {video} ===")

    # ── Validate paths ────────────────────────────────────────────────────────
    tracks_path = TRACKS_PATHS.get(video)
    if tracks_path is None:
        print(f"[ERROR] Unknown video '{video}'. Known: {list(TRACKS_PATHS.keys())}")
        return
    if not tracks_path.exists():
        print(f"[ERROR] Tracks file not found: {tracks_path}")
        print(f"  Run phase1/run_tracking.py + phase1/player_filter.py for '{video}' first.")
        return

    court_path = COURT_CONFIG_PATHS.get(video)
    if court_path is None or not court_path.exists():
        print(f"[ERROR] Court config not found: {court_path}")
        return

    shuttle_path = SHUTTLE_CSV_PATHS.get(video)

    # ── Load data ─────────────────────────────────────────────────────────────
    print(f"  Loading tracks: {tracks_path}")
    with open(tracks_path) as f:
        tracks_data = json.load(f)

    print(f"  Loading court config: {court_path}")
    with open(court_path) as f:
        court_cfg = json.load(f)
    H = np.array(court_cfg["homography_pixel_to_court"], dtype=np.float64)

    shuttle_dict = load_shuttle_csv(shuttle_path)

    meta    = tracks_data.get("metadata", {})
    fps     = float(meta.get("fps", 30))
    frames  = tracks_data.get("frames", [])
    T       = len(frames)
    print(f"  Video: {T} frames at {fps} fps")

    # ── Build raw feature matrix ───────────────────────────────────────────────
    features = np.zeros((T, 15), dtype=np.float32)

    # Maps role → player dict for the previous frame
    prev_near: dict | None = None
    prev_far:  dict | None = None

    for fi, frame in enumerate(frames):
        players = frame.get("players", [])

        # Find near/far players in this frame
        near_player: dict | None = None
        far_player:  dict | None = None
        for p in players:
            if p.get("role") == "near":
                near_player = p
            elif p.get("role") == "far":
                far_player = p

        # ── Near player features ──────────────────────────────────────────────
        (n_wrist, n_angvel, n_bodydev, n_knee, n_arm_elev,
         n_speed, n_pos) = get_player_features(near_player, prev_near, H, fps)

        # ── Far player features ───────────────────────────────────────────────
        (f_wrist, f_angvel, f_bodydev, f_knee, f_arm_elev,
         f_speed, f_pos) = get_player_features(far_player, prev_far, H, fps)

        # ── Shuttle features ──────────────────────────────────────────────────
        frame_idx = frame.get("frame_idx", fi)
        if frame_idx in shuttle_dict:
            shuttle_speed, shuttle_flight = shuttle_dict[frame_idx]
        else:
            shuttle_speed, shuttle_flight = 0.0, 0.0

        # ── Inter-player distance ─────────────────────────────────────────────
        inter_dist = 0.0
        if n_pos is not None and f_pos is not None:
            inter_dist = float(np.linalg.norm(n_pos - f_pos))

        # ── Fill feature row ──────────────────────────────────────────────────
        features[fi, 0]  = n_wrist
        features[fi, 1]  = f_wrist
        features[fi, 2]  = n_angvel
        features[fi, 3]  = f_angvel
        features[fi, 4]  = n_bodydev
        features[fi, 5]  = f_bodydev
        features[fi, 6]  = n_knee
        features[fi, 7]  = f_knee
        features[fi, 8]  = n_arm_elev
        features[fi, 9]  = f_arm_elev
        features[fi, 10] = n_speed
        features[fi, 11] = f_speed
        features[fi, 12] = shuttle_speed
        features[fi, 13] = shuttle_flight
        features[fi, 14] = inter_dist

        # Update previous players
        prev_near = near_player
        prev_far  = far_player

    # ── Smooth with 5-frame moving average ───────────────────────────────────
    print(f"  Applying 5-frame moving average smoothing...")
    features = moving_average(features, window=5)

    # ── Per-video z-score normalisation ──────────────────────────────────────
    eps = 1e-6
    feat_mean = features.mean(axis=0)
    feat_std  = features.std(axis=0)
    features  = (features - feat_mean) / (feat_std + eps)

    print(f"  Feature matrix shape: {features.shape}")
    print(f"  Feature means (pre-norm): {feat_mean.round(3)}")
    print(f"  Feature stds  (pre-norm): {feat_std.round(3)}")

    # ── Save ──────────────────────────────────────────────────────────────────
    out_dir = EXP006_DIR / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    npy_path  = out_dir / f"{video}_features.npy"
    meta_path = out_dir / f"{video}_meta.json"

    np.save(npy_path, features)

    meta_out = {
        "video":         video,
        "total_frames":  T,
        "fps":           fps,
        "feature_names": FEATURE_NAMES,
        "feature_mean":  feat_mean.tolist(),
        "feature_std":   feat_std.tolist(),
        "shuttle_frames_in_flight": int(sum(1 for v in shuttle_dict.values() if v[1] > 0)),
    }
    with open(meta_path, "w") as f:
        json.dump(meta_out, f, indent=2)

    print(f"  Saved features → {npy_path}")
    print(f"  Saved metadata → {meta_path}")
    print(f"  Done. Shape: {features.shape}")


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="exp006: Extract per-frame feature vectors from tracks_players.json"
    )
    parser.add_argument(
        "--video", required=True,
        help="Video name without extension, e.g. IMG_3525 or match2"
    )
    args = parser.parse_args()
    extract_features(args.video)
