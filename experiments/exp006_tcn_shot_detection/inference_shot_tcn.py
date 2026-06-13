"""
inference_shot_tcn.py — Run trained ShotTCN on a new video, write shots.json.

Steps:
  1. Load features from data/{video}_features.npy
  2. Load model from --model path
  3. Run forward pass (no grad)
  4. Post-process:
       - Gaussian smooth (sigma=3)
       - Find peaks (height=0.35, distance=20)
       - Assign player by highest wrist speed at peak frame
       - Assign confidence = probability at peak
  5. Write shots.json in Phase 3 format

Output: experiments/exp006_tcn_shot_detection/output/{video}_shots_tcn.json

Usage:
    conda run -n vjepa2 python experiments/exp006_tcn_shot_detection/inference_shot_tcn.py \\
        --video IMG_3525 \\
        --model experiments/exp006_tcn_shot_detection/runs/fold1_train_match2/best.pt

    conda run -n vjepa2 python experiments/exp006_tcn_shot_detection/inference_shot_tcn.py \\
        --video match2 \\
        --model experiments/exp006_tcn_shot_detection/runs/fold2_train_IMG3525/best.pt
"""

import argparse
import json
import sys
import numpy as np
from pathlib import Path

import torch
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

# ── Path setup ────────────────────────────────────────────────────────────────
EXP006_DIR   = Path(__file__).parent
PROLENS_ROOT = EXP006_DIR.parent.parent
sys.path.insert(0, str(EXP006_DIR))

from tcn_model import ShotTCN

# ── Post-processing config ────────────────────────────────────────────────────
GAUSSIAN_SIGMA = 3.0
PEAK_HEIGHT    = 0.35
PEAK_DISTANCE  = 20      # frames — minimum spacing between shots

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Feature indices for player assignment
IDX_NEAR_WRIST = 0
IDX_FAR_WRIST  = 1


def load_fps(video: str) -> float:
    """Load fps from data/{video}_meta.json, fallback to 29."""
    meta_path = EXP006_DIR / "data" / f"{video}_meta.json"
    if meta_path.exists():
        with open(meta_path) as f:
            meta = json.load(f)
        return float(meta.get("fps", 29))
    return 29.0


def run_inference(video: str, model_path: Path) -> None:
    """Run TCN inference on a video and write shots JSON."""
    print(f"\n=== exp006 inference_shot_tcn: {video} ===")

    # ── Load features ─────────────────────────────────────────────────────────
    feat_path = EXP006_DIR / "data" / f"{video}_features.npy"
    if not feat_path.exists():
        print(f"[ERROR] Features not found: {feat_path}")
        print(f"  Run: conda run -n vjepa2 python {EXP006_DIR}/feature_extractor.py --video {video}")
        sys.exit(1)

    features = np.load(feat_path)   # [T, 15]
    T        = features.shape[0]
    fps      = load_fps(video)
    print(f"  Features: {features.shape}, fps={fps}")

    # ── Load model ────────────────────────────────────────────────────────────
    if not model_path.exists():
        print(f"[ERROR] Model not found: {model_path}")
        print(f"  Run training first: conda run -n vjepa2 python {EXP006_DIR}/train_shot_tcn.py")
        sys.exit(1)

    model = ShotTCN().to(DEVICE)
    state = torch.load(model_path, map_location=DEVICE)
    model.load_state_dict(state)
    model.eval()
    print(f"  Loaded model: {model_path}")
    print(f"  Parameters: {model.n_params:,}")

    # ── Forward pass ──────────────────────────────────────────────────────────
    x = torch.tensor(features, dtype=torch.float32).unsqueeze(0).to(DEVICE)  # [1, T, 15]
    with torch.no_grad():
        probs = model(x).squeeze(0).cpu().numpy()   # [T,]

    print(f"  Probability curve: min={probs.min():.4f}, max={probs.max():.4f}, "
          f"mean={probs.mean():.4f}")

    # ── Post-process: smooth → peaks ──────────────────────────────────────────
    smoothed = gaussian_filter1d(probs.astype(np.float64), sigma=GAUSSIAN_SIGMA)
    peaks, peak_props = find_peaks(
        smoothed,
        height   = PEAK_HEIGHT,
        distance = PEAK_DISTANCE,
    )
    print(f"  Detected {len(peaks)} shot peaks (threshold={PEAK_HEIGHT}, dist={PEAK_DISTANCE})")

    # ── Build shots list ───────────────────────────────────────────────────────
    shots = []
    for idx, (peak_frame, peak_h) in enumerate(
            zip(peaks.tolist(), peak_props["peak_heights"].tolist()), start=1):

        # Player assignment: higher wrist speed at peak frame
        # Use a small window ±3 frames to be robust to exact peak location
        win_lo = max(0, peak_frame - 3)
        win_hi = min(T, peak_frame + 4)
        near_wrist = float(np.mean(np.abs(features[win_lo:win_hi, IDX_NEAR_WRIST])))
        far_wrist  = float(np.mean(np.abs(features[win_lo:win_hi, IDX_FAR_WRIST])))
        player     = "near" if near_wrist >= far_wrist else "far"

        contact_time = round(peak_frame / fps, 3)
        confidence   = round(float(peak_h), 4)

        shots.append({
            "shot_idx":        idx,
            "contact_frame":   peak_frame,
            "contact_time_sec": contact_time,
            "player":          player,
            "confidence":      confidence,
            "detection_signals": {
                "tcn_probability":  confidence,
                "peak_wrist_speed": round(max(near_wrist, far_wrist), 3),
                "wrist_player":     player,
            },
        })

    # ── Write output JSON ──────────────────────────────────────────────────────
    out_dir  = EXP006_DIR / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{video}_shots_tcn.json"

    output = {
        "metadata": {
            "source":               "exp006_tcn_shot_detection",
            "video":                video,
            "model":                str(model_path),
            "total_shots_detected": len(shots),
            "fps":                  fps,
            "total_frames":         T,
            "peak_height_thresh":   PEAK_HEIGHT,
            "peak_distance":        PEAK_DISTANCE,
            "gaussian_sigma":       GAUSSIAN_SIGMA,
        },
        "shots": shots,
    }

    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"  Wrote {len(shots)} shots → {out_path}")
    print(f"\n  Shot summary:")
    for s in shots:
        print(f"    [{s['shot_idx']:2d}] frame={s['contact_frame']:5d}  "
              f"t={s['contact_time_sec']:6.2f}s  "
              f"player={s['player']:<4s}  "
              f"conf={s['confidence']:.3f}")


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="exp006: TCN inference — detect shot frames in a video"
    )
    parser.add_argument(
        "--video", required=True,
        help="Video name without extension, e.g. IMG_3525 or match2"
    )
    parser.add_argument(
        "--model", required=True,
        help="Path to trained model checkpoint (.pt), relative to prolens root or absolute"
    )
    args = parser.parse_args()

    # Resolve model path: try as-is, then relative to PROLENS_ROOT
    model_path = Path(args.model)
    if not model_path.is_absolute():
        # Try relative to PROLENS_ROOT first, then EXP006_DIR
        candidate = PROLENS_ROOT / model_path
        if candidate.exists():
            model_path = candidate
        else:
            candidate2 = EXP006_DIR / model_path
            if candidate2.exists():
                model_path = candidate2

    run_inference(args.video, model_path)
