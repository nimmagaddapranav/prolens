"""
label_generator.py — Reads ground_truth.json → soft Gaussian labels per frame.

Contact frame formula:
    contact_frame = clip_start_frame + (clip_end_frame - clip_start_frame) // 3

Soft label:
    label[t] = max(label[t], exp(-(t - contact_frame)^2 / (2 * sigma^2)))
    sigma = 4 frames, computed only within [contact_frame - 30, contact_frame + 30].

Saves:
    data/{video}_labels.npy      — shape [T,] float32
    data/{video}_shots_gt.json   — list of shot metadata dicts

Usage:
    conda run -n vjepa2 python experiments/exp006_tcn_shot_detection/label_generator.py --video IMG_3525
    conda run -n vjepa2 python experiments/exp006_tcn_shot_detection/label_generator.py --video match2

Or import as module:
    from label_generator import generate_labels
    labels, contact_frames, shot_meta = generate_labels("IMG_3525", total_frames=1529)
"""

import argparse
import json
import math
import numpy as np
from pathlib import Path

# ── Path setup ────────────────────────────────────────────────────────────────
PROLENS_ROOT = Path(__file__).parent.parent.parent
EXP006_DIR   = Path(__file__).parent

GT_PATHS = {
    "IMG_3525": PROLENS_ROOT / "videoPreprocessor" / "ground_truth.json",
    "match2":   PROLENS_ROOT / "inputVideos" / "match2" / "ground_truth.json",
}

META_PATHS = {
    "IMG_3525": EXP006_DIR / "data" / "IMG_3525_meta.json",
    "match2":   EXP006_DIR / "data" / "match2_meta.json",
}

SIGMA   = 4.0    # frames — Gaussian spread
WINDOW  = 30     # frames — compute within ±WINDOW of contact frame


def generate_labels(video: str, total_frames: int | None = None):
    """
    Generate soft Gaussian labels for a video.

    Parameters
    ----------
    video : str
        Video name, e.g. "IMG_3525" or "match2".
    total_frames : int, optional
        Override total frame count. If None, read from data/{video}_meta.json.

    Returns
    -------
    labels : np.ndarray, shape [T,], dtype float32
        Soft Gaussian label values in [0.0, 1.0] per frame.
    contact_frames : list[int]
        One contact frame per GT shot.
    shot_metadata : list[dict]
        Metadata for each shot: contact_frame, shot_type, player, clip_start, clip_end.
    """
    gt_path = GT_PATHS.get(video)
    if gt_path is None:
        raise ValueError(f"Unknown video '{video}'. Known: {list(GT_PATHS.keys())}")
    if not gt_path.exists():
        raise FileNotFoundError(f"Ground truth not found: {gt_path}")

    # Determine total_frames
    if total_frames is None:
        meta_path = META_PATHS.get(video)
        if meta_path and meta_path.exists():
            with open(meta_path) as f:
                meta = json.load(f)
            total_frames = meta["total_frames"]
        else:
            raise RuntimeError(
                f"Cannot determine total_frames for '{video}'. "
                f"Either run feature_extractor.py first or pass total_frames explicitly."
            )

    print(f"  [label_generator] {video}: {total_frames} frames")

    with open(gt_path) as f:
        gt_data = json.load(f)

    labels        = np.zeros(total_frames, dtype=np.float32)
    contact_frames: list[int] = []
    shot_metadata:  list[dict] = []

    segments = gt_data.get("segments", [])
    for seg in segments:
        if seg.get("type") != "rally":
            continue
        for shot in seg.get("shots", []):
            clip_start = int(shot["clip_start_frame"])
            clip_end   = int(shot["clip_end_frame"])
            contact_f  = clip_start + (clip_end - clip_start) // 3

            # Clamp to valid frame range
            contact_f = max(0, min(contact_f, total_frames - 1))

            contact_frames.append(contact_f)
            shot_metadata.append({
                "contact_frame": contact_f,
                "shot_type":     shot.get("shot_type", "unknown"),
                "player":        shot.get("player", "unknown"),
                "clip_start":    clip_start,
                "clip_end":      clip_end,
                "shot_idx":      shot.get("shot_idx", 0),
                "is_serve":      shot.get("is_serve", False),
            })

            # Apply soft Gaussian label within ±WINDOW
            t_lo = max(0, contact_f - WINDOW)
            t_hi = min(total_frames, contact_f + WINDOW + 1)
            for t in range(t_lo, t_hi):
                gauss_val = math.exp(-((t - contact_f) ** 2) / (2.0 * SIGMA ** 2))
                labels[t] = max(labels[t], gauss_val)

    print(f"  [label_generator] {video}: {len(contact_frames)} shots, "
          f"positive frames: {int((labels > 0.05).sum())}/{total_frames}")

    return labels, contact_frames, shot_metadata


def save_labels(video: str, total_frames: int | None = None) -> None:
    """Generate and save labels + GT shot JSON to data/ directory."""
    labels, contact_frames, shot_metadata = generate_labels(video, total_frames)

    out_dir = EXP006_DIR / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    npy_path  = out_dir / f"{video}_labels.npy"
    json_path = out_dir / f"{video}_shots_gt.json"

    np.save(npy_path, labels)
    with open(json_path, "w") as f:
        json.dump(shot_metadata, f, indent=2)

    print(f"  Saved labels  → {npy_path}")
    print(f"  Saved GT info → {json_path}")


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="exp006: Generate soft Gaussian labels from ground_truth.json"
    )
    parser.add_argument(
        "--video", required=True,
        help="Video name without extension, e.g. IMG_3525 or match2"
    )
    parser.add_argument(
        "--total-frames", type=int, default=None,
        help="Override total frame count (auto-read from meta.json if omitted)"
    )
    args = parser.parse_args()

    print(f"\n=== exp006 label_generator: {args.video} ===")
    save_labels(args.video, args.total_frames)
    print("Done.")
