"""
eval_shot_tcn.py — Compare TCN detections vs Phase 3 baseline vs ground truth.

Loads for each video:
  - GT:     data/{video}_shots_gt.json
  - Phase 3: /home/ubuntu/vjepa2/prolens/phase3/output/{video}_shots.json (skip if missing)
  - TCN:    output/{video}_shots_tcn.json (skip if missing)

Matching tolerance: ±20 frames, greedy nearest-unmatched.

Prints side-by-side comparison table and saves output/eval_comparison.json.

Usage:
    conda run -n vjepa2 python experiments/exp006_tcn_shot_detection/eval_shot_tcn.py
"""

import json
import sys
from pathlib import Path

# ── Path setup ────────────────────────────────────────────────────────────────
EXP006_DIR   = Path(__file__).parent
PROLENS_ROOT = EXP006_DIR.parent.parent

VIDEOS    = ["IMG_3525", "match2"]
TOLERANCE = 20   # ±frames for TP matching

PHASE3_PATHS = {
    "IMG_3525": PROLENS_ROOT / "phase3" / "output" / "IMG_3525_shots.json",
    "match2":   PROLENS_ROOT / "phase3" / "output" / "match2_shots.json",
}

GT_PATHS = {
    video: EXP006_DIR / "data" / f"{video}_shots_gt.json"
    for video in VIDEOS
}

TCN_PATHS = {
    video: EXP006_DIR / "output" / f"{video}_shots_tcn.json"
    for video in VIDEOS
}


# ── Matching logic ─────────────────────────────────────────────────────────────

def match_detections(gt_frames: list[int], pred_frames: list[int],
                     tolerance: int = TOLERANCE):
    """
    Greedy matching: for each predicted shot, find closest unmatched GT within tolerance.

    Returns
    -------
    tp, fp, fn : int
    matched_pairs : list of (pred_frame, gt_frame) tuples
    """
    gt_used   = [False] * len(gt_frames)
    pred_used = [False] * len(pred_frames)
    matched_pairs = []

    for pi, pf in enumerate(pred_frames):
        best_dist = tolerance + 1
        best_gi   = -1
        for gi, gf in enumerate(gt_frames):
            if not gt_used[gi]:
                d = abs(pf - gf)
                if d <= tolerance and d < best_dist:
                    best_dist = d
                    best_gi   = gi
        if best_gi >= 0:
            gt_used[best_gi]   = True
            pred_used[pi]      = True
            matched_pairs.append((pf, gt_frames[best_gi]))

    tp = len(matched_pairs)
    fp = sum(1 for u in pred_used if not u)
    fn = sum(1 for u in gt_used   if not u)
    return tp, fp, fn, matched_pairs


def compute_metrics(gt_frames: list[int], pred_frames: list[int]):
    """Compute full metrics dict for a prediction set."""
    tp, fp, fn, pairs = match_detections(gt_frames, pred_frames)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)

    if pairs:
        avg_offset = sum(abs(p - g) for p, g in pairs) / len(pairs)
    else:
        avg_offset = 0.0

    return {
        "n_gt":        len(gt_frames),
        "n_pred":      len(pred_frames),
        "tp":          tp,
        "fp":          fp,
        "fn":          fn,
        "precision":   round(precision, 4),
        "recall":      round(recall,    4),
        "f1":          round(f1,        4),
        "avg_offset":  round(avg_offset, 1),
    }


# ── Data loaders ──────────────────────────────────────────────────────────────

def load_gt_frames(video: str) -> list[int]:
    """Load GT contact frames from data/{video}_shots_gt.json."""
    path = GT_PATHS[video]
    if not path.exists():
        print(f"  [WARN] GT not found: {path} — run label_generator.py first")
        return []
    with open(path) as f:
        shots = json.load(f)
    return [s["contact_frame"] for s in shots]


def load_phase3_frames(video: str) -> list[int] | None:
    """Load Phase 3 contact frames. Returns None if file not found."""
    path = PHASE3_PATHS.get(video)
    if path is None or not path.exists():
        return None
    with open(path) as f:
        data = json.load(f)
    return [s["contact_frame"] for s in data.get("shots", [])]


def load_tcn_frames(video: str) -> list[int] | None:
    """Load TCN contact frames. Returns None if file not found."""
    path = TCN_PATHS.get(video)
    if path is None or not path.exists():
        return None
    with open(path) as f:
        data = json.load(f)
    return [s["contact_frame"] for s in data.get("shots", [])]


# ── Pretty table printer ──────────────────────────────────────────────────────

def delta_str(val_new, val_old, higher_is_better: bool = True,
              fmt: str = "f") -> str:
    """Format a delta value with directional arrow and good/bad indicator."""
    if val_old is None:
        return "    —"
    d = val_new - val_old
    if d == 0:
        return "  0.0"
    arrow = "▲" if d > 0 else "▼"
    good  = (d > 0) == higher_is_better
    mark  = "✓" if good else "✗"
    if fmt == "f":
        return f"{d:+.3f} {arrow}{mark}"
    else:
        return f"{d:+d}    {arrow}{mark}"


def print_video_table(video: str, gt_frames: list[int],
                      p3_metrics, tcn_metrics) -> None:
    """Print side-by-side comparison table for one video."""
    W = 60
    print(f"\n{'═'*W}")
    print(f"  exp006 EVALUATION — {video}")
    print(f"{'═'*W}")

    has_p3  = p3_metrics is not None
    has_tcn = tcn_metrics is not None

    if not has_p3 and not has_tcn:
        print("  No predictions available.")
        return

    # Header
    print(f"\n  {'Metric':<22} {'Phase 3':>8} {'TCN v1':>8}  {'Delta':>10}")
    print(f"  {'─'*22} {'─'*8} {'─'*8}  {'─'*10}")

    def row(label, key, higher_is_better=True, fmt="f"):
        p3_v  = p3_metrics[key]  if has_p3  else None
        tcn_v = tcn_metrics[key] if has_tcn else None

        p3_s  = f"{p3_v:8.3f}"  if (p3_v  is not None and fmt == "f") else (f"{p3_v!s:>8}" if p3_v is not None else "       —")
        tcn_s = f"{tcn_v:8.3f}" if (tcn_v is not None and fmt == "f") else (f"{tcn_v!s:>8}" if tcn_v is not None else "       —")

        if fmt == "d":
            p3_s  = f"{p3_v:8d}"  if p3_v  is not None else "       —"
            tcn_s = f"{tcn_v:8d}" if tcn_v is not None else "       —"

        if has_tcn and has_p3 and p3_v is not None and tcn_v is not None:
            d_str = delta_str(tcn_v, p3_v, higher_is_better=higher_is_better, fmt=fmt)
        else:
            d_str = "    —"

        print(f"  {label:<22} {p3_s} {tcn_s}  {d_str}")

    row("GT shots",        "n_gt",      higher_is_better=True,  fmt="d")
    row("Predicted",       "n_pred",    higher_is_better=False, fmt="d")
    row("True Positives",  "tp",        higher_is_better=True,  fmt="d")
    row("False Positives", "fp",        higher_is_better=False, fmt="d")
    row("Missed (FN)",     "fn",        higher_is_better=False, fmt="d")
    row("Precision",       "precision", higher_is_better=True)
    row("Recall",          "recall",    higher_is_better=True)
    row("F1",              "f1",        higher_is_better=True)
    row("Avg frame offset","avg_offset",higher_is_better=False)

    print(f"\n  ▲ = increase vs Phase 3   ✓ = good direction   ✗ = worse")


def print_combined_table(all_results: dict) -> None:
    """Print combined metrics across all videos."""
    W = 60
    print(f"\n{'═'*W}")
    print(f"  exp006 EVALUATION — COMBINED (all videos)")
    print(f"{'═'*W}")

    # Aggregate
    def agg(key):
        p3_vals  = [r["phase3"][key] for r in all_results.values()
                    if r.get("phase3") is not None]
        tcn_vals = [r["tcn"][key]    for r in all_results.values()
                    if r.get("tcn") is not None]
        return p3_vals, tcn_vals

    # Sum integer metrics
    for label, key, higher in [
        ("GT shots",         "n_gt",      True),
        ("Predicted",        "n_pred",    False),
        ("True Positives",   "tp",        True),
        ("False Positives",  "fp",        False),
        ("Missed (FN)",      "fn",        False),
    ]:
        p3v, tcnv = agg(key)
        p3_s  = f"{sum(p3v):8d}"  if p3v  else "       —"
        tcn_s = f"{sum(tcnv):8d}" if tcnv else "       —"
        if p3v and tcnv:
            d = sum(tcnv) - sum(p3v)
            d_str = f"{d:+d}"
        else:
            d_str = "    —"
        if label == "GT shots":
            print(f"\n  {'Metric':<22} {'Phase 3':>8} {'TCN v1':>8}  {'Delta':>10}")
            print(f"  {'─'*22} {'─'*8} {'─'*8}  {'─'*10}")
        print(f"  {label:<22} {p3_s} {tcn_s}  {d_str}")

    # Aggregate P/R/F1 from TP/FP/FN sums
    p3_tp  = sum(r["phase3"]["tp"] for r in all_results.values() if r.get("phase3"))
    p3_fp  = sum(r["phase3"]["fp"] for r in all_results.values() if r.get("phase3"))
    p3_fn  = sum(r["phase3"]["fn"] for r in all_results.values() if r.get("phase3"))
    tcn_tp = sum(r["tcn"]["tp"]    for r in all_results.values() if r.get("tcn"))
    tcn_fp = sum(r["tcn"]["fp"]    for r in all_results.values() if r.get("tcn"))
    tcn_fn = sum(r["tcn"]["fn"]    for r in all_results.values() if r.get("tcn"))

    def prf(tp, fp, fn):
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        return p, r, f

    p3_P,  p3_R,  p3_F  = prf(p3_tp,  p3_fp,  p3_fn)
    tcn_P, tcn_R, tcn_F = prf(tcn_tp, tcn_fp, tcn_fn)

    for label, p3v, tcnv, higher in [
        ("Precision",  p3_P, tcn_P, True),
        ("Recall",     p3_R, tcn_R, True),
        ("F1",         p3_F, tcn_F, True),
    ]:
        d = tcnv - p3v
        arrow = "▲" if d > 0 else "▼"
        good  = d > 0 if higher else d < 0
        mark  = "✓" if good else "✗"
        print(f"  {label:<22} {p3v:8.3f} {tcnv:8.3f}  {d:+.3f} {arrow}{mark}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    print(f"\n{'#'*60}")
    print(f"  exp006 eval_shot_tcn.py")
    print(f"  Tolerance: ±{TOLERANCE} frames")
    print(f"{'#'*60}")

    all_results = {}
    eval_data   = {}

    for video in VIDEOS:
        print(f"\n--- {video} ---")

        gt_frames = load_gt_frames(video)
        if not gt_frames:
            print(f"  Skipping {video} — no GT frames")
            continue

        p3_frames  = load_phase3_frames(video)
        tcn_frames = load_tcn_frames(video)

        p3_metrics  = None
        tcn_metrics = None

        if p3_frames is not None:
            p3_metrics = compute_metrics(gt_frames, p3_frames)
            print(f"  Phase 3: {len(p3_frames)} predictions, F1={p3_metrics['f1']:.3f}")
        else:
            print(f"  Phase 3: not found (skipping)")

        if tcn_frames is not None:
            tcn_metrics = compute_metrics(gt_frames, tcn_frames)
            print(f"  TCN:     {len(tcn_frames)} predictions, F1={tcn_metrics['f1']:.3f}")
        else:
            print(f"  TCN:     not found (run inference_shot_tcn.py first)")

        all_results[video] = {
            "phase3": p3_metrics,
            "tcn":    tcn_metrics,
        }

        eval_data[video] = {
            "gt_contact_frames":     gt_frames,
            "phase3_contact_frames": p3_frames,
            "tcn_contact_frames":    tcn_frames,
            "phase3_metrics":        p3_metrics,
            "tcn_metrics":           tcn_metrics,
        }

        print_video_table(video, gt_frames, p3_metrics, tcn_metrics)

    # Combined table
    if len(all_results) > 1:
        print_combined_table(all_results)

    # Save JSON
    out_path = EXP006_DIR / "output" / "eval_comparison.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(eval_data, f, indent=2)
    print(f"\n  Saved: {out_path}")
    print()


if __name__ == "__main__":
    main()
