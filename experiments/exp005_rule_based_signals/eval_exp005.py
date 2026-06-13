"""
eval_exp005.py — Compare baseline (Phase 2) vs exp005 (v2) rally segmentation.

Loads:
  - Baseline:  phase2/output/{video}_energy.json + phase2/output/{video}_rallies.json
  - exp005:    experiments/exp005_rule_based_signals/output/{video}_energy_v2.json
               experiments/exp005_rule_based_signals/output/{video}_rallies_v2.json
  - Ground truth: videoPreprocessor/ground_truth.json (IMG_3525)
                  inputVideos/{video}/ground_truth.json (others)

Prints side-by-side comparison table and signal discrimination improvement.
Saves results/summary.md with the findings.

Usage:
    conda run -n vjepa2 python experiments/exp005_rule_based_signals/eval_exp005.py --video IMG_3525
"""

import json
import argparse
import sys
import numpy as np
from pathlib import Path
from collections import defaultdict

EXP005_DIR   = Path(__file__).parent
PROLENS_ROOT = EXP005_DIR.parent.parent
PHASE2_DIR   = PROLENS_ROOT / "phase2"

sys.path.insert(0, str(PHASE2_DIR))


def load_json(path):
    with open(path) as f:
        return json.load(f)


def gt_frame_labels(segments, total_frames):
    labels = np.zeros(total_frames, dtype=int)
    for seg in segments:
        if seg["type"] == "rally":
            s = max(0, seg["start_frame"])
            e = min(total_frames, seg["end_frame"])
            labels[s:e] = 1
    return labels


def pred_frame_labels(rallies, total_frames):
    labels = np.zeros(total_frames, dtype=int)
    for r in rallies:
        s = max(0, r["start_frame"])
        e = min(total_frames, r["end_frame"])
        labels[s:e] = 1
    return labels


def frame_metrics(gt, pred):
    tp = int(((pred == 1) & (gt == 1)).sum())
    fp = int(((pred == 1) & (gt == 0)).sum())
    fn = int(((pred == 0) & (gt == 1)).sum())
    tn = int(((pred == 0) & (gt == 0)).sum())
    prec = tp / max(tp + fp, 1)
    rec  = tp / max(tp + fn, 1)
    f1   = 2 * prec * rec / max(prec + rec, 1e-8)
    acc  = (tp + tn) / max(len(gt), 1)
    return dict(precision=round(prec,4), recall=round(rec,4), f1=round(f1,4),
                accuracy=round(acc,4), tp=tp, fp=fp, fn=fn, tn=tn)


def avg_iou_and_boundary(gt_segs, pred_rallies, fps):
    gt_rallies = [s for s in gt_segs if s["type"] == "rally"]
    ious, start_errs, end_errs = [], [], []
    for gr in gt_rallies:
        best = 0.0
        best_pr = None
        for pr in pred_rallies:
            inter = max(0, min(gr["end_frame"], pr["end_frame"]) -
                           max(gr["start_frame"], pr["start_frame"]))
            union = (gr["end_frame"] - gr["start_frame"] +
                     pr["end_frame"] - pr["start_frame"] - inter)
            iou = inter / max(union, 1)
            if iou > best:
                best = iou
                best_pr = pr
        ious.append(best)
        if best >= 0.3 and best_pr:
            start_errs.append(abs(best_pr["start_frame"] - gr["start_frame"]))
            end_errs.append(abs(best_pr["end_frame"] - gr["end_frame"]))
    matched = sum(1 for iou in ious if iou >= 0.3)
    return dict(
        avg_iou=round(float(np.mean(ious)) if ious else 0.0, 3),
        matched=matched,
        total_gt=len(gt_rallies),
        avg_start_err_frames=round(float(np.mean(start_errs)) if start_errs else 0.0, 1),
        avg_end_err_frames=round(float(np.mean(end_errs)) if end_errs else 0.0, 1),
        avg_start_err_sec=round(float(np.mean(start_errs)) / fps if start_errs else 0.0, 2),
        avg_end_err_sec=round(float(np.mean(end_errs)) / fps if end_errs else 0.0, 2),
    )


def signal_discrimination(energy_frames, gt_labels, bool_signals, cont_signals):
    """Compute discrimination score for each signal."""
    total = len(energy_frames)
    rally_idx = np.where(gt_labels == 1)[0]
    break_idx  = np.where(gt_labels == 0)[0]
    result = {}
    for s in bool_signals:
        vals = np.array([float(f.get(s, 0)) for f in energy_frames])
        if len(vals) != total:
            continue
        r_rate = float(vals[rally_idx].mean()) if len(rally_idx) else 0.0
        b_rate = float(vals[break_idx].mean())  if len(break_idx) else 0.0
        discrim = abs(r_rate - b_rate)
        result[s] = dict(rally_pct=round(r_rate,3), break_pct=round(b_rate,3),
                         discrimination=round(discrim,3))
    for s in cont_signals:
        vals = np.array([float(f.get(s, 0)) for f in energy_frames])
        if len(vals) != total:
            continue
        r_vals = vals[rally_idx]
        b_vals = vals[break_idx]
        sep = abs(r_vals.mean() - b_vals.mean()) if len(r_vals) and len(b_vals) else 0.0
        result[s] = dict(rally_mean=round(float(r_vals.mean()),3) if len(r_vals) else None,
                         break_mean=round(float(b_vals.mean()),3) if len(b_vals) else None,
                         separation=round(float(sep),3))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default="IMG_3525")
    args = parser.parse_args()
    video = args.video

    # ── Load all data ────────────────────────────────────────────────
    if video == "IMG_3525":
        gt_path = PROLENS_ROOT / "videoPreprocessor" / "ground_truth.json"
    else:
        gt_path = PROLENS_ROOT / "inputVideos" / video / "ground_truth.json"

    base_energy_path  = PHASE2_DIR / "output" / f"{video}_energy.json"
    base_rallies_path = PHASE2_DIR / "output" / f"{video}_rallies.json"
    v2_energy_path    = EXP005_DIR / "output" / f"{video}_energy_v2.json"
    v2_rallies_path   = EXP005_DIR / "output" / f"{video}_rallies_v2.json"

    for p in [gt_path, base_energy_path, base_rallies_path, v2_energy_path, v2_rallies_path]:
        if not p.exists():
            print(f"MISSING: {p}")
            if "v2" in str(p):
                print("  → Run run_exp005.py first")
            sys.exit(1)

    gt           = load_json(gt_path)
    base_energy  = load_json(base_energy_path)
    base_rallies = load_json(base_rallies_path)
    v2_energy    = load_json(v2_energy_path)
    v2_rallies   = load_json(v2_rallies_path)

    segments     = gt["segments"]
    fps          = base_energy["metadata"]["fps"]
    total_frames = base_energy["metadata"]["n_frames"]
    gt_labels    = gt_frame_labels(segments, total_frames)

    base_pred = pred_frame_labels(base_rallies["rallies"], total_frames)
    v2_pred   = pred_frame_labels(v2_rallies["rallies"], total_frames)

    # ── Frame-level metrics ─────────────────────────────────────────
    base_fm = frame_metrics(gt_labels, base_pred)
    v2_fm   = frame_metrics(gt_labels, v2_pred)

    # ── IoU + boundary ──────────────────────────────────────────────
    base_seg = avg_iou_and_boundary(segments, base_rallies["rallies"], fps)
    v2_seg   = avg_iou_and_boundary(segments, v2_rallies["rallies"], fps)

    # ── Signal discrimination ───────────────────────────────────────
    base_frames = base_energy["frames"]
    v2_frames   = v2_energy["frames"]

    bool_base = ["both_at_base", "one_still_one_moving", "low_angular_vel",
                 "both_upright", "either_explosive"]
    bool_v2   = bool_base + ["high_wrist_speed", "deep_knee_bend",
                              "standing_knees", "high_arm_elevation"]
    cont_sigs = ["state_score", "rally_energy", "break_score", "inter_dist"]

    base_sig = signal_discrimination(base_frames, gt_labels, bool_base, cont_sigs)
    v2_sig   = signal_discrimination(v2_frames,   gt_labels, bool_v2,   cont_sigs)

    # ── Print ───────────────────────────────────────────────────────
    W = 65
    print("\n" + "═"*W)
    print(f"  exp005 EVALUATION — {video}")
    print("═"*W)
    print(f"\n{'Metric':<30} {'Baseline':>10} {'exp005 v2':>10} {'Delta':>10}")
    print(f"  {'-'*28} {'-'*10} {'-'*10} {'-'*10}")

    def row(label, b, v, fmt=".3f", higher_better=True):
        delta = v - b
        arrow = ("▲" if delta > 0 else "▼") if abs(delta) > 0.001 else "─"
        sign  = "+" if delta >= 0 else ""
        good  = (delta > 0) == higher_better
        tag   = "✓" if abs(delta) > 0.01 and good else ("✗" if abs(delta) > 0.01 and not good else "")
        print(f"  {label:<28} {b:{fmt}}{'':<4} {v:{fmt}}{'':<4} {sign}{delta:{fmt}} {arrow}{tag}")

    print("\n  RALLY SEGMENTATION:")
    row("Frame F1",        base_fm["f1"],        v2_fm["f1"])
    row("Frame Precision", base_fm["precision"], v2_fm["precision"])
    row("Frame Recall",    base_fm["recall"],    v2_fm["recall"])
    row("Frame Accuracy",  base_fm["accuracy"],  v2_fm["accuracy"])
    row("Avg IoU",         base_seg["avg_iou"],  v2_seg["avg_iou"])
    row("Matched rallies (IoU>=0.3)",
        float(base_seg["matched"]), float(v2_seg["matched"]), fmt=".0f")
    row("Avg start err (frames)",
        base_seg["avg_start_err_frames"], v2_seg["avg_start_err_frames"],
        fmt=".1f", higher_better=False)
    row("Avg end err (frames)",
        base_seg["avg_end_err_frames"], v2_seg["avg_end_err_frames"],
        fmt=".1f", higher_better=False)

    print("\n  SIGNAL DISCRIMINATION (boolean signals):")
    print(f"  {'Signal':<28} {'Base discrim':>13} {'V2 discrim':>10} {'Delta':>8}")
    print(f"  {'-'*28} {'-'*13} {'-'*10} {'-'*8}")
    all_bool = sorted(set(list(base_sig.keys()) + list(v2_sig.keys())))
    for s in all_bool:
        b_d = base_sig.get(s, {}).get("discrimination", None)
        v_d = v2_sig.get(s,   {}).get("discrimination", None)
        if b_d is None and v_d is None:
            continue
        b_str = f"{b_d:.3f}" if b_d is not None else "  new  "
        v_str = f"{v_d:.3f}" if v_d is not None else "  —   "
        d_str = f"+{v_d-b_d:.3f}" if (b_d is not None and v_d is not None) else ""
        tag = ""
        if b_d is not None and v_d is not None:
            tag = "✓" if v_d > b_d + 0.05 else ("✗" if v_d < b_d - 0.05 else "")
        print(f"  {s:<28} {b_str:>13} {v_str:>10} {d_str:>8} {tag}")

    print("\n  CONTINUOUS SIGNAL SEPARATION (rally_mean - break_mean):")
    for s in cont_sigs:
        b_s = base_sig.get(s, {}).get("separation")
        v_s = v2_sig.get(s,   {}).get("separation")
        if b_s is not None and v_s is not None:
            delta = v_s - b_s
            print(f"  {s:<20} baseline={b_s:.3f}  v2={v_s:.3f}  delta={'+' if delta>=0 else ''}{delta:.3f}")

    print("\n" + "═"*W)

    # ── Save JSON ────────────────────────────────────────────────────
    results_dir = EXP005_DIR / "results"
    results_dir.mkdir(exist_ok=True)
    out = {
        "video": video,
        "baseline": {"frame_metrics": base_fm, "segment_metrics": base_seg},
        "v2":       {"frame_metrics": v2_fm,   "segment_metrics": v2_seg},
        "signal_comparison": {
            "baseline": base_sig,
            "v2":       v2_sig,
        },
    }
    with open(results_dir / f"{video}_comparison.json", "w") as f:
        json.dump(out, f, indent=2)

    # ── Write summary.md ────────────────────────────────────────────
    f1_delta  = v2_fm["f1"] - base_fm["f1"]
    iou_delta = v2_seg["avg_iou"] - base_seg["avg_iou"]
    verdict = "PROMOTE" if (v2_fm["f1"] >= 0.70 and v2_seg["avg_iou"] >= 0.65) else \
              "PARTIAL" if (v2_fm["f1"] > base_fm["f1"] + 0.05) else "NO_CHANGE"

    summary = f"""# exp005 Results — {video}

## Verdict: {verdict}

| Metric | Baseline | exp005 v2 | Delta |
|--------|---------|-----------|-------|
| Rally Frame F1 | {base_fm['f1']:.3f} | {v2_fm['f1']:.3f} | {f1_delta:+.3f} |
| Avg IoU | {base_seg['avg_iou']:.3f} | {v2_seg['avg_iou']:.3f} | {iou_delta:+.3f} |
| Matched rallies | {base_seg['matched']}/{base_seg['total_gt']} | {v2_seg['matched']}/{v2_seg['total_gt']} | — |
| Avg start err | {base_seg['avg_start_err_frames']}f | {v2_seg['avg_start_err_frames']}f | — |
| Avg end err | {base_seg['avg_end_err_frames']}f | {v2_seg['avg_end_err_frames']}f | — |

## Promotion criteria
- Frame F1 >= 0.70: {'yes' if v2_fm['f1'] >= 0.70 else 'no'}
- Avg IoU >= 0.65: {'yes' if v2_seg['avg_iou'] >= 0.65 else 'no'}
"""
    with open(results_dir / "summary.md", "w") as f:
        f.write(summary)
    print(f"\n  Saved: {results_dir / f'{video}_comparison.json'}")
    print(f"  Saved: {results_dir / 'summary.md'}")
    print(f"\n  Verdict: {verdict}\n")


if __name__ == "__main__":
    main()
