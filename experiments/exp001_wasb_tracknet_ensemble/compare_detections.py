"""
compare_detections.py — Frame-by-frame comparison of TrackNetV3 vs WASB detections.

Outputs comparison_stats.json with:
  - Per-model detection rates
  - Agreement rate (both detect within 10px)
  - Gap analysis (consecutive-miss run lengths)
  - Trajectory smoothness (mean frame-to-frame delta)
  - Per-frame category breakdown

Usage:
    conda run -n vjepa2 python compare_detections.py \
        --tracknet ~/vjepa2/prolens/phase2/output/IMG_3525_shuttle_filtered.csv \
        --wasb output/wasb_detections.csv \
        --output output/comparison_stats.json
"""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


# ─── CSV loading ─────────────────────────────────────────────────────────────

def load_tracknet_csv(path: Path) -> dict[int, dict]:
    """
    Load TrackNetV3 CSV. Phase 2 outputs columns:
        Frame, Visibility, X, Y  (capital letters, Visibility=1 means detected)
    Falls back to lower-case variants.
    """
    detections = {}
    with open(path) as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames or []
        # Normalise header casing
        h = {h.lower(): h for h in headers}

        for row in reader:
            frame_key = h.get("frame", h.get("frame_idx", "frame"))
            vis_key   = h.get("visibility", h.get("visible", "visibility"))
            x_key     = h.get("x", "x")
            y_key     = h.get("y", "y")

            frame_idx = int(float(row[frame_key]))
            visible   = int(float(row[vis_key])) if vis_key in row else 1
            x         = float(row[x_key]) if x_key in row else -1.0
            y         = float(row[y_key]) if y_key in row else -1.0

            # Some TrackNet CSVs have confidence, some don't
            conf_key  = h.get("confidence", h.get("conf", None))
            conf      = float(row[conf_key]) if (conf_key and conf_key in row) else (1.0 if visible else 0.0)

            detections[frame_idx] = {
                "x": x, "y": y, "confidence": conf,
                "visible": visible and x >= 0 and y >= 0,
            }
    return detections


def load_wasb_csv(path: Path) -> dict[int, dict]:
    """Load WASB CSV (frame_idx, x, y, confidence, visible)."""
    detections = {}
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            frame_idx = int(float(row["frame_idx"]))
            x         = float(row["x"])
            y         = float(row["y"])
            conf      = float(row["confidence"])
            visible   = bool(int(row["visible"])) and x >= 0 and y >= 0
            detections[frame_idx] = {"x": x, "y": y, "confidence": conf, "visible": visible}
    return detections


# ─── Metrics helpers ─────────────────────────────────────────────────────────

def pixel_dist(a: dict, b: dict) -> float:
    return math.sqrt((a["x"] - b["x"]) ** 2 + (a["y"] - b["y"]) ** 2)


def gap_lengths(visible_flags: list[bool]) -> list[int]:
    """Return list of consecutive-False run lengths."""
    gaps = []
    run = 0
    for v in visible_flags:
        if not v:
            run += 1
        else:
            if run > 0:
                gaps.append(run)
            run = 0
    if run > 0:
        gaps.append(run)
    return gaps


def trajectory_smoothness(detections: dict[int, dict]) -> float:
    """Mean frame-to-frame Euclidean delta between consecutive detected frames."""
    frames = sorted(k for k, v in detections.items() if v["visible"])
    if len(frames) < 2:
        return 0.0
    deltas = []
    for i in range(1, len(frames)):
        if frames[i] - frames[i - 1] == 1:  # only consecutive frames
            deltas.append(pixel_dist(detections[frames[i]], detections[frames[i - 1]]))
    return sum(deltas) / len(deltas) if deltas else 0.0


def gap_stats(gaps: list[int]) -> dict:
    if not gaps:
        return {"count": 0, "mean": 0.0, "max": 0, "median": 0.0,
                "pct_gt5": 0.0, "pct_gt15": 0.0, "pct_gt30": 0.0}
    gaps_sorted = sorted(gaps)
    n = len(gaps)
    return {
        "count":     n,
        "mean":      round(sum(gaps) / n, 2),
        "max":       max(gaps),
        "median":    float(gaps_sorted[n // 2]),
        "pct_gt5":   round(sum(1 for g in gaps if g > 5)  / n * 100, 1),
        "pct_gt15":  round(sum(1 for g in gaps if g > 15) / n * 100, 1),
        "pct_gt30":  round(sum(1 for g in gaps if g > 30) / n * 100, 1),
    }


# ─── Main comparison ─────────────────────────────────────────────────────────

def compare(tracknet: dict[int, dict], wasb: dict[int, dict],
            agreement_px: float = 10.0) -> dict:
    all_frames = sorted(set(tracknet) | set(wasb))
    n = len(all_frames)

    categories = defaultdict(int)  # both, only_tracknet, only_wasb, neither
    agreement_dists = []           # pixel dist when both detect

    tn_visible = []
    wb_visible = []

    for f in all_frames:
        t = tracknet.get(f, {"visible": False, "x": -1, "y": -1, "confidence": 0})
        w = wasb.get(f,     {"visible": False, "x": -1, "y": -1, "confidence": 0})

        tv = bool(t["visible"])
        wv = bool(w["visible"])
        tn_visible.append(tv)
        wb_visible.append(wv)

        if tv and wv:
            categories["both"] += 1
            d = pixel_dist(t, w)
            agreement_dists.append(d)
        elif tv:
            categories["only_tracknet"] += 1
        elif wv:
            categories["only_wasb"] += 1
        else:
            categories["neither"] += 1

    # Agreement = both detect AND within threshold
    agreed = sum(1 for d in agreement_dists if d <= agreement_px)
    both_count = categories["both"]

    tn_det = sum(tn_visible)
    wb_det = sum(wb_visible)

    # Position error distribution when both detect
    if agreement_dists:
        ad_sorted = sorted(agreement_dists)
        pos_err = {
            "mean_px":   round(sum(agreement_dists) / len(agreement_dists), 2),
            "median_px": round(ad_sorted[len(ad_sorted) // 2], 2),
            "max_px":    round(max(agreement_dists), 2),
            "pct_within_5px":  round(sum(1 for d in agreement_dists if d <= 5)  / len(agreement_dists) * 100, 1),
            "pct_within_10px": round(sum(1 for d in agreement_dists if d <= 10) / len(agreement_dists) * 100, 1),
            "pct_within_20px": round(sum(1 for d in agreement_dists if d <= 20) / len(agreement_dists) * 100, 1),
        }
    else:
        pos_err = {}

    tn_gaps = gap_lengths(tn_visible)
    wb_gaps = gap_lengths(wb_visible)

    tn_smooth = trajectory_smoothness(tracknet)
    wb_smooth = trajectory_smoothness(wasb)

    return {
        "total_frames": n,
        "tracknet": {
            "detected_frames":  tn_det,
            "detection_rate":   round(tn_det / n, 4) if n else 0,
            "gap_stats":        gap_stats(tn_gaps),
            "trajectory_smoothness_px": round(tn_smooth, 2),
        },
        "wasb": {
            "detected_frames":  wb_det,
            "detection_rate":   round(wb_det / n, 4) if n else 0,
            "gap_stats":        gap_stats(wb_gaps),
            "trajectory_smoothness_px": round(wb_smooth, 2),
        },
        "comparison": {
            "both_frames":              both_count,
            "only_tracknet_frames":     categories["only_tracknet"],
            "only_wasb_frames":         categories["only_wasb"],
            "neither_frames":           categories["neither"],
            "both_rate":                round(both_count / n, 4) if n else 0,
            "only_tracknet_rate":       round(categories["only_tracknet"] / n, 4) if n else 0,
            "only_wasb_rate":           round(categories["only_wasb"] / n, 4) if n else 0,
            "neither_rate":             round(categories["neither"] / n, 4) if n else 0,
            f"agreement_within_{int(agreement_px)}px": round(agreed / both_count, 4) if both_count else 0,
            "position_error_when_both_detect": pos_err,
        },
        "wasb_unique_value": {
            "description": "Frames where WASB detects but TrackNet misses — WASB's unique contribution",
            "frame_count": categories["only_wasb"],
            "pct_of_total": round(categories["only_wasb"] / n * 100, 1) if n else 0,
            "pct_of_tracknet_misses": round(
                categories["only_wasb"] / max(categories["only_wasb"] + categories["neither"], 1) * 100, 1
            ),
        },
    }


def print_report(stats: dict) -> None:
    n = stats["total_frames"]
    tn = stats["tracknet"]
    wb = stats["wasb"]
    cmp = stats["comparison"]

    print("\n" + "=" * 60)
    print("  Detection Comparison Report")
    print("=" * 60)
    print(f"  Total frames:  {n:,}")
    print()
    print(f"  {'Model':<20} {'Detected':>9} {'Rate':>7} {'Smooth(px)':>11} {'Gaps':>6} {'MaxGap':>7}")
    print(f"  {'-'*20} {'-'*9} {'-'*7} {'-'*11} {'-'*6} {'-'*7}")
    for label, m in [("TrackNetV3", tn), ("WASB", wb)]:
        gs = m["gap_stats"]
        print(f"  {label:<20} {m['detected_frames']:>9,} {m['detection_rate']:>7.1%} "
              f"{m['trajectory_smoothness_px']:>11.1f} {gs['count']:>6} {gs['max']:>7}")
    print()
    print(f"  Frame categories:")
    print(f"    Both detect:         {cmp['both_frames']:>6,}  ({cmp['both_rate']:.1%})")
    print(f"    Only TrackNetV3:     {cmp['only_tracknet_frames']:>6,}  ({cmp['only_tracknet_rate']:.1%})")
    print(f"    Only WASB:           {cmp['only_wasb_frames']:>6,}  ({cmp['only_wasb_rate']:.1%})")
    print(f"    Neither:             {cmp['neither_frames']:>6,}  ({cmp['neither_rate']:.1%})")
    print()
    uv = stats["wasb_unique_value"]
    print(f"  WASB unique value: recovers {uv['pct_of_tracknet_misses']:.1f}% of TrackNet misses")
    if cmp.get("position_error_when_both_detect"):
        pe = cmp["position_error_when_both_detect"]
        print(f"  Position agreement (when both detect):")
        print(f"    Mean={pe['mean_px']}px  Median={pe['median_px']}px  "
              f"Within10px={pe['pct_within_10px']}%")
    print("=" * 60)


# ─── Entry point ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Compare TrackNetV3 vs WASB shuttle detections")
    parser.add_argument("--tracknet", required=True, type=Path,
                        help="TrackNetV3 CSV (phase2/output/*_shuttle_filtered.csv)")
    parser.add_argument("--wasb", required=True, type=Path,
                        help="WASB CSV (output/wasb_detections.csv)")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).parent / "output" / "comparison_stats.json",
                        help="Output JSON path")
    parser.add_argument("--agreement-px", type=float, default=10.0,
                        help="Pixel distance threshold for 'agreement' (default: 10)")
    args = parser.parse_args()

    if not args.tracknet.exists():
        raise FileNotFoundError(f"TrackNet CSV not found: {args.tracknet}")
    if not args.wasb.exists():
        raise FileNotFoundError(f"WASB CSV not found: {args.wasb}")

    print(f"Loading TrackNetV3: {args.tracknet}")
    tracknet = load_tracknet_csv(args.tracknet)
    print(f"  {len(tracknet)} frames")

    print(f"Loading WASB:       {args.wasb}")
    wasb = load_wasb_csv(args.wasb)
    print(f"  {len(wasb)} frames")

    print("Computing statistics...")
    stats = compare(tracknet, wasb, agreement_px=args.agreement_px)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(stats, f, indent=2)

    print_report(stats)
    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()
