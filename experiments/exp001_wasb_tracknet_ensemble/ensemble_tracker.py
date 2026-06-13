"""
ensemble_tracker.py — Three ensemble strategies combining TrackNetV3 + WASB.

Strategies:
  A (Union):     Either detects → accept; higher confidence wins
  B (Weighted):  Both detect → weighted average of positions by confidence
  C (Fallback):  Use TrackNetV3 by default; fall back to WASB when TN confidence < THRESH

Outputs (in output-dir/):
  ensemble_union.csv
  ensemble_weighted.csv
  ensemble_fallback.csv

Usage:
    conda run -n vjepa2 python ensemble_tracker.py \
        --tracknet ~/vjepa2/prolens/phase2/output/IMG_3525_shuttle_filtered.csv \
        --wasb output/wasb_detections.csv \
        --output-dir output/
"""

import argparse
import csv
import math
from pathlib import Path


FALLBACK_THRESHOLD = 0.5   # TrackNetV3 confidence below this → use WASB fallback


# ─── CSV I/O ─────────────────────────────────────────────────────────────────

def load_tracknet_csv(path: Path) -> dict[int, dict]:
    """Load Phase-2 TrackNetV3 CSV. Handles capital-letter headers."""
    dets = {}
    with open(path) as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames or []
        h = {hdr.lower(): hdr for hdr in headers}
        for row in reader:
            frame_key = h.get("frame", h.get("frame_idx", "frame"))
            vis_key   = h.get("visibility", h.get("visible", "visibility"))
            x_key     = h.get("x", "x")
            y_key     = h.get("y", "y")
            conf_key  = h.get("confidence", h.get("conf", None))

            frame_idx = int(float(row[frame_key]))
            visible   = bool(int(float(row[vis_key]))) if vis_key in row else True
            x         = float(row[x_key])
            y         = float(row[y_key])
            conf      = float(row[conf_key]) if (conf_key and conf_key in row) \
                        else (1.0 if visible else 0.0)

            dets[frame_idx] = {
                "x": x, "y": y, "confidence": conf,
                "visible": visible and x >= 0 and y >= 0,
                "source": "tracknet",
            }
    return dets


def load_wasb_csv(path: Path) -> dict[int, dict]:
    dets = {}
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            frame_idx = int(float(row["frame_idx"]))
            x         = float(row["x"])
            y         = float(row["y"])
            conf      = float(row["confidence"])
            visible   = bool(int(row["visible"])) and x >= 0 and y >= 0
            dets[frame_idx] = {
                "x": x, "y": y, "confidence": conf,
                "visible": visible, "source": "wasb",
            }
    return dets


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["frame_idx", "x", "y", "confidence", "visible", "source"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# ─── Strategy A: Union ───────────────────────────────────────────────────────

def strategy_union(tracknet: dict[int, dict], wasb: dict[int, dict]) -> list[dict]:
    """
    Accept detection if either model detects.
    When both detect, prefer the one with higher confidence.
    Source field: 'tracknet', 'wasb', or 'both_tn' / 'both_wb'.
    """
    frames = sorted(set(tracknet) | set(wasb))
    rows = []
    for f in frames:
        t = tracknet.get(f, {"visible": False, "x": -1, "y": -1, "confidence": 0, "source": "tracknet"})
        w = wasb.get(f,     {"visible": False, "x": -1, "y": -1, "confidence": 0, "source": "wasb"})
        tv = t["visible"]
        wv = w["visible"]

        if tv and wv:
            # Both detect — pick higher confidence
            if t["confidence"] >= w["confidence"]:
                x, y, conf, src = t["x"], t["y"], t["confidence"], "both_tn"
            else:
                x, y, conf, src = w["x"], w["y"], w["confidence"], "both_wb"
            visible = 1
        elif tv:
            x, y, conf, src, visible = t["x"], t["y"], t["confidence"], "tracknet", 1
        elif wv:
            x, y, conf, src, visible = w["x"], w["y"], w["confidence"], "wasb", 1
        else:
            x, y, conf, src, visible = -1.0, -1.0, 0.0, "neither", 0

        rows.append({"frame_idx": f, "x": round(x, 2), "y": round(y, 2),
                     "confidence": round(conf, 4), "visible": visible, "source": src})
    return rows


# ─── Strategy B: Weighted Average ────────────────────────────────────────────

def strategy_weighted(tracknet: dict[int, dict], wasb: dict[int, dict],
                      tn_weight: float = 1.0, wb_weight: float = 1.0) -> list[dict]:
    """
    When both detect: weighted average of (x, y) using conf * model_weight.
    When only one detects: use it directly.
    tn_weight / wb_weight can be set from --tn-weight / --wb-weight CLI args
    to favour the better-performing model based on compare_detections results.
    """
    frames = sorted(set(tracknet) | set(wasb))
    rows = []
    for f in frames:
        t = tracknet.get(f, {"visible": False, "x": -1, "y": -1, "confidence": 0})
        w = wasb.get(f,     {"visible": False, "x": -1, "y": -1, "confidence": 0})
        tv = t["visible"]
        wv = w["visible"]

        if tv and wv:
            wt = t["confidence"] * tn_weight
            ww = w["confidence"] * wb_weight
            total = wt + ww
            if total > 0:
                x = (wt * t["x"] + ww * w["x"]) / total
                y = (wt * t["y"] + ww * w["y"]) / total
                conf = total / (tn_weight + wb_weight)   # normalised average confidence
            else:
                x, y, conf = t["x"], t["y"], 0.0
            src, visible = "weighted", 1
        elif tv:
            x, y, conf, src, visible = t["x"], t["y"], t["confidence"], "tracknet", 1
        elif wv:
            x, y, conf, src, visible = w["x"], w["y"], w["confidence"], "wasb", 1
        else:
            x, y, conf, src, visible = -1.0, -1.0, 0.0, "neither", 0

        rows.append({"frame_idx": f, "x": round(x, 2), "y": round(y, 2),
                     "confidence": round(conf, 4), "visible": visible, "source": src})
    return rows


# ─── Strategy C: TrackNetV3-Primary, WASB-Fallback ───────────────────────────

def strategy_fallback(tracknet: dict[int, dict], wasb: dict[int, dict],
                      threshold: float = FALLBACK_THRESHOLD) -> list[dict]:
    """
    Use TrackNetV3 when conf >= threshold or it's the only detection.
    Fall back to WASB only when TrackNetV3 misses (not visible) OR conf < threshold.
    This preserves TrackNet's sequence coherence while plugging gaps.
    """
    frames = sorted(set(tracknet) | set(wasb))
    rows = []
    for f in frames:
        t = tracknet.get(f, {"visible": False, "x": -1, "y": -1, "confidence": 0})
        w = wasb.get(f,     {"visible": False, "x": -1, "y": -1, "confidence": 0})
        tv = t["visible"]
        wv = w["visible"]

        if tv and t["confidence"] >= threshold:
            # TrackNet primary — confident enough
            x, y, conf, src, visible = t["x"], t["y"], t["confidence"], "tracknet", 1
        elif wv:
            # TrackNet missed or low-conf → use WASB fallback
            x, y, conf, src, visible = w["x"], w["y"], w["confidence"], "wasb_fallback", 1
        elif tv:
            # TrackNet detected but below threshold, WASB also missed — keep TN
            x, y, conf, src, visible = t["x"], t["y"], t["confidence"], "tracknet_lowconf", 1
        else:
            x, y, conf, src, visible = -1.0, -1.0, 0.0, "neither", 0

        rows.append({"frame_idx": f, "x": round(x, 2), "y": round(y, 2),
                     "confidence": round(conf, 4), "visible": visible, "source": src})
    return rows


# ─── Summary helpers ─────────────────────────────────────────────────────────

def detection_rate(rows: list[dict]) -> float:
    if not rows:
        return 0.0
    return sum(1 for r in rows if r["visible"]) / len(rows)


def source_breakdown(rows: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for r in rows:
        if r["visible"]:
            src = r["source"]
            counts[src] = counts.get(src, 0) + 1
    return counts


def print_strategy_summary(name: str, rows: list[dict]) -> None:
    rate = detection_rate(rows)
    bd = source_breakdown(rows)
    print(f"  {name:<25} det_rate={rate:.1%}  sources={bd}")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Ensemble TrackNetV3 + WASB shuttle detections")
    parser.add_argument("--tracknet", required=True, type=Path)
    parser.add_argument("--wasb",     required=True, type=Path)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).parent / "output")
    parser.add_argument("--fallback-threshold", type=float, default=FALLBACK_THRESHOLD,
                        help="Min TrackNet confidence before WASB fallback kicks in (Strategy C)")
    parser.add_argument("--tn-weight", type=float, default=1.0,
                        help="TrackNet model weight for Strategy B")
    parser.add_argument("--wb-weight", type=float, default=1.0,
                        help="WASB model weight for Strategy B")
    args = parser.parse_args()

    if not args.tracknet.exists():
        raise FileNotFoundError(args.tracknet)
    if not args.wasb.exists():
        raise FileNotFoundError(args.wasb)

    print(f"Loading TrackNetV3: {args.tracknet.name}")
    tracknet = load_tracknet_csv(args.tracknet)
    print(f"Loading WASB:       {args.wasb.name}")
    wasb = load_wasb_csv(args.wasb)

    print("\nRunning ensemble strategies...")

    # Strategy A
    union_rows = strategy_union(tracknet, wasb)
    union_path = args.output_dir / "ensemble_union.csv"
    write_csv(union_rows, union_path)

    # Strategy B
    weighted_rows = strategy_weighted(tracknet, wasb, args.tn_weight, args.wb_weight)
    weighted_path = args.output_dir / "ensemble_weighted.csv"
    write_csv(weighted_rows, weighted_path)

    # Strategy C
    fallback_rows = strategy_fallback(tracknet, wasb, args.fallback_threshold)
    fallback_path = args.output_dir / "ensemble_fallback.csv"
    write_csv(fallback_rows, fallback_path)

    # Summary
    tn_only = {f: d for f, d in tracknet.items()}
    wb_only = {f: d for f, d in wasb.items()}
    tn_rate = sum(1 for d in tn_only.values() if d["visible"]) / max(len(tn_only), 1)
    wb_rate = sum(1 for d in wb_only.values() if d["visible"]) / max(len(wb_only), 1)

    print("\n" + "=" * 65)
    print("  Ensemble Results")
    print("=" * 65)
    print(f"  {'TrackNetV3 (baseline)':<25} det_rate={tn_rate:.1%}")
    print(f"  {'WASB (baseline)':<25} det_rate={wb_rate:.1%}")
    print()
    print_strategy_summary("A: Union",             union_rows)
    print_strategy_summary("B: Weighted Avg",      weighted_rows)
    print_strategy_summary(f"C: Fallback (t={args.fallback_threshold})", fallback_rows)
    print("=" * 65)
    print(f"\nOutputs:")
    print(f"  {union_path}")
    print(f"  {weighted_path}")
    print(f"  {fallback_path}")


if __name__ == "__main__":
    main()
