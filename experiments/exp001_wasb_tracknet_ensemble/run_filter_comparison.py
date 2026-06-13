"""
run_filter_comparison.py — Apply three court filtering approaches to both
unfiltered shuttle detection CSVs and print a unified summary table.

Filters:
  1. Polygon      — cv2.pointPolygonTest on 15%-expanded court polygon
  2. Proximity    — relative distance to nearest player bbox center
  3. Poly+Prox    — must pass both

Baseline (already available):
  Unfiltered       — raw CSVs as-is
  Trapezoid        — Phase 2's X-bounds sideline interpolation (pre-computed)

For each filter × model pair: writes CSV, computes stats, prints table row.
"""

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

EXP_DIR = Path(__file__).parent.resolve()
OUT_DIR  = EXP_DIR / "output"

# ─── Defaults ────────────────────────────────────────────────────────────────

DEFAULT_WASB       = EXP_DIR / "output" / "wasb_detections.csv"
DEFAULT_TRACKNET   = Path("~/vjepa2/prolens/phase2/output/IMG_3525_shuttle_filtered.csv").expanduser()
DEFAULT_COURT      = Path("~/vjepa2/prolens/phase0/court_config.json").expanduser()
DEFAULT_TRACKS     = Path("~/vjepa2/prolens/phase1/output/IMG_3525_tracks_players.json").expanduser()
TRAPEZOID_WASB     = EXP_DIR / "output" / "wasb_detections_xfiltered.csv"

# Proximity filter constants
P2P_RATIO   = 0.75   # keep if dist_to_nearest_player < p2p_dist * 0.75
ONE_PLAYER_MAX_DIST = 400.0  # px, when only one player visible


# ─── CSV helpers ─────────────────────────────────────────────────────────────

def load_detections(path: Path) -> tuple[list[str], dict[int, dict]]:
    """Returns (fieldnames, {frame_idx: {x,y,visible,confidence,...}})"""
    with open(path) as f:
        reader  = csv.DictReader(f)
        fields  = list(reader.fieldnames or [])
        fl      = {k.lower(): k for k in fields}
        rows    = list(reader)

    frame_key = fl.get("frame", fl.get("frame_idx", fields[0]))
    x_key     = fl.get("x", "x")
    y_key     = fl.get("y", "y")
    vis_key   = fl.get("visibility", fl.get("visible", "visibility"))
    conf_key  = fl.get("confidence", fl.get("conf", None))

    dets = {}
    for row in rows:
        fi   = int(float(row[frame_key]))
        x    = float(row[x_key])
        y    = float(row[y_key])
        vis  = bool(int(float(row[vis_key]))) if vis_key in row else True
        conf = float(row[conf_key]) if (conf_key and conf_key in row) else (1.0 if vis else 0.0)
        dets[fi] = {"x": x, "y": y, "visible": vis and x >= 0 and y >= 0,
                    "confidence": conf, "_row": row}
    return fields, dets


def write_filtered(path: Path, fields: list[str], dets: dict[int, dict],
                   keep: dict[int, bool]) -> None:
    """Write CSV, zeroing out rejected detections."""
    fl = {k.lower(): k for k in fields}
    vis_key  = fl.get("visibility", fl.get("visible", fields[1]))
    x_key    = fl.get("x", "x")
    y_key    = fl.get("y", "y")
    conf_key = fl.get("confidence", fl.get("conf", None))

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for fi in sorted(dets):
            row = dict(dets[fi]["_row"])
            if not keep.get(fi, False):
                row[vis_key] = "0"
                row[x_key]   = "-1"  if "frame_idx" in fl else "0"
                row[y_key]   = "-1"  if "frame_idx" in fl else "0"
                if conf_key and conf_key in row:
                    row[conf_key] = "0"
            writer.writerow(row)


# ─── Court polygon helpers ───────────────────────────────────────────────────

def build_court_polygon(court_path: Path) -> np.ndarray:
    """
    Returns polygon as float32 array of shape (4,2) in pixel coords.
    Order: near-left, near-right, far-right, far-left  (from homography corner order).
    """
    with open(court_path) as f:
        cc = json.load(f)
    H   = np.array(cc["homography_court_to_pixel"], dtype=np.float64)
    w   = cc["court_dimensions"]["width_doubles"]
    l   = cc["court_dimensions"]["length"]

    corners = np.array([[0, 0], [w, 0], [w, l], [0, l]], dtype=np.float64)
    pts_h   = np.column_stack([corners, np.ones(4)])
    proj    = (H @ pts_h.T).T
    poly    = (proj[:, :2] / proj[:, 2:3]).astype(np.float32)
    return poly   # [near-left, near-right, far-right, far-left]


def expand_polygon(poly: np.ndarray, ratio: float = 0.15) -> np.ndarray:
    """Scale polygon outward from its centroid by (1 + ratio)."""
    centroid = poly.mean(axis=0)
    return centroid + (poly - centroid) * (1.0 + ratio)


def poly_for_cv2(poly: np.ndarray) -> np.ndarray:
    """Reshape polygon to (N,1,2) int32 for cv2 functions."""
    return poly.reshape(-1, 1, 2).astype(np.int32)


def point_in_polygon(x: float, y: float, cv2_poly: np.ndarray) -> bool:
    """True if (x,y) is inside or on the boundary of cv2_poly."""
    return cv2.pointPolygonTest(cv2_poly, (float(x), float(y)), measureDist=False) >= 0


# ─── Player proximity helpers ────────────────────────────────────────────────

def load_player_centers(tracks_path: Path) -> dict[int, dict]:
    """
    Returns {frame_idx: {"near": (cx,cy) or None, "far": (cx,cy) or None}}
    Centers are computed as midpoint of bbox.
    """
    with open(tracks_path) as f:
        data = json.load(f)

    centers = {}
    for frame in data["frames"]:
        fi   = frame["frame_idx"]
        info = {"near": None, "far": None}
        for p in frame.get("players", []):
            if p["role"] in ("near", "far"):
                x1, y1, x2, y2 = p["bbox"]
                cx = (x1 + x2) / 2.0
                cy = (y1 + y2) / 2.0
                info[p["role"]] = (cx, cy)
        centers[fi] = info
    return centers


def dist2d(a: tuple, b: tuple) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def proximity_keep(x: float, y: float, near: tuple | None, far: tuple | None) -> bool:
    """
    Returns True if the shuttle at (x,y) is plausibly near a player
    (i.e. it could be in play between them).
    """
    pt = (x, y)
    if near is not None and far is not None:
        p2p = dist2d(near, far)
        d_near = dist2d(pt, near)
        d_far  = dist2d(pt, far)
        return min(d_near, d_far) < p2p * P2P_RATIO
    elif near is not None:
        return dist2d(pt, near) < ONE_PLAYER_MAX_DIST
    elif far is not None:
        return dist2d(pt, far) < ONE_PLAYER_MAX_DIST
    else:
        # No player data for this frame — can't determine, keep
        return True


# ─── Apply filters ───────────────────────────────────────────────────────────

def apply_filter(dets: dict[int, dict],
                 cv2_poly: np.ndarray | None,
                 player_centers: dict[int, dict] | None) -> dict[int, bool]:
    """
    Returns {frame_idx: keep_bool}.
    poly=None → skip polygon test.
    player_centers=None → skip proximity test.
    """
    keep = {}
    for fi, det in dets.items():
        if not det["visible"]:
            keep[fi] = False
            continue
        x, y = det["x"], det["y"]

        # Stage 1: polygon
        if cv2_poly is not None:
            if not point_in_polygon(x, y, cv2_poly):
                keep[fi] = False
                continue

        # Stage 2: proximity
        if player_centers is not None:
            info  = player_centers.get(fi, {"near": None, "far": None})
            near  = info.get("near")
            far   = info.get("far")
            if not proximity_keep(x, y, near, far):
                keep[fi] = False
                continue

        keep[fi] = True
    return keep


# ─── Stats ───────────────────────────────────────────────────────────────────

def detection_stats(dets: dict[int, dict], keep: dict[int, bool]) -> dict:
    """Compute per-model stats after applying keep mask."""
    n       = len(dets)
    frames  = sorted(dets)
    det_ct  = sum(1 for fi in frames if keep.get(fi, False))
    rate    = det_ct / n if n else 0.0

    # Gap lengths
    visible_flags = [keep.get(fi, False) for fi in frames]
    gaps = []
    run  = 0
    for v in visible_flags:
        if not v:
            run += 1
        else:
            if run > 0:
                gaps.append(run)
            run = 0
    if run > 0:
        gaps.append(run)
    max_gap = max(gaps) if gaps else 0

    return {"detected": det_ct, "rate": rate, "max_gap": max_gap, "n": n}


def ensemble_stats(tn_dets: dict, tn_keep: dict, wb_dets: dict, wb_keep: dict) -> dict:
    """Union ensemble: detect if either model detects."""
    frames  = sorted(set(tn_dets) | set(wb_dets))
    n       = len(frames)

    visible_flags = [
        tn_keep.get(fi, False) or wb_keep.get(fi, False)
        for fi in frames
    ]
    det_ct = sum(visible_flags)

    gaps, run = [], 0
    for v in visible_flags:
        if not v:
            run += 1
        else:
            if run > 0:
                gaps.append(run)
            run = 0
    if run > 0:
        gaps.append(run)
    max_gap = max(gaps) if gaps else 0

    only_tn = sum(1 for fi in frames if tn_keep.get(fi, False) and not wb_keep.get(fi, False))
    only_wb = sum(1 for fi in frames if wb_keep.get(fi, False) and not tn_keep.get(fi, False))

    return {"detected": det_ct, "rate": det_ct / n if n else 0, "max_gap": max_gap,
            "only_tn": only_tn, "only_wb": only_wb, "n": n}


def keep_from_dets(dets: dict[int, dict]) -> dict[int, bool]:
    """Build keep dict from dets (i.e., no additional filter — use existing visible flag)."""
    return {fi: det["visible"] for fi, det in dets.items()}


# ─── Load trapezoid-filtered WASB if available ───────────────────────────────

def load_trapezoid_wasb(path: Path, tn_fields, tn_dets) -> tuple[dict, dict]:
    """Load pre-computed trapezoid-filtered WASB CSV and build keep dict."""
    if not path.exists():
        print(f"  WARNING: trapezoid WASB CSV not found: {path}")
        return tn_dets, {}
    fields, dets = load_detections(path)
    keep = keep_from_dets(dets)
    return dets, keep


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wasb",     type=Path, default=DEFAULT_WASB)
    parser.add_argument("--tracknet", type=Path, default=DEFAULT_TRACKNET)
    parser.add_argument("--court",    type=Path, default=DEFAULT_COURT)
    parser.add_argument("--tracks",   type=Path, default=DEFAULT_TRACKS)
    parser.add_argument("--poly-expansion", type=float, default=0.15,
                        help="Polygon expansion ratio (default 0.15 = 15%%)")
    args = parser.parse_args()

    for p in [args.wasb, args.tracknet, args.court, args.tracks]:
        if not p.exists():
            sys.exit(f"ERROR: not found: {p}")

    # ── Load raw inputs ───────────────────────────────────────────────────
    print("Loading CSVs...")
    tn_fields, tn_dets = load_detections(args.tracknet)
    wb_fields, wb_dets = load_detections(args.wasb)
    n = len(tn_dets)
    print(f"  TrackNet: {n} frames, {sum(d['visible'] for d in tn_dets.values())} visible")
    print(f"  WASB:     {len(wb_dets)} frames, {sum(d['visible'] for d in wb_dets.values())} visible")

    # ── Build court polygon ───────────────────────────────────────────────
    print("\nBuilding court polygon...")
    raw_poly = build_court_polygon(args.court)
    exp_poly = expand_polygon(raw_poly, args.poly_expansion)
    cv2_poly = poly_for_cv2(exp_poly)
    print(f"  Raw polygon:      {raw_poly.astype(int).tolist()}")
    print(f"  Expanded (+{args.poly_expansion:.0%}): {exp_poly.astype(int).tolist()}")

    # ── Load player centers ───────────────────────────────────────────────
    print("\nLoading player centers...")
    player_centers = load_player_centers(args.tracks)
    frames_with_both = sum(1 for v in player_centers.values()
                           if v["near"] is not None and v["far"] is not None)
    print(f"  {len(player_centers)} frames, {frames_with_both} with both players visible")

    # ── Apply all filter combinations ────────────────────────────────────
    filters = {
        "unfiltered":  (None,     None),
        "polygon":     (cv2_poly, None),
        "proximity":   (None,     player_centers),
        "poly_prox":   (cv2_poly, player_centers),
    }

    # keep dicts: {filter_name: {model: {fi: bool}}}
    keeps = {}
    for fname, (poly, prox) in filters.items():
        keeps[fname] = {
            "tracknet": apply_filter(tn_dets, poly, prox),
            "wasb":     apply_filter(wb_dets, poly, prox),
        }

    # Trapezoid-filtered WASB (pre-computed)
    if TRAPEZOID_WASB.exists():
        _, trap_wb_dets = load_detections(TRAPEZOID_WASB)
        keeps["trapezoid"] = {
            "tracknet": keeps["unfiltered"]["tracknet"],  # TN already filtered
            "wasb":     keep_from_dets(trap_wb_dets),
        }
    else:
        print(f"  WARNING: {TRAPEZOID_WASB} not found — skipping trapezoid row")

    # ── Write filtered CSVs ───────────────────────────────────────────────
    csv_map = {
        ("polygon",   "tracknet"): OUT_DIR / "tracknet_polygon.csv",
        ("polygon",   "wasb"):     OUT_DIR / "wasb_polygon.csv",
        ("proximity", "tracknet"): OUT_DIR / "tracknet_proximity.csv",
        ("proximity", "wasb"):     OUT_DIR / "wasb_proximity.csv",
        ("poly_prox", "tracknet"): OUT_DIR / "tracknet_poly_prox.csv",
        ("poly_prox", "wasb"):     OUT_DIR / "wasb_poly_prox.csv",
    }

    print("\nWriting filtered CSVs...")
    for (fname, model), out_path in csv_map.items():
        fields = tn_fields if model == "tracknet" else wb_fields
        dets   = tn_dets   if model == "tracknet" else wb_dets
        write_filtered(out_path, fields, dets, keeps[fname][model])
        detected = sum(1 for v in keeps[fname][model].values() if v)
        print(f"  {out_path.name:<35} {detected:>4} detected")

    # ── Compute summary table ─────────────────────────────────────────────
    row_order = ["unfiltered", "trapezoid", "polygon", "proximity", "poly_prox"]
    row_labels = {
        "unfiltered":  "Unfiltered",
        "trapezoid":   "Trapezoid x-bounds",
        "polygon":     "Polygon (cv2)",
        "proximity":   "Player proximity",
        "poly_prox":   "Polygon + Proximity",
    }

    print("\n")
    print("=" * 105)
    print(f"  {'Filter':<22} │  {'── TrackNet ──':^26} │  {'──── WASB ────':^26} │  {'── Ensemble(Union) ──':^26}")
    print(f"  {'':22} │  {'Rate':>6}  {'MaxGap':>7}  {'Only-TN':>7} │  {'Rate':>6}  {'MaxGap':>7}  {'Only-WB':>7} │  {'Rate':>6}  {'MaxGap':>7}  {'TN-uniq':>7}")
    print("  " + "-"*22 + "┼" + "-"*28 + "┼" + "-"*28 + "┼" + "-"*28)

    table_data = {}
    for fname in row_order:
        if fname not in keeps:
            continue
        tn_k = keeps[fname]["tracknet"]
        wb_k = keeps[fname]["wasb"]

        tn_s  = detection_stats(tn_dets, tn_k)
        wb_s  = detection_stats(wb_dets, wb_k)

        # For trapezoid WASB, use trap_wb_dets for ensemble; otherwise wb_dets
        if fname == "trapezoid":
            ens_s = ensemble_stats(tn_dets, tn_k, trap_wb_dets, wb_k)
        else:
            ens_s = ensemble_stats(tn_dets, tn_k, wb_dets, wb_k)

        # only_tn and only_wb from comparison
        only_tn = sum(1 for fi in sorted(tn_dets)
                      if tn_k.get(fi, False) and not wb_k.get(fi, False))
        only_wb = sum(1 for fi in sorted(wb_dets)
                      if wb_k.get(fi, False) and not tn_k.get(fi, False))

        table_data[fname] = {
            "tn_rate": tn_s["rate"], "tn_maxgap": tn_s["max_gap"],
            "tn_only": only_tn,
            "wb_rate": wb_s["rate"], "wb_maxgap": wb_s["max_gap"],
            "wb_only": only_wb,
            "ens_rate": ens_s["rate"], "ens_maxgap": ens_s["max_gap"],
            "ens_only_tn": ens_s["only_tn"],
        }

        label = row_labels[fname]
        print(f"  {label:<22} │"
              f"  {tn_s['rate']:>5.1%}  {tn_s['max_gap']:>7}  {only_tn:>7} │"
              f"  {wb_s['rate']:>5.1%}  {wb_s['max_gap']:>7}  {only_wb:>7} │"
              f"  {ens_s['rate']:>5.1%}  {ens_s['max_gap']:>7}  {ens_s['only_tn']:>7}")

    print("=" * 105)
    print(f"\n  Columns: Rate = detection rate | MaxGap = longest consecutive-miss run (frames)")
    print(f"           Only-TN/WB = frames where only that model detects (after filter)")
    print(f"           Ensemble = Union strategy (either detects = accept)")

    # ── Detailed rejection breakdown ─────────────────────────────────────
    print("\n\nRejection breakdown (vs unfiltered):")
    print(f"  {'Filter':<22} │  {'── TrackNet ──':^22} │  {'──── WASB ────':^22}")
    print(f"  {'':22} │  {'In':>5}  {'Out':>5}  {'Rej%':>6} │  {'In':>5}  {'Out':>5}  {'Rej%':>6}")
    print("  " + "-"*22 + "┼" + "-"*24 + "┼" + "-"*24)

    tn_in = sum(1 for d in tn_dets.values() if d["visible"])
    wb_in = sum(1 for d in wb_dets.values() if d["visible"])

    for fname in row_order:
        if fname not in keeps:
            continue
        tn_out = sum(1 for v in keeps[fname]["tracknet"].values() if v)
        wb_out_dets = trap_wb_dets if fname == "trapezoid" else wb_dets
        wb_out = sum(1 for fi, v in keeps[fname]["wasb"].items() if v)

        tn_rej_pct = (tn_in - tn_out) / tn_in * 100 if tn_in else 0
        wb_rej_pct = (wb_in - wb_out) / wb_in * 100 if wb_in else 0
        label = row_labels[fname]
        print(f"  {label:<22} │  {tn_in:>5}  {tn_out:>5}  {tn_rej_pct:>5.1f}% │  "
              f"{wb_in:>5}  {wb_out:>5}  {wb_rej_pct:>5.1f}%")

    print()

    # ── Inter-filter agreement ────────────────────────────────────────────
    print("\nPosition agreement when both models detect (by filter):")
    print(f"  {'Filter':<22} │  {'Both':>5}  {'Mean(px)':>9}  {'<10px':>6}  {'<5px':>5}")
    print("  " + "-"*22 + "┼" + "-"*38)

    for fname in row_order:
        if fname not in keeps:
            continue
        tn_k = keeps[fname]["tracknet"]
        wb_k = keeps[fname]["wasb"]
        wb_d = trap_wb_dets if fname == "trapezoid" else wb_dets

        dists = []
        for fi in sorted(tn_dets):
            if tn_k.get(fi, False) and wb_k.get(fi, False):
                xt, yt = tn_dets[fi]["x"], tn_dets[fi]["y"]
                xw, yw = wb_d[fi]["x"],   wb_d[fi]["y"]
                dists.append(math.sqrt((xt - xw)**2 + (yt - yw)**2))

        if dists:
            mean_d  = sum(dists) / len(dists)
            lt10    = sum(1 for d in dists if d < 10)  / len(dists) * 100
            lt5     = sum(1 for d in dists if d < 5)   / len(dists) * 100
        else:
            mean_d = lt10 = lt5 = 0.0

        label = row_labels[fname]
        print(f"  {label:<22} │  {len(dists):>5}  {mean_d:>9.1f}  {lt10:>5.1f}%  {lt5:>4.1f}%")

    print()


if __name__ == "__main__":
    main()
