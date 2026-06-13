"""
apply_court_filter.py — Apply Phase 2's court sideline X-bounds + player proximity
filter to any shuttle detection CSV.

Replicates ShuttleDetector._is_in_court_x_bounds (15% margin trapezoid interpolation)
and ShuttleDetector._filter_player_proximity (30px bbox expansion) exactly.

Usage:
    conda run -n vjepa2 python apply_court_filter.py \
        --input  output/wasb_detections.csv \
        --court  ~/vjepa2/prolens/phase0/court_config.json \
        --tracks ~/vjepa2/prolens/phase1/output/IMG_3525_tracks_players.json \
        --output output/wasb_detections_filtered.csv
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


# ─── Court sideline X-bounds filter ─────────────────────────────────────────
# Exact copy of ShuttleDetector logic (shuttle_detector.py lines 96–139)

def build_court_lines(court_config_path: Path):
    with open(court_config_path) as f:
        cc = json.load(f)

    H_c2p = np.array(cc["homography_court_to_pixel"], dtype=np.float64)
    dims   = cc["court_dimensions"]
    w      = dims["width_doubles"]
    l      = dims["length"]

    corners_court = np.array([[0, 0], [w, 0], [w, l], [0, l]], dtype=np.float64)
    pts_h = np.column_stack([corners_court, np.ones(4)])
    proj  = (H_c2p @ pts_h.T).T
    poly  = (proj[:, :2] / proj[:, 2:3]).astype(np.float32)
    # Order: [near-left, near-right, far-right, far-left]

    left_line  = (poly[0], poly[3])   # near-left  → far-left
    right_line = (poly[1], poly[2])   # near-right → far-right

    print(f"  Court polygon (px):")
    print(f"    near-left={poly[0].astype(int).tolist()}  near-right={poly[1].astype(int).tolist()}")
    print(f"    far-right={poly[2].astype(int).tolist()}  far-left={poly[3].astype(int).tolist()}")
    print(f"  Left sideline:  {poly[0].astype(int).tolist()} → {poly[3].astype(int).tolist()}")
    print(f"  Right sideline: {poly[1].astype(int).tolist()} → {poly[2].astype(int).tolist()}")

    return left_line, right_line


def _interpolate_x_at_y(line_start, line_end, y: float) -> float:
    """Interpolate X along a sideline at a given Y pixel. Clamped to segment."""
    y1, y2 = float(line_start[1]), float(line_end[1])
    x1, x2 = float(line_start[0]), float(line_end[0])
    if abs(y2 - y1) < 1e-6:
        return (x1 + x2) / 2.0
    t = (y - y1) / (y2 - y1)
    t = max(0.0, min(1.0, t))
    return x1 + t * (x2 - x1)


def is_in_court_x_bounds(x: float, y: float, left_line, right_line,
                          x_margin_ratio: float = 0.15) -> bool:
    x_left  = _interpolate_x_at_y(left_line[0],  left_line[1],  y)
    x_right = _interpolate_x_at_y(right_line[0], right_line[1], y)
    if x_left > x_right:
        x_left, x_right = x_right, x_left
    margin = (x_right - x_left) * x_margin_ratio
    return (x_left - margin) <= x <= (x_right + margin)


# ─── Player proximity filter ─────────────────────────────────────────────────
# Exact copy of ShuttleDetector._filter_player_proximity (margin=30px)

def load_player_bboxes(tracks_path: Path) -> dict[int, list]:
    """Returns {frame_idx: [(x1,y1,x2,y2), ...]} for near/far players."""
    with open(tracks_path) as f:
        data = json.load(f)
    bboxes: dict[int, list] = {}
    for frame in data["frames"]:
        fidx = frame["frame_idx"]
        bboxes[fidx] = []
        for p in frame.get("players", []):
            if p["role"] in ("near", "far"):
                bboxes[fidx].append(p["bbox"])
    return bboxes


def is_near_player(x: float, y: float, bboxes: list, margin: float = 30.0) -> bool:
    for bbox in bboxes:
        x1, y1, x2, y2 = bbox
        if (x1 - margin) <= x <= (x2 + margin) and (y1 - margin) <= y <= (y2 + margin):
            return True
    return False


# ─── CSV loading ─────────────────────────────────────────────────────────────

def load_csv(path: Path) -> tuple[list[str], list[dict]]:
    """Load any shuttle CSV. Returns (fieldnames, rows)."""
    with open(path) as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    return fieldnames, rows


def get_xy_visible(row: dict, fieldnames: list[str]) -> tuple[float, float, bool]:
    """Extract x, y, visible from a row regardless of column name casing."""
    h = {k.lower(): k for k in fieldnames}
    x_key   = h.get("x", "x")
    y_key   = h.get("y", "y")
    vis_key = h.get("visibility", h.get("visible", "visibility"))
    x = float(row[x_key])
    y = float(row[y_key])
    vis = bool(int(float(row[vis_key]))) if vis_key in row else True
    return x, y, vis and x >= 0 and y >= 0


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Apply Phase 2 court X-bounds + player proximity filter to shuttle CSV"
    )
    parser.add_argument("--input",  required=True, type=Path, help="Input CSV")
    parser.add_argument("--court",  required=True, type=Path, help="court_config.json")
    parser.add_argument("--tracks", default=None,  type=Path,
                        help="*_tracks_players.json for player proximity filter (optional)")
    parser.add_argument("--output", required=True, type=Path, help="Filtered output CSV")
    parser.add_argument("--x-margin", type=float, default=0.15,
                        help="Sideline margin ratio (default: 0.15 = 15%%)")
    parser.add_argument("--player-margin", type=float, default=30.0,
                        help="Player bbox expansion in pixels (default: 30)")
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(args.input)
    if not args.court.exists():
        raise FileNotFoundError(args.court)

    print(f"\nBuilding court lines from: {args.court.name}")
    left_line, right_line = build_court_lines(args.court)

    player_bboxes = None
    if args.tracks and args.tracks.exists():
        print(f"Loading player bboxes from: {args.tracks.name}")
        player_bboxes = load_player_bboxes(args.tracks)
        print(f"  {len(player_bboxes)} frames with player bbox data")
    elif args.tracks:
        print(f"  WARNING: tracks file not found: {args.tracks} — skipping proximity filter")

    print(f"\nLoading: {args.input.name}")
    fieldnames, rows = load_csv(args.input)
    print(f"  {len(rows)} rows")

    # Determine which rows are visible
    n_visible_in  = sum(1 for r in rows if get_xy_visible(r, fieldnames)[2])

    filtered_rows = []
    n_rejected_xbounds   = 0
    n_rejected_proximity = 0

    for row in rows:
        x, y, vis = get_xy_visible(row, fieldnames)

        if not vis:
            # Already invisible — pass through unchanged
            filtered_rows.append(row)
            continue

        # Stage 1: X-bounds filter
        if not is_in_court_x_bounds(x, y, left_line, right_line, args.x_margin):
            # Zero out position, mark invisible
            filtered_row = dict(row)
            _zero_out(filtered_row, fieldnames)
            filtered_rows.append(filtered_row)
            n_rejected_xbounds += 1
            continue

        # Stage 2: Player proximity filter
        if player_bboxes is not None:
            bboxes = player_bboxes.get(_get_frame_idx(row, fieldnames), [])
            if is_near_player(x, y, bboxes, args.player_margin):
                filtered_row = dict(row)
                _zero_out(filtered_row, fieldnames)
                filtered_rows.append(filtered_row)
                n_rejected_proximity += 1
                continue

        filtered_rows.append(row)

    n_visible_out = sum(1 for r in filtered_rows if get_xy_visible(r, fieldnames)[2])

    # Write output
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(filtered_rows)

    print(f"\nFilter results:")
    print(f"  Input visible:          {n_visible_in:>6,}")
    print(f"  Rejected by X-bounds:   {n_rejected_xbounds:>6,}  "
          f"({n_rejected_xbounds/max(n_visible_in,1):.1%} of visible)")
    print(f"  Rejected by proximity:  {n_rejected_proximity:>6,}  "
          f"({n_rejected_proximity/max(n_visible_in,1):.1%} of visible)")
    print(f"  Output visible:         {n_visible_out:>6,}  "
          f"({n_visible_out/max(len(rows),1):.1%} detection rate)")
    print(f"\nSaved: {args.output}")


def _zero_out(row: dict, fieldnames: list[str]) -> None:
    """Mark a detection as invisible in-place."""
    h = {k.lower(): k for k in fieldnames}
    vis_key = h.get("visibility", h.get("visible", "visibility"))
    x_key   = h.get("x", "x")
    y_key   = h.get("y", "y")
    if vis_key in row: row[vis_key] = "0"
    if x_key   in row: row[x_key]   = "-1"
    if y_key   in row: row[y_key]   = "-1"
    if "confidence" in row: row["confidence"] = "0"


def _get_frame_idx(row: dict, fieldnames: list[str]) -> int:
    h = {k.lower(): k for k in fieldnames}
    key = h.get("frame", h.get("frame_idx", "frame"))
    return int(float(row[key]))


if __name__ == "__main__":
    main()
