"""
visualize_comparison.py — Overlay TrackNetV3, WASB, and ensemble detections on video.

Color coding:
  TrackNetV3  = green  dot + label
  WASB        = red    dot + label
  Ensemble    = cyan   dot + label (primary overlay)

Per-frame HUD shows detection status and frame index.

Usage:
    conda run -n vjepa2 python visualize_comparison.py \
        --video ~/vjepa2/prolens/IMG_3525.mp4 \
        --tracknet ~/vjepa2/prolens/phase2/output/IMG_3525_shuttle_filtered.csv \
        --wasb output/wasb_detections.csv \
        --ensemble output/ensemble_fallback.csv \
        --output output/comparison_overlay.mp4

    # Or show all three overlaid simultaneously:
    python visualize_comparison.py \
        --video IMG_3525.mp4 \
        --tracknet ... --wasb ... --ensemble ... \
        --show-all \
        --output output/comparison_overlay.mp4
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


# ─── Colour palette (BGR) ────────────────────────────────────────────────────
COLOR_TRACKNET = (0,   220,  0)    # green
COLOR_WASB     = (0,   0,   220)   # red
COLOR_ENSEMBLE = (220, 220,  0)    # cyan
COLOR_NONE     = (100, 100, 100)   # grey (no detection)
DOT_RADIUS     = 8
CROSS_SIZE     = 12


# ─── CSV loading ─────────────────────────────────────────────────────────────

def _load_generic(path: Path, frame_col: str, x_col: str, y_col: str,
                  vis_col: str, conf_col: str | None) -> dict[int, dict]:
    dets = {}
    with open(path) as f:
        reader = csv.DictReader(f)
        headers_lower = {h.lower(): h for h in (reader.fieldnames or [])}
        # Resolve case-insensitive column names
        fc = headers_lower.get(frame_col.lower(), frame_col)
        xc = headers_lower.get(x_col.lower(), x_col)
        yc = headers_lower.get(y_col.lower(), y_col)
        vc = headers_lower.get(vis_col.lower(), vis_col)
        cc = headers_lower.get(conf_col.lower(), conf_col) if conf_col else None

        for row in reader:
            fidx    = int(float(row[fc]))
            x       = float(row[xc])
            y       = float(row[yc])
            visible = bool(int(float(row[vc]))) if vc in row else True
            conf    = float(row[cc]) if (cc and cc in row) else (1.0 if visible else 0.0)
            dets[fidx] = {"x": x, "y": y, "visible": visible and x >= 0 and y >= 0, "confidence": conf}
    return dets


def load_tracknet(path: Path) -> dict[int, dict]:
    return _load_generic(path, "frame", "x", "y", "visibility", "confidence")


def load_wasb(path: Path) -> dict[int, dict]:
    return _load_generic(path, "frame_idx", "x", "y", "visible", "confidence")


def load_ensemble(path: Path) -> dict[int, dict]:
    return _load_generic(path, "frame_idx", "x", "y", "visible", "confidence")


# ─── Drawing helpers ─────────────────────────────────────────────────────────

def draw_dot(frame: np.ndarray, x: float, y: float, color: tuple,
             radius: int = DOT_RADIUS, label: str = "") -> None:
    cx, cy = int(round(x)), int(round(y))
    cv2.circle(frame, (cx, cy), radius, color, -1)
    cv2.circle(frame, (cx, cy), radius + 1, (0, 0, 0), 1)  # thin black border
    if label:
        cv2.putText(frame, label, (cx + radius + 3, cy + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)


def draw_cross(frame: np.ndarray, x: float, y: float, color: tuple,
               size: int = CROSS_SIZE) -> None:
    cx, cy = int(round(x)), int(round(y))
    cv2.line(frame, (cx - size, cy), (cx + size, cy), color, 2, cv2.LINE_AA)
    cv2.line(frame, (cx, cy - size), (cx, cy + size), color, 2, cv2.LINE_AA)


def hud_bar(frame: np.ndarray, tn_vis: bool, wb_vis: bool, ens_vis: bool,
            frame_idx: int, fps: float) -> None:
    """Draw a status HUD in the top-left corner."""
    h, w = frame.shape[:2]
    bar_h = 80
    overlay = frame[:bar_h, :min(w, 480)].copy()
    cv2.rectangle(frame, (0, 0), (min(w, 480), bar_h), (20, 20, 20), -1)
    cv2.addWeighted(frame[:bar_h, :min(w, 480)], 0.4, overlay, 0.6, 0,
                    frame[:bar_h, :min(w, 480)])

    ts = f"F:{frame_idx:05d}  t={frame_idx/max(fps,1):.2f}s"
    cv2.putText(frame, ts, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)

    statuses = [
        ("TN",  tn_vis,  COLOR_TRACKNET),
        ("WASB", wb_vis, COLOR_WASB),
        ("ENS",  ens_vis, COLOR_ENSEMBLE),
    ]
    for i, (lbl, vis, col) in enumerate(statuses):
        icon_col = col if vis else COLOR_NONE
        icon_txt = "●" if vis else "○"
        cv2.putText(frame, f"{icon_txt} {lbl}", (8 + i * 130, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, icon_col, 1, cv2.LINE_AA)

    # Legend bar
    legends = [("TN=green", COLOR_TRACKNET), ("WASB=red", COLOR_WASB), ("ENS=cyan", COLOR_ENSEMBLE)]
    for i, (lbl, col) in enumerate(legends):
        cv2.putText(frame, lbl, (8 + i * 130, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)


# ─── Main render loop ─────────────────────────────────────────────────────────

def render(video_path: Path,
           tracknet: dict[int, dict],
           wasb: dict[int, dict],
           ensemble: dict[int, dict] | None,
           output_path: Path,
           show_all: bool = True) -> None:

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps    = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    print(f"  Rendering {total} frames ({width}x{height} @ {fps:.1f}fps)...")

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t   = tracknet.get(frame_idx, {"visible": False, "x": -1, "y": -1, "confidence": 0})
        w   = wasb.get(frame_idx,     {"visible": False, "x": -1, "y": -1, "confidence": 0})
        ens = (ensemble.get(frame_idx, {"visible": False, "x": -1, "y": -1, "confidence": 0})
               if ensemble else None)

        tv  = bool(t["visible"])
        wv  = bool(w["visible"])
        ev  = bool(ens["visible"]) if ens else False

        if show_all:
            # Draw all three models simultaneously
            if tv:
                draw_dot(frame, t["x"], t["y"], COLOR_TRACKNET, label=f"TN {t['confidence']:.2f}")
            if wv:
                # Offset WASB dot slightly so overlapping detections are visible
                draw_cross(frame, w["x"], w["y"], COLOR_WASB)
                cv2.putText(frame, f"WB {w['confidence']:.2f}",
                            (int(w["x"]) + DOT_RADIUS + 3, int(w["y"]) - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_WASB, 1, cv2.LINE_AA)
            if ev and ens:
                # Ensemble as larger hollow circle
                cx, cy = int(ens["x"]), int(ens["y"])
                cv2.circle(frame, (cx, cy), DOT_RADIUS + 5, COLOR_ENSEMBLE, 2)
        else:
            # Show only ensemble (or best available)
            if ev and ens:
                draw_dot(frame, ens["x"], ens["y"], COLOR_ENSEMBLE, label="ENS")
            elif tv:
                draw_dot(frame, t["x"], t["y"], COLOR_TRACKNET, label="TN")
            elif wv:
                draw_dot(frame, w["x"], w["y"], COLOR_WASB, label="WB")

        hud_bar(frame, tv, wv, ev, frame_idx, fps)

        writer.write(frame)
        frame_idx += 1
        if frame_idx % 300 == 0:
            print(f"  {frame_idx}/{total} frames ({frame_idx/total:.0%})...", end="\r")

    cap.release()
    writer.release()
    print(f"\n  Saved: {output_path}  ({frame_idx} frames)")


# ─── Entry point ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Visualize TrackNetV3 vs WASB vs ensemble")
    parser.add_argument("--video",    required=True, type=Path)
    parser.add_argument("--tracknet", required=True, type=Path,
                        help="TrackNetV3 CSV")
    parser.add_argument("--wasb",     required=True, type=Path,
                        help="WASB CSV")
    parser.add_argument("--ensemble", type=Path, default=None,
                        help="Ensemble CSV (optional; any of the three strategies)")
    parser.add_argument("--output",   type=Path,
                        default=Path(__file__).parent / "output" / "comparison_overlay.mp4")
    parser.add_argument("--show-all", action="store_true", default=True,
                        help="Overlay all three models simultaneously (default: True)")
    parser.add_argument("--ensemble-only", action="store_true",
                        help="Show only ensemble (overrides --show-all)")
    args = parser.parse_args()

    for p in [args.video, args.tracknet, args.wasb]:
        if not p.exists():
            raise FileNotFoundError(p)
    if args.ensemble and not args.ensemble.exists():
        raise FileNotFoundError(args.ensemble)

    print(f"Loading detections...")
    tracknet = load_tracknet(args.tracknet)
    wasb     = load_wasb(args.wasb)
    ensemble = load_ensemble(args.ensemble) if args.ensemble else None

    show_all = args.show_all and not args.ensemble_only

    print(f"Rendering overlay → {args.output}")
    render(args.video, tracknet, wasb, ensemble, args.output, show_all=show_all)
    print("Done.")


if __name__ == "__main__":
    main()
