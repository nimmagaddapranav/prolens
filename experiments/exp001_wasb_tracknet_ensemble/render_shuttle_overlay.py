"""
render_shuttle_overlay.py — Render shuttle position overlay onto a video.

Draws a cyan filled circle at the current shuttle position plus a fading,
shrinking trail of the last 8 detected positions. Gaps >10 frames reset
the trail so old positions are never connected to new ones.

Usage:
    conda run -n vjepa2 python render_shuttle_overlay.py \
        --video  ~/vjepa2/prolens/IMG_3525.mp4 \
        --csv    output/ensemble_union.csv \
        --output output/IMG_3525_shuttle_overlay.mp4

    # Also write a 224x224 preview to verify blob visibility:
    # (enabled by default; disable with --no-preview)
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

# ── Drawing constants ────────────────────────────────────────────────────────

CYAN_BGR       = (255, 255, 0)   # bright cyan in BGR
HEAD_RADIUS    = 18              # current position circle radius (px)
TRAIL_LEN      = 8               # number of trail dots behind current
TRAIL_R_NEW    = 14              # radius of newest trail dot
TRAIL_R_OLD    = 6               # radius of oldest trail dot
TRAIL_A_NEW    = 1.00            # opacity of newest trail dot (1.0 = full)
TRAIL_A_OLD    = 0.20            # opacity of oldest trail dot
GAP_RESET      = 10              # gap (frames) that resets trail

PREVIEW_SIZE   = 224


# ── CSV loading ──────────────────────────────────────────────────────────────

def load_detections(csv_path: Path) -> dict[int, tuple[float, float]]:
    """
    Return {frame_idx: (x, y)} for every visible detection.
    Rows with visible==0 are omitted.

    Accepts two CSV formats:
      - exp001 format:  frame_idx, x, y, confidence, visible
      - Phase 2 format: Frame, X, Y, Visibility  (TrackNetV3 output)
    """
    dets = {}
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        # Normalise header names to lowercase for comparison
        headers = {h.lower() for h in (reader.fieldnames or [])}
        # Determine which column names this CSV uses
        frame_col = "frame_idx" if "frame_idx" in headers else "frame"
        x_col     = "x"
        y_col     = "y"
        vis_col   = "visible" if "visible" in headers else "visibility"
        for row in reader:
            # Normalise keys to lowercase so mixed-case headers work
            row_lower = {k.lower(): v for k, v in row.items()}
            if int(float(row_lower[vis_col])):
                dets[int(row_lower[frame_col])] = (
                    float(row_lower[x_col]),
                    float(row_lower[y_col]),
                )
    return dets


# ── Trail state ──────────────────────────────────────────────────────────────

class TrailBuffer:
    """
    Keeps the last TRAIL_LEN detected positions, resetting when a gap
    of more than GAP_RESET frames is encountered.
    """

    def __init__(self, trail_len: int, gap_reset: int):
        self._trail_len  = trail_len
        self._gap_reset  = gap_reset
        self._positions: list[tuple[float, float]] = []  # oldest first
        self._last_frame: int | None = None

    def update(self, frame_idx: int, xy: tuple[float, float] | None):
        """Call once per frame. xy=None means not detected this frame."""
        if xy is None:
            # Don't push anything, but check if gap forces a reset on next det
            return

        if (self._last_frame is not None
                and (frame_idx - self._last_frame) > self._gap_reset):
            self._positions = []

        self._positions.append(xy)
        if len(self._positions) > self._trail_len + 1:
            self._positions.pop(0)

        self._last_frame = frame_idx

    @property
    def current(self) -> tuple[float, float] | None:
        return self._positions[-1] if self._positions else None

    @property
    def trail(self) -> list[tuple[float, float]]:
        """Trail dots only (excludes current head), oldest first."""
        return self._positions[:-1] if len(self._positions) > 1 else []


# ── Drawing ──────────────────────────────────────────────────────────────────

def draw_overlay(frame: np.ndarray, trail: TrailBuffer) -> np.ndarray:
    """
    Draw shuttle head + trail onto frame (in-place on a copy).
    Returns the annotated frame.
    """
    out = frame.copy()

    dots = trail.trail   # list of (x,y), oldest first
    n    = len(dots)

    for i, (x, y) in enumerate(dots):
        # i=0 is oldest, i=n-1 is newest trail dot
        t = i / max(n, 1)                              # 0.0 (old) → 1.0 (new)
        alpha  = TRAIL_A_OLD + t * (TRAIL_A_NEW - TRAIL_A_OLD)
        radius = int(round(TRAIL_R_OLD + t * (TRAIL_R_NEW - TRAIL_R_OLD)))

        # Blend dot onto output
        cx, cy = int(round(x)), int(round(y))
        overlay = out.copy()
        cv2.circle(overlay, (cx, cy), radius, CYAN_BGR, -1, cv2.LINE_AA)
        cv2.addWeighted(overlay, alpha, out, 1.0 - alpha, 0, out)

    # Current head — full opacity, largest circle
    head = trail.current
    if head is not None:
        hx, hy = int(round(head[0])), int(round(head[1]))
        cv2.circle(out, (hx, hy), HEAD_RADIUS, CYAN_BGR, -1, cv2.LINE_AA)

    return out


# ── Main ─────────────────────────────────────────────────────────────────────

def render(video_path: Path, csv_path: Path,
           output_path: Path, preview_path: Path | None) -> None:

    dets  = load_detections(csv_path)
    trail = TrailBuffer(TRAIL_LEN, GAP_RESET)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps    = cap.get(cv2.CAP_PROP_FPS)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    if preview_path is not None:
        pw = cv2.VideoWriter(str(preview_path), fourcc, fps,
                             (PREVIEW_SIZE, PREVIEW_SIZE))
    else:
        pw = None

    print(f"  Input : {video_path.name}  {width}x{height} @ {fps:.2f}fps  "
          f"({total} frames)")
    print(f"  CSV   : {csv_path.name}  ({len(dets)} detections)")
    print(f"  Output: {output_path.name}")
    if pw:
        print(f"  Preview: {preview_path.name}  ({PREVIEW_SIZE}x{PREVIEW_SIZE})")

    fi = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        xy = dets.get(fi)
        trail.update(fi, xy)

        annotated = draw_overlay(frame, trail)
        writer.write(annotated)

        if pw is not None:
            small = cv2.resize(annotated, (PREVIEW_SIZE, PREVIEW_SIZE),
                               interpolation=cv2.INTER_AREA)
            pw.write(small)

        fi += 1
        if fi % 300 == 0:
            print(f"  {fi}/{total} frames ({fi/total:.0%})...", end="\r")

    cap.release()
    writer.release()
    if pw is not None:
        pw.release()

    detected_frames = sum(1 for f in range(total) if f in dets)
    print(f"\n  Done. {fi} frames rendered | "
          f"shuttle visible in {detected_frames} ({detected_frames/fi:.1%})")


def main():
    parser = argparse.ArgumentParser(
        description="Render shuttle blob + trail overlay onto video")
    parser.add_argument("--video",  required=True, type=Path,
                        help="Input video path")
    parser.add_argument("--csv",    required=True, type=Path,
                        help="Shuttle detection CSV (frame_idx,x,y,confidence,visible)")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).parent / "output" /
                                "IMG_3525_shuttle_overlay.mp4",
                        help="Output annotated video path")
    parser.add_argument("--no-preview", action="store_true",
                        help="Skip writing the 224x224 preview video")
    args = parser.parse_args()

    if not args.video.exists():
        raise SystemExit(f"ERROR: video not found: {args.video}")
    if not args.csv.exists():
        raise SystemExit(f"ERROR: CSV not found: {args.csv}")

    args.output.parent.mkdir(parents=True, exist_ok=True)

    if args.no_preview:
        preview_path = None
    else:
        preview_path = args.output.with_name(
            args.output.stem + "_224.mp4")

    print(f"\n{'='*55}")
    print("  Shuttle Overlay Renderer")
    print(f"{'='*55}")
    render(args.video, args.csv, args.output, preview_path)


if __name__ == "__main__":
    main()
