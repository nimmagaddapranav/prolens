"""
visualize_rally.py — Overlay V-JEPA 2 rally/break detection results onto a video.

Renders:
  - Green bar  = rally,  Red bar = break  (bottom strip)
  - Rally probability curve (right side mini-chart)
  - RALLY / BREAK label + confidence in top-left corner
  - Segment boundaries with timestamps
  - Ground truth comparison overlay (if --ground-truth provided)

Usage:
    python visualize_rally.py \
        --video ../../IMG_3525.mp4 \
        --results rallies_ai.json \
        --output output/IMG_3525_rally_overlay.mp4

    # With ground truth comparison
    python visualize_rally.py \
        --video ../../IMG_3525.mp4 \
        --results rallies_ai.json \
        --ground-truth ../../videoPreprocessor/ground_truth.json \
        --output output/IMG_3525_rally_overlay.mp4
"""

import json
import argparse
import subprocess
import tempfile
import os
from pathlib import Path

import numpy as np
import cv2


# ── Colors (BGR) ─────────────────────────────────────────────────────────────
COLOR_RALLY      = (50, 200, 50)     # green
COLOR_BREAK      = (50, 50, 220)     # red
COLOR_GT_RALLY   = (200, 200, 0)     # cyan  (ground truth)
COLOR_GT_BREAK   = (50, 100, 200)    # orange (ground truth)
COLOR_PROB_LINE  = (255, 220, 50)    # yellow probability curve
COLOR_TEXT_WHITE = (255, 255, 255)
COLOR_BG         = (20, 20, 20)


def build_frame_maps(rallies_json: dict, gt: dict, total_frames: int):
    """Build per-frame label arrays from JSON results + optional ground truth."""
    # V-JEPA 2 predictions
    pred = np.zeros(total_frames, dtype=np.int8)  # 0=break, 1=rally
    for r in rallies_json.get("rallies", []):
        s = max(0, r["start_frame"])
        e = min(total_frames, r["end_frame"])
        pred[s:e] = 1

    # Ground truth
    gt_labels = None
    if gt:
        gt_labels = np.zeros(total_frames, dtype=np.int8)
        for seg in gt.get("segments", []):
            if seg["type"] == "rally":
                s = max(0, seg["start_frame"])
                e = min(total_frames, seg["end_frame"])
                gt_labels[s:e] = 1

    # Per-frame rally probabilities (from debug block, sampled every 10 frames)
    probs = np.zeros(total_frames, dtype=np.float32)
    debug = rallies_json.get("debug", {})
    sampled = debug.get("frame_rally_probs", [])
    interval = debug.get("sample_interval", 10)
    for i, p in enumerate(sampled):
        frame_idx = i * interval
        end_idx = min(total_frames, frame_idx + interval)
        probs[frame_idx:end_idx] = p

    return pred, gt_labels, probs


def draw_frame(frame: np.ndarray, frame_idx: int, pred: np.ndarray,
               gt_labels, probs: np.ndarray,
               rallies: list, breaks: list,
               total_frames: int, fps: float) -> np.ndarray:

    h, w = frame.shape[:2]
    out = frame.copy()

    # ── 1. Bottom status strip (30px) ────────────────────────────────────────
    strip_h = 30
    strip_y = h - strip_h

    # Current frame state
    is_rally = bool(pred[frame_idx])
    color = COLOR_RALLY if is_rally else COLOR_BREAK
    cv2.rectangle(out, (0, strip_y), (w, h), color, -1)

    # Progress bar (timeline) inside the strip
    bar_w = int(w * frame_idx / max(total_frames - 1, 1))
    cv2.rectangle(out, (0, strip_y + strip_h - 4), (bar_w, h), (255, 255, 255), -1)

    # ── 2. Ground truth strip (15px above status strip) ──────────────────────
    if gt_labels is not None:
        gt_strip_y = strip_y - 15
        gt_color = COLOR_GT_RALLY if gt_labels[frame_idx] else COLOR_GT_BREAK
        cv2.rectangle(out, (0, gt_strip_y), (w, strip_y), gt_color, -1)
        cv2.putText(out, "GT", (4, gt_strip_y + 11),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, COLOR_TEXT_WHITE, 1, cv2.LINE_AA)

    # ── 3. Top-left label ─────────────────────────────────────────────────────
    label_text = "RALLY" if is_rally else "BREAK"
    conf = probs[frame_idx]
    conf_text = f"{conf:.0%}"
    ts = frame_idx / fps
    time_text = f"{int(ts//60):02d}:{ts%60:05.2f}"

    bg_h, bg_w = 70, 200
    cv2.rectangle(out, (8, 8), (8 + bg_w, 8 + bg_h), COLOR_BG, -1)
    cv2.rectangle(out, (8, 8), (8 + bg_w, 8 + bg_h), color, 2)

    cv2.putText(out, label_text, (16, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
    cv2.putText(out, f"conf {conf_text}", (16, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_TEXT_WHITE, 1, cv2.LINE_AA)
    cv2.putText(out, time_text, (120, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_TEXT_WHITE, 1, cv2.LINE_AA)

    # ── 4. Segment info (which rally/break number + duration) ────────────────
    seg_text = ""
    for r in rallies:
        if r["start_frame"] <= frame_idx < r["end_frame"]:
            seg_text = f"Rally {r['idx']}  {r['duration_sec']:.1f}s"
            break
    for b in breaks:
        if b["start_frame"] <= frame_idx < b["end_frame"]:
            seg_text = f"Break {b['idx']}  {b['duration_sec']:.1f}s"
            break
    if seg_text:
        cv2.putText(out, seg_text, (16, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_TEXT_WHITE, 1, cv2.LINE_AA)

    # ── 5. Mini probability chart (right side, 120px wide) ───────────────────
    chart_w = 120
    chart_h = 80
    chart_x = w - chart_w - 8
    chart_y = 8
    win_size = 90  # show ±45 frames around current

    cv2.rectangle(out, (chart_x, chart_y), (chart_x + chart_w, chart_y + chart_h),
                  COLOR_BG, -1)
    cv2.rectangle(out, (chart_x, chart_y), (chart_x + chart_w, chart_y + chart_h),
                  (80, 80, 80), 1)

    # Threshold line at 0.5
    mid_y = chart_y + chart_h // 2
    cv2.line(out, (chart_x, mid_y), (chart_x + chart_w, mid_y), (80, 80, 80), 1)

    # Rally prob curve
    start_f = max(0, frame_idx - win_size // 2)
    end_f   = min(total_frames, start_f + win_size)
    win_probs = probs[start_f:end_f]

    pts = []
    for i, p in enumerate(win_probs):
        px = chart_x + int(i * chart_w / max(len(win_probs) - 1, 1))
        py = chart_y + chart_h - int(p * chart_h)
        pts.append((px, py))

    if len(pts) > 1:
        for i in range(len(pts) - 1):
            # Color by rally/break
            seg_color = COLOR_RALLY if win_probs[i] > 0.5 else COLOR_BREAK
            cv2.line(out, pts[i], pts[i + 1], seg_color, 1)

    # Current position cursor
    cur_x = chart_x + int((frame_idx - start_f) * chart_w / max(win_size - 1, 1))
    cur_x = max(chart_x, min(chart_x + chart_w, cur_x))
    cv2.line(out, (cur_x, chart_y), (cur_x, chart_y + chart_h), (200, 200, 200), 1)

    # Chart label
    cv2.putText(out, "rally prob", (chart_x + 2, chart_y + chart_h + 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.3, (150, 150, 150), 1, cv2.LINE_AA)

    # ── 6. Segment boundary markers ──────────────────────────────────────────
    for r in rallies:
        for boundary in [r["start_frame"], r["end_frame"]]:
            if abs(boundary - frame_idx) < 5:
                cv2.line(out, (0, strip_y - (20 if gt_labels is not None else 5)),
                         (0, strip_y), COLOR_RALLY, 3)

    return out


def visualize(video_path: str, results_path: str, output_path: str,
              gt_path: str = None):

    # Load results
    with open(results_path) as f:
        results = json.load(f)

    fps = results["metadata"]["fps"]
    total_frames = results["metadata"]["total_frames"]
    rallies = results.get("rallies", [])
    breaks  = results.get("breaks",  [])

    # Load ground truth
    gt = None
    if gt_path and os.path.exists(gt_path):
        with open(gt_path) as f:
            gt = json.load(f)
        print(f"  Ground truth loaded: {gt_path}")

    pred, gt_labels, probs = build_frame_maps(results, gt, total_frames)

    # Open input video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"ERROR: Cannot open {video_path}")
        return

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"  Video: {w}×{h}, {total_frames} frames @ {fps:.1f} fps")

    # Write via ffmpeg pipe (H.264, single pass)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg = subprocess.Popen([
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{w}x{h}", "-pix_fmt", "bgr24", "-r", str(fps),
        "-i", "pipe:0",
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-pix_fmt", "yuv420p",
        str(out_path),
    ], stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    frame_idx = 0
    print(f"  Rendering overlay...")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        annotated = draw_frame(frame, frame_idx, pred, gt_labels, probs,
                               rallies, breaks, total_frames, fps)
        ffmpeg.stdin.write(annotated.tobytes())
        frame_idx += 1

        if frame_idx % 300 == 0:
            print(f"    {frame_idx}/{total_frames} frames ({frame_idx/total_frames:.0%})")

    cap.release()
    ffmpeg.stdin.close()
    ffmpeg.wait()

    size_mb = out_path.stat().st_size / 1e6
    print(f"\n  Output: {output_path}  ({size_mb:.1f} MB)")

    # Print summary
    print(f"\n  Detected segments:")
    for r in rallies:
        print(f"    Rally {r['idx']:2d}: {r['start_sec']:6.1f}s – {r['end_sec']:6.1f}s  ({r['duration_sec']:.1f}s)")
    for b in breaks:
        print(f"    Break {b['idx']:2d}: {b['start_sec']:6.1f}s – {b['end_sec']:6.1f}s  ({b['duration_sec']:.1f}s)")

    if gt and "ground_truth_comparison" in results:
        c = results["ground_truth_comparison"]["frame_level"]
        print(f"\n  vs Ground Truth:  F1={c['f1']:.3f}  P={c['precision']:.1%}  R={c['recall']:.1%}  acc={c['accuracy']:.1%}")


def main():
    parser = argparse.ArgumentParser(description="Visualize V-JEPA 2 rally/break overlay")
    parser.add_argument("--video",         required=True, help="Raw match video")
    parser.add_argument("--results",       required=True, help="rallies_ai.json from inference_rally.py")
    parser.add_argument("--output",        required=True, help="Output annotated video (.mp4)")
    parser.add_argument("--ground-truth",  default="",    help="ground_truth.json (optional comparison)")
    args = parser.parse_args()

    print(f"[Rally Visualization]")
    print(f"  Input:   {args.video}")
    print(f"  Results: {args.results}")

    visualize(
        video_path=args.video,
        results_path=args.results,
        output_path=args.output,
        gt_path=args.ground_truth or None,
    )


if __name__ == "__main__":
    main()
