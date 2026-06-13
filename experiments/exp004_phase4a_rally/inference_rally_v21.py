"""
inference_rally_v21.py — V-JEPA 2.1 rally/break detection inference (exp004).

Same logic as phase4/phase4a_rally_detection/inference_rally.py but uses
VJEPAEncoder21 (384×384) instead of VJEPAEncoder (224×224).

Usage:
    conda run -n vjepa2.1 python experiments/exp004_phase4a_rally/inference_rally_v21.py \
        --raw-video IMG_3525.mp4 \
        --near-video videoPreprocessor/output/IMG_3525_near.mp4 \
        --far-video  videoPreprocessor/output/IMG_3525_far.mp4 \
        --model experiments/exp004_phase4a_rally/runs/rally_v21/best.pt \
        --ground-truth videoPreprocessor/ground_truth.json \
        --output experiments/exp004_phase4a_rally/output/IMG_3525_rallies_v21.json
"""

import json
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2

# ── Paths ──────────────────────────────────────────────────────────────────────
EXP004_DIR    = os.path.dirname(os.path.abspath(__file__))
EXP003_DIR    = os.path.join(os.path.dirname(EXP004_DIR), "exp003_vjepa21")
PROLENS_ROOT  = os.path.dirname(os.path.dirname(EXP004_DIR))
PHASE4A_DIR   = os.path.join(PROLENS_ROOT, "phase4", "phase4a_rally_detection")

sys.path.insert(0, EXP003_DIR)           # encoder_v21.py
sys.path.insert(0, "/home/ubuntu/vjepa2.1")  # src/

from encoder_v21 import VJEPAEncoder21


# ── Re-use probe + fusion from production script ───────────────────────────────
import importlib.util
_spec = importlib.util.spec_from_file_location(
    "inference_rally", os.path.join(PHASE4A_DIR, "inference_rally.py")
)
_prod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_prod)

AttentiveProbe             = _prod.AttentiveProbe
MultiViewFusion            = _prod.MultiViewFusion
load_window_from_video     = _prod.load_window_from_video
smooth_predictions         = _prod.smooth_predictions
predictions_to_segments    = _prod.predictions_to_segments
compare_with_ground_truth  = _prod.compare_with_ground_truth


# ── Inference ─────────────────────────────────────────────────────────────────

@torch.no_grad()
def run_inference_v21(raw_video: str, near_video: str, far_video: str,
                      model_path: str, output_path: str,
                      ground_truth_path: str = None,
                      window_size: int = 16, stride: int = 4,
                      frame_size: int = 384,
                      smooth_kernel: int = 15,
                      min_rally_sec: float = 1.5,
                      min_break_sec: float = 1.0):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("[Rally Detection Inference — V-JEPA 2.1]")
    print(f"  Device:     {device}")
    print(f"  Video:      {raw_video}")
    print(f"  Model:      {model_path}")
    print(f"  Frame size: {frame_size}×{frame_size}")
    print(f"  Window:     {window_size} frames, stride {stride}")

    # Open videos
    cap_raw  = cv2.VideoCapture(raw_video)
    cap_near = cv2.VideoCapture(near_video) if near_video else None
    cap_far  = cv2.VideoCapture(far_video)  if far_video  else None

    fps          = cap_raw.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap_raw.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"  Frames: {total_frames}, FPS: {fps:.1f}")

    # Load model
    print("\n[Loading model]")
    encoder = VJEPAEncoder21().to(device)
    fusion  = MultiViewFusion().to(device)
    probe   = AttentiveProbe(embed_dim=encoder.EMBED_DIM, num_classes=2).to(device)

    if os.path.exists(model_path):
        ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
        probe.load_state_dict(ckpt["probe_state"])
        ep = ckpt.get("epoch", "?")
        vm = ckpt.get("val_metrics", {})
        print(f"  Loaded probe from {model_path}  (epoch {ep}, F1={vm.get('f1', '?'):.3f})")
    else:
        print(f"  WARNING: Model not found at {model_path}")

    encoder.eval()
    probe.eval()

    # Per-frame accumulators
    rally_prob_sum   = np.zeros(total_frames)
    rally_prob_count = np.zeros(total_frames)

    num_windows = max(1, (total_frames - window_size) // stride + 1)
    print(f"\n[Inference] {num_windows} windows")

    for wi, start in enumerate(range(0, total_frames - window_size + 1, stride)):
        end = start + window_size

        clip_raw  = load_window_from_video(cap_raw,  start, window_size, frame_size).to(device)
        clip_near = load_window_from_video(cap_near, start, window_size, frame_size).to(device) \
                    if cap_near else torch.zeros_like(clip_raw)
        clip_far  = load_window_from_video(cap_far,  start, window_size, frame_size).to(device) \
                    if cap_far  else torch.zeros_like(clip_raw)

        feat_raw  = encoder(clip_raw)
        feat_near = encoder(clip_near)
        feat_far  = encoder(clip_far)
        fused     = fusion(feat_raw, feat_near, feat_far)
        logits    = probe(fused)
        probs     = F.softmax(logits, dim=1)[0]
        rally_prob = probs[1].item()

        for fi in range(start, end):
            if fi < total_frames:
                rally_prob_sum[fi]   += rally_prob
                rally_prob_count[fi] += 1

        if (wi + 1) % 50 == 0 or wi == num_windows - 1:
            print(f"  Window {wi+1}/{num_windows} (frame {start}-{end})")

    cap_raw.release()
    if cap_near: cap_near.release()
    if cap_far:  cap_far.release()

    # Average → smooth → threshold
    rally_prob_count = np.maximum(rally_prob_count, 1)
    frame_probs  = rally_prob_sum / rally_prob_count
    smoothed     = smooth_predictions(frame_probs, kernel_size=smooth_kernel)
    frame_labels = (smoothed > 0.5).astype(int)

    result = predictions_to_segments(frame_labels, fps, min_rally_sec, min_break_sec)

    print(f"\n[Results]")
    print(f"  Rallies detected: {len(result['rallies'])}")
    print(f"  Breaks detected:  {len(result['breaks'])}")
    for r in result["rallies"]:
        print(f"    Rally {r['idx']:2d}: {r['start_sec']:6.1f}s - {r['end_sec']:6.1f}s ({r['duration_sec']:.1f}s)")

    gt_comparison = None
    if ground_truth_path and os.path.exists(ground_truth_path):
        gt_comparison = compare_with_ground_truth(result, ground_truth_path, fps, total_frames)

    output = {
        "metadata": {
            "video":          str(Path(raw_video).name),
            "fps":            fps,
            "total_frames":   total_frames,
            "duration_sec":   round(total_frames / fps, 2),
            "model":          str(model_path),
            "encoder":        "vjepa2.1",
            "frame_size":     frame_size,
            "window_size":    window_size,
            "stride":         stride,
            "smooth_kernel":  smooth_kernel,
            "min_rally_sec":  min_rally_sec,
            "min_break_sec":  min_break_sec,
            "source":         "vjepa21_exp004",
        },
        "rallies": result["rallies"],
        "breaks":  result["breaks"],
        "summary": {
            "total_rallies":       len(result["rallies"]),
            "total_breaks":        len(result["breaks"]),
            "avg_rally_duration":  round(
                sum(r["duration_sec"] for r in result["rallies"]) / max(len(result["rallies"]), 1), 2
            ),
            "avg_break_duration":  round(
                sum(b["duration_sec"] for b in result["breaks"]) / max(len(result["breaks"]), 1), 2
            ),
        },
    }

    if gt_comparison:
        output["ground_truth_comparison"] = gt_comparison

    output["debug"] = {
        "frame_rally_probs": [round(float(p), 3) for p in smoothed[::10]],
        "sample_interval":   10,
        "note":              "Sampled every 10 frames for compactness",
    }

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\n  Output: {output_path}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="V-JEPA 2.1 rally/break detection inference")
    parser.add_argument("--raw-video",     required=True)
    parser.add_argument("--near-video",    default="")
    parser.add_argument("--far-video",     default="")
    parser.add_argument("--model",         required=True)
    parser.add_argument("--output",        default="rallies_v21.json")
    parser.add_argument("--ground-truth",  help="ground_truth.json for F1 comparison")
    parser.add_argument("--window-size",   type=int,   default=16)
    parser.add_argument("--stride",        type=int,   default=4)
    parser.add_argument("--frame-size",    type=int,   default=384)
    parser.add_argument("--smooth-kernel", type=int,   default=15)
    parser.add_argument("--min-rally-sec", type=float, default=1.5)
    parser.add_argument("--min-break-sec", type=float, default=1.0)
    args = parser.parse_args()

    run_inference_v21(
        raw_video=args.raw_video,
        near_video=args.near_video,
        far_video=args.far_video,
        model_path=args.model,
        output_path=args.output,
        ground_truth_path=args.ground_truth,
        window_size=args.window_size,
        stride=args.stride,
        frame_size=args.frame_size,
        smooth_kernel=args.smooth_kernel,
        min_rally_sec=args.min_rally_sec,
        min_break_sec=args.min_break_sec,
    )


if __name__ == "__main__":
    main()
