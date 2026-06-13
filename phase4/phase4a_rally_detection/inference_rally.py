"""
inference_rally.py — V-JEPA 2 rally/break detection on new videos.

Slides a window across the full video, classifies each window as rally or break,
then post-processes into continuous rally/break segments with boundaries.

Usage:
    python inference_rally.py \
        --raw-video ../IMG_3525.mp4 \
        --near-video ../videoPreprocessor/output/IMG_3525_near.mp4 \
        --far-video ../videoPreprocessor/output/IMG_3525_far.mp4 \
        --model runs/rally_v1/best.pt \
        --output rallies_ai.json

    # Compare with ground truth
    python inference_rally.py \
        --raw-video ../IMG_3525.mp4 \
        --near-video ../videoPreprocessor/output/IMG_3525_near.mp4 \
        --far-video ../videoPreprocessor/output/IMG_3525_far.mp4 \
        --model runs/rally_v1/best.pt \
        --ground-truth ../videoPreprocessor/ground_truth.json \
        --output rallies_ai.json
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


# ═══ MODEL (same as training) ═══

class VJEPAEncoder(nn.Module):
    def __init__(self, pretrained_path: str = None):
        super().__init__()
        vjepa_root = "/home/ubuntu/vjepa2"
        if vjepa_root not in sys.path:
            sys.path.insert(0, vjepa_root)
        try:
            from src.models.vision_transformer import vit_large as build_vit_large
            self.encoder = build_vit_large(
                img_size=224, patch_size=16, num_frames=16,
                tubelet_size=2, uniform_power=True, use_sdpa=True,
                use_SiLU=False, tight_SiLU=True, use_rope=True,
            )
            self.embed_dim = 1024
            self.is_dummy = False
            ckpt_path = pretrained_path or "/home/ubuntu/vjepa2/checkpoints/vitl.pt"
            if os.path.exists(ckpt_path):
                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                encoder_state = ckpt.get("encoder", ckpt)
                cleaned = {}
                for k, v in encoder_state.items():
                    new_key = k
                    if new_key.startswith("module.backbone."):
                        new_key = new_key[len("module.backbone."):]
                    elif new_key.startswith("module."):
                        new_key = new_key[len("module."):]
                    cleaned[new_key] = v
                self.encoder.load_state_dict(cleaned, strict=False)
                print(f"  Loaded V-JEPA 2 ViT-L from {ckpt_path}")
            for p in self.encoder.parameters():
                p.requires_grad = False
            self.encoder.eval()
        except Exception as e:
            print(f"  WARNING: V-JEPA 2 load failed: {e}. Using dummy.")
            self.embed_dim = 1024
            self.is_dummy = True

    @torch.no_grad()
    def forward(self, x):
        if self.is_dummy:
            B, T, C, H, W = x.shape
            return torch.randn(B, T, self.embed_dim, device=x.device)
        x = x.permute(0, 2, 1, 3, 4)
        features = self.encoder(x)
        if isinstance(features, (list, tuple)):
            features = features[-1]
        if features.dim() == 4:
            B, N, T_out, D = features.shape
            features = features.reshape(B, N * T_out, D)
        return features


class AttentiveProbe(nn.Module):
    def __init__(self, embed_dim: int, num_classes: int = 2, num_heads: int = 8):
        super().__init__()
        self.attention = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.query = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.mlp = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(embed_dim // 2, num_classes),
        )

    def forward(self, x):
        B = x.shape[0]
        q = self.query.expand(B, -1, -1)
        attended, _ = self.attention(q, x, x)
        return self.mlp(attended.squeeze(1))


class MultiViewFusion(nn.Module):
    def forward(self, feat_raw, feat_near, feat_far):
        return torch.cat([feat_raw, feat_near, feat_far], dim=1)


# ═══ VIDEO LOADING ═══

def load_window_from_video(cap, start_frame: int, window_size: int,
                            frame_size: int = 224) -> torch.Tensor:
    """Load window_size frames starting at start_frame → [1, T, C, H, W]."""
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frames = []
    for _ in range(window_size):
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (frame_size, frame_size))
        frame = frame.astype(np.float32) / 255.0
        frames.append(frame)

    while len(frames) < window_size:
        frames.append(frames[-1] if frames else np.zeros((frame_size, frame_size, 3), dtype=np.float32))

    tensor = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)
    return tensor.unsqueeze(0)


# ═══ POST-PROCESSING ═══

def smooth_predictions(frame_probs: np.ndarray, kernel_size: int = 15) -> np.ndarray:
    """Smooth per-frame rally probabilities with a moving average."""
    kernel = np.ones(kernel_size) / kernel_size
    smoothed = np.convolve(frame_probs, kernel, mode="same")
    return smoothed


def predictions_to_segments(frame_labels: np.ndarray, fps: float,
                             min_rally_sec: float = 1.5,
                             min_break_sec: float = 1.0) -> dict:
    """
    Convert per-frame labels to rally/break segments.

    Applies minimum duration constraints:
      - Rally must be at least min_rally_sec
      - Break must be at least min_break_sec
    Short segments are absorbed into their neighbors.
    """
    min_rally_frames = int(min_rally_sec * fps)
    min_break_frames = int(min_break_sec * fps)

    # Find runs of consecutive labels
    segments = []
    if len(frame_labels) == 0:
        return {"rallies": [], "breaks": []}

    current_label = frame_labels[0]
    current_start = 0

    for i in range(1, len(frame_labels)):
        if frame_labels[i] != current_label:
            segments.append({
                "type": "rally" if current_label == 1 else "break",
                "start_frame": current_start,
                "end_frame": i,
                "duration_frames": i - current_start,
            })
            current_label = frame_labels[i]
            current_start = i

    # Last segment
    segments.append({
        "type": "rally" if current_label == 1 else "break",
        "start_frame": current_start,
        "end_frame": len(frame_labels),
        "duration_frames": len(frame_labels) - current_start,
    })

    # Merge short segments into neighbors
    merged = []
    for seg in segments:
        min_dur = min_rally_frames if seg["type"] == "rally" else min_break_frames
        if seg["duration_frames"] < min_dur and merged:
            # Absorb into previous segment
            merged[-1]["end_frame"] = seg["end_frame"]
            merged[-1]["duration_frames"] = merged[-1]["end_frame"] - merged[-1]["start_frame"]
        else:
            merged.append(seg)

    # Separate into rallies and breaks
    rallies = []
    breaks = []
    rally_idx = 0
    break_idx = 0

    for seg in merged:
        seg["start_sec"] = round(seg["start_frame"] / fps, 2)
        seg["end_sec"] = round(seg["end_frame"] / fps, 2)
        seg["duration_sec"] = round(seg["duration_frames"] / fps, 2)
        del seg["duration_frames"]

        if seg["type"] == "rally":
            rally_idx += 1
            seg["idx"] = rally_idx
            rallies.append(seg)
        else:
            break_idx += 1
            seg["idx"] = break_idx
            breaks.append(seg)

    return {"rallies": rallies, "breaks": breaks, "segments": merged}


# ═══ INFERENCE ═══

@torch.no_grad()
def run_inference(raw_video: str, near_video: str, far_video: str,
                  model_path: str, output_path: str, ground_truth_path: str = None,
                  window_size: int = 16, stride: int = 4, frame_size: int = 224,
                  smooth_kernel: int = 15, min_rally_sec: float = 1.5,
                  min_break_sec: float = 1.0):
    """
    Run sliding-window rally/break detection on a full video.

    1. Slide window across video → per-window predictions
    2. Accumulate into per-frame rally probabilities
    3. Smooth + threshold → per-frame labels
    4. Post-process → rally/break segments
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[Rally Detection Inference]")
    print(f"  Device: {device}")
    print(f"  Video: {raw_video}")
    print(f"  Model: {model_path}")
    print(f"  Window: {window_size} frames, stride {stride}")

    # Open videos
    cap_raw = cv2.VideoCapture(raw_video)
    cap_near = cv2.VideoCapture(near_video) if near_video else None
    cap_far = cv2.VideoCapture(far_video) if far_video else None

    fps = cap_raw.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap_raw.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"  Frames: {total_frames}, FPS: {fps:.1f}")

    # Load model
    print(f"\n[Loading model]")
    encoder = VJEPAEncoder().to(device)
    fusion = MultiViewFusion().to(device)
    probe = AttentiveProbe(embed_dim=encoder.embed_dim, num_classes=2).to(device)

    if os.path.exists(model_path):
        ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
        probe.load_state_dict(ckpt["probe_state"])
        print(f"  Loaded probe from {model_path}")
    else:
        print(f"  WARNING: Model not found at {model_path}")

    encoder.eval()
    probe.eval()

    # Per-frame accumulators
    rally_prob_sum = np.zeros(total_frames)
    rally_prob_count = np.zeros(total_frames)

    # Sliding window inference
    num_windows = max(1, (total_frames - window_size) // stride + 1)
    print(f"\n[Inference] {num_windows} windows")

    for wi, start in enumerate(range(0, total_frames - window_size + 1, stride)):
        end = start + window_size

        # Load 3 views
        clip_raw = load_window_from_video(cap_raw, start, window_size, frame_size).to(device)
        if cap_near:
            clip_near = load_window_from_video(cap_near, start, window_size, frame_size).to(device)
        else:
            clip_near = torch.zeros_like(clip_raw)
        if cap_far:
            clip_far = load_window_from_video(cap_far, start, window_size, frame_size).to(device)
        else:
            clip_far = torch.zeros_like(clip_raw)

        # Predict
        feat_raw = encoder(clip_raw)
        feat_near = encoder(clip_near)
        feat_far = encoder(clip_far)
        fused = fusion(feat_raw, feat_near, feat_far)
        logits = probe(fused)
        probs = F.softmax(logits, dim=1)[0]  # [2]
        rally_prob = probs[1].item()  # P(rally)

        # Accumulate into per-frame probabilities
        for fi in range(start, end):
            if fi < total_frames:
                rally_prob_sum[fi] += rally_prob
                rally_prob_count[fi] += 1

        if (wi + 1) % 50 == 0 or wi == num_windows - 1:
            print(f"  Window {wi+1}/{num_windows} (frame {start}-{end})")

    # Release videos
    cap_raw.release()
    if cap_near:
        cap_near.release()
    if cap_far:
        cap_far.release()

    # Average per-frame rally probability
    rally_prob_count = np.maximum(rally_prob_count, 1)
    frame_probs = rally_prob_sum / rally_prob_count

    # Smooth
    smoothed = smooth_predictions(frame_probs, kernel_size=smooth_kernel)

    # Threshold → binary labels
    frame_labels = (smoothed > 0.5).astype(int)

    # Post-process into segments
    result = predictions_to_segments(frame_labels, fps, min_rally_sec, min_break_sec)

    print(f"\n[Results]")
    print(f"  Rallies detected: {len(result['rallies'])}")
    print(f"  Breaks detected: {len(result['breaks'])}")

    for r in result["rallies"]:
        print(f"    Rally {r['idx']:2d}: {r['start_sec']:6.1f}s - {r['end_sec']:6.1f}s ({r['duration_sec']:.1f}s)")
    for b in result["breaks"]:
        print(f"    Break {b['idx']:2d}: {b['start_sec']:6.1f}s - {b['end_sec']:6.1f}s ({b['duration_sec']:.1f}s)")

    # Compare with ground truth if available
    gt_comparison = None
    if ground_truth_path and os.path.exists(ground_truth_path):
        gt_comparison = compare_with_ground_truth(result, ground_truth_path, fps, total_frames)

    # Build output
    output = {
        "metadata": {
            "video": str(Path(raw_video).name),
            "fps": fps,
            "total_frames": total_frames,
            "duration_sec": round(total_frames / fps, 2),
            "model": str(model_path),
            "window_size": window_size,
            "stride": stride,
            "smooth_kernel": smooth_kernel,
            "min_rally_sec": min_rally_sec,
            "min_break_sec": min_break_sec,
            "source": "vjepa2_phase4a",
        },
        "rallies": result["rallies"],
        "breaks": result["breaks"],
        "summary": {
            "total_rallies": len(result["rallies"]),
            "total_breaks": len(result["breaks"]),
            "avg_rally_duration": round(
                sum(r["duration_sec"] for r in result["rallies"]) / max(len(result["rallies"]), 1), 2
            ),
            "avg_break_duration": round(
                sum(b["duration_sec"] for b in result["breaks"]) / max(len(result["breaks"]), 1), 2
            ),
        },
    }

    if gt_comparison:
        output["ground_truth_comparison"] = gt_comparison

    # Save per-frame probabilities for debugging/visualization
    output["debug"] = {
        "frame_rally_probs": [round(float(p), 3) for p in smoothed[::10]],
        "sample_interval": 10,
        "note": "Sampled every 10 frames for compactness",
    }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\n  Output: {output_path}")


def compare_with_ground_truth(predicted: dict, gt_path: str, fps: float,
                               total_frames: int) -> dict:
    """Compare detected rally boundaries with ground truth."""
    with open(gt_path) as f:
        gt = json.load(f)

    # Build frame-level ground truth
    gt_labels = np.zeros(total_frames)
    for seg in gt["segments"]:
        if seg["type"] == "rally":
            start = max(0, seg["start_frame"])
            end = min(total_frames, seg["end_frame"])
            gt_labels[start:end] = 1

    # Build frame-level predictions
    pred_labels = np.zeros(total_frames)
    for r in predicted["rallies"]:
        start = max(0, r["start_frame"])
        end = min(total_frames, r["end_frame"])
        pred_labels[start:end] = 1

    # Frame-level metrics
    tp = int(((pred_labels == 1) & (gt_labels == 1)).sum())
    fp = int(((pred_labels == 1) & (gt_labels == 0)).sum())
    fn = int(((pred_labels == 0) & (gt_labels == 1)).sum())
    tn = int(((pred_labels == 0) & (gt_labels == 0)).sum())

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)
    accuracy = (tp + tn) / max(tp + fp + fn + tn, 1)

    gt_rallies = [s for s in gt["segments"] if s["type"] == "rally"]

    comparison = {
        "frame_level": {
            "accuracy": round(accuracy, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "tp_frames": tp,
            "fp_frames": fp,
            "fn_frames": fn,
            "tn_frames": tn,
        },
        "segment_level": {
            "gt_rallies": len(gt_rallies),
            "predicted_rallies": len(predicted["rallies"]),
        },
    }

    print(f"\n  Ground Truth Comparison:")
    print(f"    Frame-level: acc={accuracy:.1%} P={precision:.1%} R={recall:.1%} F1={f1:.2f}")
    print(f"    GT rallies: {len(gt_rallies)}, Predicted: {len(predicted['rallies'])}")

    return comparison


# ═══ MAIN ═══

def main():
    parser = argparse.ArgumentParser(description="V-JEPA 2 rally/break detection inference")
    parser.add_argument("--raw-video", required=True)
    parser.add_argument("--near-video", default="")
    parser.add_argument("--far-video", default="")
    parser.add_argument("--model", required=True, help="Trained rally probe (best.pt)")
    parser.add_argument("--output", default="rallies_ai.json")
    parser.add_argument("--ground-truth", help="ground_truth.json for comparison")
    parser.add_argument("--window-size", type=int, default=16)
    parser.add_argument("--stride", type=int, default=4, help="Window stride (smaller = more precise, slower)")
    parser.add_argument("--frame-size", type=int, default=224)
    parser.add_argument("--smooth-kernel", type=int, default=15)
    parser.add_argument("--min-rally-sec", type=float, default=1.5)
    parser.add_argument("--min-break-sec", type=float, default=1.0)
    args = parser.parse_args()

    run_inference(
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
