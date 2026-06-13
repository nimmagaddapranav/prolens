"""
inference.py — V-JEPA 2 multi-head shot classification inference.

Takes extracted clips + trained probe model → classifies each shot with
5 attributes: shot_type, technique, direction, width, court_side.

Can run on:
  1. Pre-extracted clips (from clip_extractor_gt.py or shot detector pipeline)
  2. Frame ranges directly from a video (extracts clips on-the-fly)

Usage:
    # From pre-extracted clips (labels.json has clip paths)
    python inference.py \
        --labels clips/labels.json \
        --clips-dir clips/ \
        --model runs/shot_v1/best.pt \
        --output match_analysis.json

    # From shot detector output + videos (extracts clips on-the-fly)
    python inference.py \
        --shots phase3/output/shots.json \
        --raw-video IMG_3525.mp4 \
        --near-video preprocessed/IMG_3525_near.mp4 \
        --far-video preprocessed/IMG_3525_far.mp4 \
        --model runs/shot_v1/best.pt \
        --output match_analysis.json

Output: match_analysis.json with per-shot predictions and confidence scores.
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


# ═══ LABEL ENCODING (must match training) ═══

LABEL_HEADS = {
    "shot_type": [
        "low_serve", "high_serve", "flick_serve", "drive_serve",
        "clear", "smash", "drop",
        "net_shot", "net_kill",
        "lift", "drive", "block",
    ],
    "technique": ["forehand", "backhand"],
    "direction": ["straight", "cross", "body"],
    "width": ["normal", "wide"],
    "court_side": ["even", "odd"],
}

IDX_TO_LABEL = {}
for head, classes in LABEL_HEADS.items():
    IDX_TO_LABEL[head] = {i: c for i, c in enumerate(classes)}


# ═══ MODEL COMPONENTS (same as training) ═══

class AttentiveProbe(nn.Module):
    def __init__(self, embed_dim: int, num_classes: int, num_heads: int = 8):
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


class MultiHeadProbe(nn.Module):
    def __init__(self, embed_dim: int):
        super().__init__()
        self.heads = nn.ModuleDict({
            head: AttentiveProbe(embed_dim, len(classes))
            for head, classes in LABEL_HEADS.items()
        })

    def forward(self, features):
        return {head: probe(features) for head, probe in self.heads.items()}


class MultiViewFusion(nn.Module):
    def forward(self, feat_raw, feat_near, feat_far):
        return torch.cat([feat_raw, feat_near, feat_far], dim=1)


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


# ═══ CLIP LOADING ═══

def load_clip_from_file(clip_path: str, frames_per_clip: int = 16,
                         frame_size: int = 224) -> torch.Tensor:
    """Load a video clip file → [1, T, C, H, W] tensor."""
    if not os.path.exists(clip_path):
        return torch.zeros(1, frames_per_clip, 3, frame_size, frame_size)

    cap = cv2.VideoCapture(clip_path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (frame_size, frame_size))
        frame = frame.astype(np.float32) / 255.0
        frames.append(frame)
    cap.release()

    if len(frames) == 0:
        return torch.zeros(1, frames_per_clip, 3, frame_size, frame_size)

    total = len(frames)
    if total >= frames_per_clip:
        indices = np.linspace(0, total - 1, frames_per_clip, dtype=int)
    else:
        indices = list(range(total)) + [total - 1] * (frames_per_clip - total)

    sampled = [frames[i] for i in indices]
    tensor = torch.from_numpy(np.stack(sampled))  # [T, H, W, C]
    tensor = tensor.permute(0, 3, 1, 2)  # [T, C, H, W]
    return tensor.unsqueeze(0)  # [1, T, C, H, W]


def load_clip_from_video(video_path: str, start_frame: int, end_frame: int,
                          frames_per_clip: int = 16, frame_size: int = 224) -> torch.Tensor:
    """Extract frames from a video file → [1, T, C, H, W] tensor."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return torch.zeros(1, frames_per_clip, 3, frame_size, frame_size)

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frames = []
    for _ in range(end_frame - start_frame):
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (frame_size, frame_size))
        frame = frame.astype(np.float32) / 255.0
        frames.append(frame)
    cap.release()

    if len(frames) == 0:
        return torch.zeros(1, frames_per_clip, 3, frame_size, frame_size)

    total = len(frames)
    if total >= frames_per_clip:
        indices = np.linspace(0, total - 1, frames_per_clip, dtype=int)
    else:
        indices = list(range(total)) + [total - 1] * (frames_per_clip - total)

    sampled = [frames[i] for i in indices]
    tensor = torch.from_numpy(np.stack(sampled))
    tensor = tensor.permute(0, 3, 1, 2)
    return tensor.unsqueeze(0)


# ═══ INFERENCE ═══

@torch.no_grad()
def predict_shot(encoder, fusion, probe, clip_raw, clip_near, clip_far, device):
    """
    Run inference on a single shot (3 views).

    Returns dict with predictions and confidence for each head:
    {
        "shot_type": {"prediction": "smash", "confidence": 0.87, "probs": {...}},
        "technique": {"prediction": "forehand", "confidence": 0.93, "probs": {...}},
        ...
    }
    """
    clip_raw = clip_raw.to(device)
    clip_near = clip_near.to(device)
    clip_far = clip_far.to(device)

    feat_raw = encoder(clip_raw)
    feat_near = encoder(clip_near)
    feat_far = encoder(clip_far)
    fused = fusion(feat_raw, feat_near, feat_far)

    logits = probe(fused)

    results = {}
    for head in LABEL_HEADS:
        probs = F.softmax(logits[head], dim=1)[0]  # [num_classes]
        pred_idx = probs.argmax().item()
        pred_label = IDX_TO_LABEL[head][pred_idx]
        confidence = probs[pred_idx].item()

        # All class probabilities
        class_probs = {
            IDX_TO_LABEL[head][i]: round(probs[i].item(), 4)
            for i in range(len(probs))
        }

        results[head] = {
            "prediction": pred_label,
            "confidence": round(confidence, 4),
            "probabilities": class_probs,
        }

    return results


def run_inference_from_labels(labels_path, clips_dir, model_path, output_path,
                               frames_per_clip, frame_size):
    """Run inference on pre-extracted clips (from clip_extractor_gt.py)."""
    with open(labels_path) as f:
        data = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Inference]")
    print(f"  Device: {device}")
    print(f"  Model: {model_path}")
    print(f"  Clips: {len(data['clips'])}")

    # Load model
    encoder, fusion, probe = load_model(model_path, device)

    clips_base = Path(clips_dir)
    results = []

    for i, clip_info in enumerate(data["clips"]):
        # Load 3 views
        raw_path = str(clips_base / clip_info["clips"]["raw"]) if clip_info["clips"].get("raw") else ""
        near_path = str(clips_base / clip_info["clips"]["near"]) if clip_info["clips"].get("near") else ""
        far_path = str(clips_base / clip_info["clips"]["far"]) if clip_info["clips"].get("far") else ""

        clip_raw = load_clip_from_file(raw_path, frames_per_clip, frame_size)
        clip_near = load_clip_from_file(near_path, frames_per_clip, frame_size)
        clip_far = load_clip_from_file(far_path, frames_per_clip, frame_size)

        preds = predict_shot(encoder, fusion, probe, clip_raw, clip_near, clip_far, device)

        # Build result entry
        result = {
            "global_idx": clip_info.get("global_idx", i + 1),
            "rally_idx": clip_info.get("rally_idx"),
            "shot_idx": clip_info.get("shot_idx"),
            "player": clip_info.get("player"),
            "is_serve": clip_info.get("is_serve"),
            "clip_start_frame": clip_info.get("clip_start_frame"),
            "clip_end_frame": clip_info.get("clip_end_frame"),
            "predictions": {
                head: {
                    "prediction": preds[head]["prediction"],
                    "confidence": preds[head]["confidence"],
                }
                for head in LABEL_HEADS
            },
            "full_probabilities": {
                head: preds[head]["probabilities"]
                for head in LABEL_HEADS
            },
        }

        # Add ground truth if available (for comparison)
        for head in LABEL_HEADS:
            gt_val = clip_info.get(head)
            if gt_val:
                result["predictions"][head]["ground_truth"] = gt_val
                result["predictions"][head]["correct"] = (gt_val == preds[head]["prediction"])

        results.append(result)

        # Print progress
        pred_str = " | ".join(
            f"{h[:4]}:{preds[h]['prediction']}({preds[h]['confidence']:.0%})"
            for h in LABEL_HEADS
        )
        gt_type = clip_info.get("shot_type", "?")
        match = "✓" if gt_type == preds["shot_type"]["prediction"] else "✗"
        print(f"  Shot {i+1:2d}: GT={gt_type:15s} → {match} {pred_str}")

    # Build output
    output = build_output(results, data, model_path)

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    print_summary(output, output_path)


def run_inference_from_shots(shots_path, raw_video, near_video, far_video,
                              model_path, output_path, frames_per_clip, frame_size,
                              pad_frames):
    """Run inference on shot detector output (extracts clips on-the-fly)."""
    with open(shots_path) as f:
        shots_data = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Inference from shot detector]")
    print(f"  Device: {device}")
    print(f"  Model: {model_path}")

    shots = shots_data.get("shots", [])
    print(f"  Shots: {len(shots)}")

    # Load model
    encoder, fusion, probe = load_model(model_path, device)

    results = []

    for i, shot in enumerate(shots):
        clip_range = shot.get("clip_range") or [shot.get("clip_start_frame", 0), shot.get("clip_end_frame", 0)]
        start = max(0, clip_range[0] - pad_frames)
        end = clip_range[1] + pad_frames

        clip_raw = load_clip_from_video(raw_video, start, end, frames_per_clip, frame_size)
        clip_near = load_clip_from_video(near_video, start, end, frames_per_clip, frame_size)
        clip_far = load_clip_from_video(far_video, start, end, frames_per_clip, frame_size)

        preds = predict_shot(encoder, fusion, probe, clip_raw, clip_near, clip_far, device)

        result = {
            "global_idx": i + 1,
            "rally_idx": shot.get("rally_idx"),
            "shot_idx": shot.get("shot_idx"),
            "player": shot.get("player"),
            "is_serve": shot.get("is_serve", False),
            "contact_frame": shot.get("contact_frame"),
            "clip_start_frame": start,
            "clip_end_frame": end,
            "confidence": shot.get("confidence"),
            "predictions": {
                head: {
                    "prediction": preds[head]["prediction"],
                    "confidence": preds[head]["confidence"],
                }
                for head in LABEL_HEADS
            },
            "full_probabilities": {
                head: preds[head]["probabilities"]
                for head in LABEL_HEADS
            },
        }
        results.append(result)

        pred_str = " | ".join(
            f"{h[:4]}:{preds[h]['prediction']}({preds[h]['confidence']:.0%})"
            for h in LABEL_HEADS
        )
        print(f"  Shot {i+1:2d}: {shot.get('player','?'):4s} f{shot.get('contact_frame','?')} → {pred_str}")

    output = build_output(results, shots_data, model_path)

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    print_summary(output, output_path)


# ═══ HELPERS ═══

def load_model(model_path, device):
    """Load encoder + probe from checkpoint."""
    print(f"\n[Loading model]")
    encoder = VJEPAEncoder().to(device)
    fusion = MultiViewFusion().to(device)
    probe = MultiHeadProbe(embed_dim=encoder.embed_dim).to(device)

    if os.path.exists(model_path):
        ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
        probe.load_state_dict(ckpt["probe_state"])
        print(f"  Loaded probe from {model_path}")
        if "epoch" in ckpt:
            print(f"  Trained for {ckpt['epoch']} epochs")
        if "val_loss" in ckpt:
            print(f"  Val loss: {ckpt['val_loss']:.4f}")
    else:
        print(f"  WARNING: Model not found at {model_path}. Using random probe weights.")

    encoder.eval()
    probe.eval()
    return encoder, fusion, probe


def build_output(results, source_data, model_path):
    """Build the match_analysis.json output structure."""
    # Compute summary stats
    by_type = {}
    by_technique = {}
    by_direction = {}
    by_width = {}
    by_court_side = {}
    by_player = {"near": 0, "far": 0}
    correct = {h: 0 for h in LABEL_HEADS}
    total_gt = {h: 0 for h in LABEL_HEADS}

    for r in results:
        p = r["predictions"]
        by_type[p["shot_type"]["prediction"]] = by_type.get(p["shot_type"]["prediction"], 0) + 1
        by_technique[p["technique"]["prediction"]] = by_technique.get(p["technique"]["prediction"], 0) + 1
        by_direction[p["direction"]["prediction"]] = by_direction.get(p["direction"]["prediction"], 0) + 1
        by_width[p["width"]["prediction"]] = by_width.get(p["width"]["prediction"], 0) + 1
        by_court_side[p["court_side"]["prediction"]] = by_court_side.get(p["court_side"]["prediction"], 0) + 1

        player = r.get("player", "near")
        if player in by_player:
            by_player[player] += 1

        # Accuracy vs ground truth (if available)
        for head in LABEL_HEADS:
            if "correct" in p.get(head, {}):
                total_gt[head] += 1
                if p[head]["correct"]:
                    correct[head] += 1

    # Accuracy per head
    accuracy = {}
    for head in LABEL_HEADS:
        if total_gt[head] > 0:
            accuracy[head] = round(correct[head] / total_gt[head], 4)

    # Average confidence per head
    avg_confidence = {}
    for head in LABEL_HEADS:
        confs = [r["predictions"][head]["confidence"] for r in results]
        avg_confidence[head] = round(sum(confs) / max(len(confs), 1), 4)

    return {
        "metadata": {
            "model": str(model_path),
            "total_shots": len(results),
            "label_heads": list(LABEL_HEADS.keys()),
            "taxonomy_version": "v3_final",
        },
        "shots": results,
        "summary": {
            "total_shots": len(results),
            "by_type": by_type,
            "by_technique": by_technique,
            "by_direction": by_direction,
            "by_width": by_width,
            "by_court_side": by_court_side,
            "by_player": by_player,
            "avg_confidence": avg_confidence,
            "accuracy_vs_gt": accuracy if accuracy else "no ground truth available",
        },
    }


def print_summary(output, output_path):
    """Print final summary."""
    s = output["summary"]
    print(f"\n{'='*60}")
    print(f"Inference Complete")
    print(f"{'='*60}")
    print(f"\n  Total shots: {s['total_shots']}")
    print(f"  Output: {output_path}")
    print(f"\n  Shot types: {s['by_type']}")
    print(f"  Techniques: {s['by_technique']}")
    print(f"  Directions: {s['by_direction']}")
    print(f"  Widths:     {s['by_width']}")
    print(f"  Court side: {s['by_court_side']}")
    print(f"  Players:    {s['by_player']}")
    print(f"\n  Avg confidence: {s['avg_confidence']}")

    if isinstance(s.get("accuracy_vs_gt"), dict) and s["accuracy_vs_gt"]:
        print(f"\n  Accuracy vs ground truth:")
        for head, acc in s["accuracy_vs_gt"].items():
            print(f"    {head}: {acc:.1%}")


# ═══ MAIN ═══

def main():
    parser = argparse.ArgumentParser(description="V-JEPA 2 shot classification inference")
    parser.add_argument("--model", required=True, help="Trained probe model (best.pt)")
    parser.add_argument("--output", default="match_analysis.json", help="Output JSON path")
    parser.add_argument("--frames-per-clip", type=int, default=16)
    parser.add_argument("--frame-size", type=int, default=224)
    parser.add_argument("--pad-frames", type=int, default=5)

    # Mode 1: From pre-extracted clips
    parser.add_argument("--labels", help="labels.json from clip_extractor_gt.py")
    parser.add_argument("--clips-dir", help="clips/ directory")

    # Mode 2: From shot detector + videos
    parser.add_argument("--shots", help="shots.json from shot detector")
    parser.add_argument("--raw-video", help="Raw match video")
    parser.add_argument("--near-video", help="Near player crop video")
    parser.add_argument("--far-video", help="Far player crop video")

    args = parser.parse_args()

    if args.labels and args.clips_dir:
        run_inference_from_labels(
            args.labels, args.clips_dir, args.model, args.output,
            args.frames_per_clip, args.frame_size
        )
    elif args.shots and args.raw_video:
        run_inference_from_shots(
            args.shots, args.raw_video,
            args.near_video or "", args.far_video or "",
            args.model, args.output,
            args.frames_per_clip, args.frame_size, args.pad_frames
        )
    else:
        print("Error: Provide either --labels + --clips-dir, or --shots + --raw-video")
        parser.print_help()


if __name__ == "__main__":
    main()
