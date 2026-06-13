"""
inference_shots.py — V-JEPA 2 shot moment detection within rallies.

Takes rally boundaries (from Phase 2, Phase 4A, or ground truth) and detects
individual shot moments within each rally.

Approach:
  1. For each rally, slide a window with fine stride
  2. V-JEPA 2 classifies: no_shot / near_shot / far_shot
  3. Find peaks in shot probability → shot moments
  4. Each peak = one detected shot with player assignment + contact frame

Usage:
    # Using Phase 4A rally boundaries
    python inference_shots.py \
        --rallies ../phase4a_rally_detection/rallies_ai.json \
        --raw-video ../../IMG_3525.mp4 \
        --near-video ../../videoPreprocessor/output/IMG_3525_near.mp4 \
        --far-video ../../videoPreprocessor/output/IMG_3525_far.mp4 \
        --model runs/shot_det_v1/best.pt \
        --output shots_ai.json

    # Compare with ground truth
    python inference_shots.py \
        --rallies ../phase4a_rally_detection/rallies_ai.json \
        --raw-video ../../IMG_3525.mp4 \
        --near-video ../../videoPreprocessor/output/IMG_3525_near.mp4 \
        --far-video ../../videoPreprocessor/output/IMG_3525_far.mp4 \
        --model runs/shot_det_v1/best.pt \
        --ground-truth ../../videoPreprocessor/ground_truth.json \
        --output shots_ai.json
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
    def __init__(self, embed_dim: int, num_classes: int = 3, num_heads: int = 8):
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

def load_window(cap, start_frame: int, window_size: int,
                frame_size: int = 224) -> torch.Tensor:
    """Load window from video → [1, T, C, H, W]."""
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
        frames.append(frames[-1] if frames else
                      np.zeros((frame_size, frame_size, 3), dtype=np.float32))

    tensor = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)
    return tensor.unsqueeze(0)


# ═══ PEAK DETECTION ═══

def find_shot_peaks(shot_probs: np.ndarray, frame_indices: np.ndarray,
                    near_probs: np.ndarray, far_probs: np.ndarray,
                    min_distance_frames: int = 15,
                    threshold: float = 0.5) -> list:
    """
    Find shot moments from per-frame shot probabilities.

    Uses peak detection with minimum distance constraint:
      - A shot is a local maximum in shot probability
      - Minimum distance between shots (default 15 frames = 0.5s)
      - Must exceed threshold probability

    Returns list of detected shots with contact frame and player.
    """
    # shot_probs[i] = P(near_shot) + P(far_shot) for frame i
    shots = []

    if len(shot_probs) == 0:
        return shots

    # Simple peak detection
    i = 1
    while i < len(shot_probs) - 1:
        # Check if this is a local maximum above threshold
        if (shot_probs[i] > threshold and
            shot_probs[i] >= shot_probs[i - 1] and
            shot_probs[i] >= shot_probs[i + 1]):

            # Find the actual peak within a small neighborhood
            peak_start = max(0, i - 3)
            peak_end = min(len(shot_probs), i + 4)
            local_peak = peak_start + np.argmax(shot_probs[peak_start:peak_end])

            frame = int(frame_indices[local_peak])
            confidence = float(shot_probs[local_peak])

            # Determine player from near vs far probabilities
            near_p = float(near_probs[local_peak])
            far_p = float(far_probs[local_peak])
            player = "near" if near_p > far_p else "far"
            player_confidence = max(near_p, far_p)

            shots.append({
                "contact_frame": frame,
                "confidence": round(confidence, 4),
                "player": player,
                "player_confidence": round(player_confidence, 4),
                "near_prob": round(near_p, 4),
                "far_prob": round(far_p, 4),
            })

            # Skip ahead by min_distance
            i = local_peak + min_distance_frames
        else:
            i += 1

    return shots


# ═══ INFERENCE ═══

@torch.no_grad()
def run_inference(rallies_path: str, raw_video: str, near_video: str, far_video: str,
                  model_path: str, output_path: str, ground_truth_path: str = None,
                  window_size: int = 16, stride: int = 2, frame_size: int = 224,
                  min_shot_distance_sec: float = 0.5, shot_threshold: float = 0.5):
    """
    Detect shot moments within rallies.

    1. For each rally, slide window with fine stride
    2. Accumulate per-frame: P(no_shot), P(near_shot), P(far_shot)
    3. Shot probability = P(near_shot) + P(far_shot)
    4. Peak detection → shot moments with player assignment
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[Shot Detection Inference]")
    print(f"  Device: {device}")
    print(f"  Video: {raw_video}")
    print(f"  Rallies: {rallies_path}")
    print(f"  Model: {model_path}")
    print(f"  Window: {window_size} frames, stride {stride}")

    # Load rally boundaries
    with open(rallies_path) as f:
        rallies_data = json.load(f)

    rallies = rallies_data.get("rallies", [])
    print(f"  Rallies to process: {len(rallies)}")

    # Open videos
    cap_raw = cv2.VideoCapture(raw_video)
    cap_near = cv2.VideoCapture(near_video) if near_video else None
    cap_far = cv2.VideoCapture(far_video) if far_video else None

    fps = cap_raw.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap_raw.get(cv2.CAP_PROP_FRAME_COUNT))
    min_shot_distance_frames = int(min_shot_distance_sec * fps)

    # Load model
    print(f"\n[Loading model]")
    encoder = VJEPAEncoder().to(device)
    fusion = MultiViewFusion().to(device)
    probe = AttentiveProbe(embed_dim=encoder.embed_dim, num_classes=3).to(device)

    if os.path.exists(model_path):
        ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
        probe.load_state_dict(ckpt["probe_state"])
        print(f"  Loaded probe from {model_path}")

    encoder.eval()
    probe.eval()

    # Process each rally
    all_shots = []
    global_shot_idx = 0

    for rally in rallies:
        rally_idx = rally["idx"]
        rally_start = rally["start_frame"]
        rally_end = rally["end_frame"]
        rally_len = rally_end - rally_start

        if rally_len < window_size:
            print(f"\n  Rally {rally_idx}: too short ({rally_len} frames), skipping")
            continue

        print(f"\n  Rally {rally_idx}: frames {rally_start}-{rally_end} ({rally_len} frames, {rally_len/fps:.1f}s)")

        # Per-frame probability accumulators for this rally
        n_frames = rally_len
        prob_sum = np.zeros((n_frames, 3))  # [no_shot, near_shot, far_shot]
        prob_count = np.zeros(n_frames)

        # Slide window within rally
        num_windows = 0
        for win_start in range(rally_start, rally_end - window_size + 1, stride):
            win_end = win_start + window_size

            clip_raw = load_window(cap_raw, win_start, window_size, frame_size).to(device)
            if cap_near:
                clip_near = load_window(cap_near, win_start, window_size, frame_size).to(device)
            else:
                clip_near = torch.zeros_like(clip_raw)
            if cap_far:
                clip_far = load_window(cap_far, win_start, window_size, frame_size).to(device)
            else:
                clip_far = torch.zeros_like(clip_raw)

            feat_raw = encoder(clip_raw)
            feat_near = encoder(clip_near)
            feat_far = encoder(clip_far)
            fused = fusion(feat_raw, feat_near, feat_far)
            logits = probe(fused)
            probs = F.softmax(logits, dim=1)[0].cpu().numpy()  # [3]

            # Accumulate per-frame
            for fi in range(win_start, win_end):
                local_fi = fi - rally_start
                if 0 <= local_fi < n_frames:
                    prob_sum[local_fi] += probs
                    prob_count[local_fi] += 1

            num_windows += 1

        # Average probabilities
        prob_count = np.maximum(prob_count, 1)
        avg_probs = prob_sum / prob_count[:, None]  # [n_frames, 3]

        # Shot probability = P(near) + P(far)
        shot_probs = avg_probs[:, 1] + avg_probs[:, 2]
        near_probs = avg_probs[:, 1]
        far_probs = avg_probs[:, 2]
        frame_indices = np.arange(rally_start, rally_start + n_frames)

        # Find peaks
        rally_shots = find_shot_peaks(
            shot_probs, frame_indices, near_probs, far_probs,
            min_distance_frames=min_shot_distance_frames,
            threshold=shot_threshold,
        )

        # Assign shot indices and determine serves
        for si, shot in enumerate(rally_shots):
            global_shot_idx += 1
            shot["global_idx"] = global_shot_idx
            shot["rally_idx"] = rally_idx
            shot["shot_idx"] = si + 1
            shot["is_serve"] = (si == 0)  # first shot in rally is serve
            shot["contact_sec"] = round(shot["contact_frame"] / fps, 2)

            # Clip range: center window on contact frame
            half_win = window_size // 2
            shot["clip_start_frame"] = max(rally_start, shot["contact_frame"] - half_win)
            shot["clip_end_frame"] = min(rally_end, shot["contact_frame"] + half_win)

        all_shots.extend(rally_shots)

        shot_str = ", ".join(f"{s['player']}@f{s['contact_frame']}({s['confidence']:.0%})"
                            for s in rally_shots)
        print(f"    {len(rally_shots)} shots detected: {shot_str}")
        print(f"    ({num_windows} windows processed)")

    # Release videos
    cap_raw.release()
    if cap_near:
        cap_near.release()
    if cap_far:
        cap_far.release()

    # Compare with ground truth
    gt_comparison = None
    if ground_truth_path and os.path.exists(ground_truth_path):
        gt_comparison = compare_with_ground_truth(all_shots, ground_truth_path, fps)

    # Build output
    output = {
        "metadata": {
            "video": str(Path(raw_video).name),
            "fps": fps,
            "total_frames": total_frames,
            "model": str(model_path),
            "rallies_source": str(rallies_path),
            "window_size": window_size,
            "stride": stride,
            "min_shot_distance_sec": min_shot_distance_sec,
            "shot_threshold": shot_threshold,
            "source": "vjepa2_phase4b",
        },
        "shots": all_shots,
        "summary": {
            "total_shots": len(all_shots),
            "shots_per_rally": {},
            "by_player": {"near": 0, "far": 0},
            "avg_confidence": 0,
        },
    }

    # Compute summary
    for shot in all_shots:
        ri = shot["rally_idx"]
        output["summary"]["shots_per_rally"][str(ri)] = output["summary"]["shots_per_rally"].get(str(ri), 0) + 1
        output["summary"]["by_player"][shot["player"]] += 1

    if all_shots:
        output["summary"]["avg_confidence"] = round(
            sum(s["confidence"] for s in all_shots) / len(all_shots), 4
        )

    if gt_comparison:
        output["ground_truth_comparison"] = gt_comparison

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    # Print summary
    print(f"\n{'='*60}")
    print(f"Shot Detection Complete")
    print(f"{'='*60}")
    print(f"\n  Total shots: {len(all_shots)}")
    print(f"  By player: near={output['summary']['by_player']['near']}, "
          f"far={output['summary']['by_player']['far']}")
    print(f"  Avg confidence: {output['summary']['avg_confidence']}")
    print(f"  Output: {output_path}")


def compare_with_ground_truth(predicted_shots: list, gt_path: str, fps: float,
                               tolerance_frames: int = 10) -> dict:
    """
    Compare detected shots with ground truth.

    A predicted shot matches a GT shot if:
      - Contact frames are within tolerance_frames of each other
      - Player assignment matches (optional)
    """
    with open(gt_path) as f:
        gt = json.load(f)

    # Extract all GT shots
    gt_shots = []
    for seg in gt["segments"]:
        if seg["type"] != "rally":
            continue
        for shot in seg.get("shots", []):
            # Estimate contact frame as midpoint of clip
            contact = (shot["clip_start_frame"] + shot["clip_end_frame"]) // 2
            gt_shots.append({
                "contact_frame": contact,
                "player": shot["player"],
                "shot_type": shot["shot_type"],
                "rally_idx": seg["idx"],
            })

    # Match predicted → GT
    matched_gt = set()
    matched_pred = set()
    correct_player = 0

    for pi, pred in enumerate(predicted_shots):
        best_dist = float("inf")
        best_gi = -1

        for gi, gt_shot in enumerate(gt_shots):
            if gi in matched_gt:
                continue
            dist = abs(pred["contact_frame"] - gt_shot["contact_frame"])
            if dist < best_dist and dist <= tolerance_frames:
                best_dist = dist
                best_gi = gi

        if best_gi >= 0:
            matched_pred.add(pi)
            matched_gt.add(best_gi)
            if pred["player"] == gt_shots[best_gi]["player"]:
                correct_player += 1

    tp = len(matched_pred)
    fp = len(predicted_shots) - tp
    fn = len(gt_shots) - len(matched_gt)

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)
    player_acc = correct_player / max(tp, 1)

    result = {
        "tolerance_frames": tolerance_frames,
        "gt_shots": len(gt_shots),
        "predicted_shots": len(predicted_shots),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "player_accuracy": round(player_acc, 4),
    }

    print(f"\n  Ground Truth Comparison (tolerance={tolerance_frames} frames):")
    print(f"    GT shots: {len(gt_shots)}, Predicted: {len(predicted_shots)}")
    print(f"    TP={tp}, FP={fp}, FN={fn}")
    print(f"    P={precision:.1%} R={recall:.1%} F1={f1:.2f}")
    print(f"    Player accuracy: {player_acc:.1%} ({correct_player}/{tp})")

    return result


# ═══ MAIN ═══

def main():
    parser = argparse.ArgumentParser(description="V-JEPA 2 shot moment detection")
    parser.add_argument("--rallies", required=True, help="Rally boundaries JSON (from Phase 2, 4A, or GT)")
    parser.add_argument("--raw-video", required=True)
    parser.add_argument("--near-video", default="")
    parser.add_argument("--far-video", default="")
    parser.add_argument("--model", required=True, help="Trained shot detection probe")
    parser.add_argument("--output", default="shots_ai.json")
    parser.add_argument("--ground-truth", help="ground_truth.json for comparison")
    parser.add_argument("--window-size", type=int, default=16)
    parser.add_argument("--stride", type=int, default=2, help="Fine stride for precise detection")
    parser.add_argument("--frame-size", type=int, default=224)
    parser.add_argument("--min-shot-distance", type=float, default=0.5, help="Min seconds between shots")
    parser.add_argument("--shot-threshold", type=float, default=0.5, help="Min P(shot) to detect")
    args = parser.parse_args()

    run_inference(
        rallies_path=args.rallies,
        raw_video=args.raw_video,
        near_video=args.near_video,
        far_video=args.far_video,
        model_path=args.model,
        output_path=args.output,
        ground_truth_path=args.ground_truth,
        window_size=args.window_size,
        stride=args.stride,
        frame_size=args.frame_size,
        min_shot_distance_sec=args.min_shot_distance,
        shot_threshold=args.shot_threshold,
    )


if __name__ == "__main__":
    main()
