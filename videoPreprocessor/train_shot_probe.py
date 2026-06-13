"""
train_shot_probe.py — V-JEPA 2 multi-head probe training for badminton shot classification.

Architecture:
  V-JEPA 2 Encoder (FROZEN) → 5 AttentiveClassifier probe heads (TRAINABLE)
  
  3 input views per clip:
    raw  → full frame (rally context, shuttle trajectory)
    near → near player crop (biomechanics)
    far  → far player crop (biomechanics)

  5 independent probe heads:
    Head 1: shot_type  (12-class)  — clear, smash, drop, net_shot, etc.
    Head 2: technique  (2-class)   — forehand, backhand
    Head 3: direction  (3-class)   — straight, cross, body
    Head 4: width      (2-class)   — normal, wide
    Head 5: court_side (2-class)   — even, odd

Usage:
    python train_shot_probe.py \
        --labels clips/labels.json \
        --clips-dir clips/ \
        --output-dir runs/shot_v1/ \
        --epochs 50 \
        --frames-per-clip 16

Requires:
    - V-JEPA 2 pretrained weights (vit_large_rope)
    - clips/ directory with raw/, near/, far/ subdirectories
    - labels.json from clip_extractor_gt.py
"""

import json
import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import cv2


# ═══ LABEL ENCODING ═══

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

# Build label-to-index maps
LABEL_TO_IDX = {}
for head, classes in LABEL_HEADS.items():
    LABEL_TO_IDX[head] = {c: i for i, c in enumerate(classes)}


# ═══ DATASET ═══

class ShotClipDataset(Dataset):
    """
    Dataset that loads 3-view clips (raw, near, far) and multi-head labels.
    
    Each sample returns:
        frames_raw:  [T, C, H, W] tensor from raw video clip
        frames_near: [T, C, H, W] tensor from near player crop
        frames_far:  [T, C, H, W] tensor from far player crop
        labels: dict of {head_name: class_index} for each probe head
    """
    
    def __init__(self, labels_path: str, clips_dir: str, frames_per_clip: int = 16,
                 frame_size: int = 224, split: str = "train", val_ratio: float = 0.2):
        with open(labels_path) as f:
            data = json.load(f)
        
        self.clips_dir = Path(clips_dir)
        self.frames_per_clip = frames_per_clip
        self.frame_size = frame_size
        
        # Split into train/val
        all_clips = data["clips"]
        random.seed(42)
        indices = list(range(len(all_clips)))
        random.shuffle(indices)
        split_idx = int(len(indices) * (1 - val_ratio))
        
        if split == "train":
            self.clips = [all_clips[i] for i in indices[:split_idx]]
        else:
            self.clips = [all_clips[i] for i in indices[split_idx:]]
        
        print(f"  [{split}] {len(self.clips)} clips")
    
    def __len__(self):
        return len(self.clips)
    
    def _load_clip_frames(self, clip_path: str) -> torch.Tensor:
        """Load video clip, sample frames_per_clip frames uniformly."""
        full_path = self.clips_dir / clip_path
        
        if not full_path.exists():
            # Return zeros if clip missing
            return torch.zeros(self.frames_per_clip, 3, self.frame_size, self.frame_size)
        
        cap = cv2.VideoCapture(str(full_path))
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            # BGR to RGB, resize, normalize to [0, 1]
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (self.frame_size, self.frame_size))
            frame = frame.astype(np.float32) / 255.0
            frames.append(frame)
        cap.release()
        
        if len(frames) == 0:
            return torch.zeros(self.frames_per_clip, 3, self.frame_size, self.frame_size)
        
        # Sample frames_per_clip frames uniformly
        total = len(frames)
        if total >= self.frames_per_clip:
            indices = np.linspace(0, total - 1, self.frames_per_clip, dtype=int)
        else:
            # Repeat last frame if clip is too short
            indices = list(range(total)) + [total - 1] * (self.frames_per_clip - total)
        
        sampled = [frames[i] for i in indices]
        tensor = torch.from_numpy(np.stack(sampled))  # [T, H, W, C]
        tensor = tensor.permute(0, 3, 1, 2)  # [T, C, H, W]
        
        return tensor
    
    def __getitem__(self, idx):
        clip = self.clips[idx]
        
        # Load 3 views
        frames_raw = self._load_clip_frames(clip["clips"]["raw"] or "")
        frames_near = self._load_clip_frames(clip["clips"]["near"] or "")
        frames_far = self._load_clip_frames(clip["clips"]["far"] or "")
        
        # Encode labels
        labels = {}
        for head in LABEL_HEADS:
            val = clip.get(head, None)
            if val and val in LABEL_TO_IDX[head]:
                labels[head] = LABEL_TO_IDX[head][val]
            else:
                labels[head] = -1  # missing label
        
        return frames_raw, frames_near, frames_far, labels


def collate_fn(batch):
    """Custom collate to handle dict labels."""
    raws, nears, fars, label_dicts = zip(*batch)
    
    raws = torch.stack(raws)
    nears = torch.stack(nears)
    fars = torch.stack(fars)
    
    labels = {}
    for head in LABEL_HEADS:
        labels[head] = torch.tensor([d[head] for d in label_dicts], dtype=torch.long)
    
    return raws, nears, fars, labels


# ═══ ATTENTIVE CLASSIFIER PROBE ═══

class AttentiveProbe(nn.Module):
    """
    Attention-pooled probe head for a single classification task.
    
    Takes encoder features [B, T*N, D] → attention pool → MLP → [B, num_classes]
    Same architecture as the serve classifier probe.
    """
    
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
        """x: [B, T*N, D] → [B, num_classes]"""
        B = x.shape[0]
        q = self.query.expand(B, -1, -1)
        attended, _ = self.attention(q, x, x)  # [B, 1, D]
        return self.mlp(attended.squeeze(1))


class MultiHeadProbe(nn.Module):
    """
    5 independent probe heads sharing the same frozen encoder features.
    
    Each head has its own AttentiveProbe with separate attention and MLP.
    """
    
    def __init__(self, embed_dim: int):
        super().__init__()
        self.heads = nn.ModuleDict({
            head: AttentiveProbe(embed_dim, len(classes))
            for head, classes in LABEL_HEADS.items()
        })
    
    def forward(self, features):
        """features: [B, T*N, D] → dict of {head: [B, num_classes]}"""
        return {head: probe(features) for head, probe in self.heads.items()}


class MultiViewFusion(nn.Module):
    """
    Fuses features from 3 views (raw, near, far) by concatenation along token dim.
    
    Each view produces [B, T*N, D] tokens from V-JEPA 2 encoder.
    Fusion: concatenate → [B, 3*T*N, D]
    
    This lets attention in probe heads attend across all 3 views.
    """
    
    def forward(self, feat_raw, feat_near, feat_far):
        return torch.cat([feat_raw, feat_near, feat_far], dim=1)


# ═══ ENCODER WRAPPER ═══

class VJEPAEncoder(nn.Module):
    """
    Wrapper around V-JEPA 2 ViT-L encoder for feature extraction.
    
    Source: /home/ubuntu/vjepa2/src/models/vision_transformer.py
    Checkpoint: /home/ubuntu/vjepa2/checkpoints/vitl.pt
    Encoder keys prefix: module.backbone.*
    embed_dim: 1024 (ViT-L)
    patch_embed: [1024, 3, 2, 16, 16] (temporal=2, spatial=16x16)
    
    Loads pretrained weights, freezes all parameters.
    Input: [B, T, C, H, W] video tensor
    Output: [B, T', D] feature tokens (T' depends on temporal downsampling)
    """
    
    def __init__(self, pretrained_path: str = None):
        super().__init__()
        
        # Add V-JEPA 2 root to path (imports use "from src.models...")
        import sys
        vjepa_root = "/home/ubuntu/vjepa2"
        if vjepa_root not in sys.path:
            sys.path.insert(0, vjepa_root)
        
        try:
            from src.models.vision_transformer import vit_large as build_vit_large
            
            # Build ViT-L with RoPE (matching checkpoint)
            self.encoder = build_vit_large(
                img_size=224,
                patch_size=16,
                num_frames=16,
                tubelet_size=2,
                uniform_power=True,
                use_sdpa=True,
                use_SiLU=False,
                tight_SiLU=True,
                use_rope=True,
            )
            self.embed_dim = 1024
            self.is_dummy = False
            
            # Load pretrained weights
            ckpt_path = pretrained_path or "/home/ubuntu/vjepa2/checkpoints/vitl.pt"
            if os.path.exists(ckpt_path):
                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                encoder_state = ckpt.get("encoder", ckpt)
                
                # Strip "module.backbone." prefix from checkpoint keys
                cleaned = {}
                for k, v in encoder_state.items():
                    new_key = k
                    if new_key.startswith("module.backbone."):
                        new_key = new_key[len("module.backbone."):]
                    elif new_key.startswith("module."):
                        new_key = new_key[len("module."):]
                    cleaned[new_key] = v
                
                missing, unexpected = self.encoder.load_state_dict(cleaned, strict=False)
                print(f"  Loaded V-JEPA 2 ViT-L from {ckpt_path}")
                if missing:
                    print(f"    Missing keys: {len(missing)} (e.g., {missing[:3]})")
                if unexpected:
                    print(f"    Unexpected keys: {len(unexpected)} (e.g., {unexpected[:3]})")
            else:
                print(f"  WARNING: Checkpoint not found at {ckpt_path}. Using random weights.")
            
            # Freeze encoder
            for p in self.encoder.parameters():
                p.requires_grad = False
            self.encoder.eval()
            
            print(f"  V-JEPA 2 encoder: ViT-L, embed_dim={self.embed_dim}, FROZEN")
            
        except Exception as e:
            print(f"  WARNING: Failed to load V-JEPA 2: {e}")
            print(f"  Using dummy encoder for pipeline testing.")
            self.embed_dim = 1024
            self.is_dummy = True
    
    @torch.no_grad()
    def forward(self, x):
        """
        x: [B, T, C, H, W]
        returns: [B, N, D] where N = num output tokens
        """
        if self.is_dummy:
            B, T, C, H, W = x.shape
            # Dummy: project flattened frames
            x_flat = x.mean(dim=(3, 4))  # [B, T, C]
            return torch.randn(B, T, self.embed_dim, device=x.device)
        
        # V-JEPA 2 expects [B, C, T, H, W]
        x = x.permute(0, 2, 1, 3, 4)  # [B, T, C, H, W] → [B, C, T, H, W]
        features = self.encoder(x)  # output shape depends on model
        
        # Handle different output formats
        if isinstance(features, (list, tuple)):
            features = features[-1]  # take last layer
        
        # Ensure [B, N, D] format
        if features.dim() == 4:
            B, N, T_out, D = features.shape
            features = features.reshape(B, N * T_out, D)
        
        return features


# ═══ TRAINING ═══

def train_one_epoch(encoder, fusion, probe, dataloader, optimizer, device, epoch):
    probe.train()
    total_loss = 0
    head_correct = {h: 0 for h in LABEL_HEADS}
    head_total = {h: 0 for h in LABEL_HEADS}
    
    for batch_idx, (raws, nears, fars, labels) in enumerate(dataloader):
        raws = raws.to(device)
        nears = nears.to(device)
        fars = fars.to(device)
        
        # Encode all 3 views (frozen)
        with torch.no_grad():
            feat_raw = encoder(raws)
            feat_near = encoder(nears)
            feat_far = encoder(fars)
        
        # Fuse views
        fused = fusion(feat_raw, feat_near, feat_far)
        
        # Multi-head predictions
        preds = probe(fused)
        
        # Multi-task loss
        loss = torch.tensor(0.0, device=device)
        num_heads = 0
        
        for head in LABEL_HEADS:
            target = labels[head].to(device)
            mask = target >= 0  # skip missing labels
            if mask.sum() == 0:
                continue
            
            head_loss = F.cross_entropy(preds[head][mask], target[mask])
            loss = loss + head_loss
            num_heads += 1
            
            # Accuracy
            pred_cls = preds[head][mask].argmax(dim=1)
            head_correct[head] += (pred_cls == target[mask]).sum().item()
            head_total[head] += mask.sum().item()
        
        if num_heads > 0:
            loss = loss / num_heads
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    avg_loss = total_loss / max(len(dataloader), 1)
    accs = {h: head_correct[h] / max(head_total[h], 1) for h in LABEL_HEADS}
    
    return avg_loss, accs


@torch.no_grad()
def evaluate(encoder, fusion, probe, dataloader, device):
    probe.eval()
    total_loss = 0
    head_correct = {h: 0 for h in LABEL_HEADS}
    head_total = {h: 0 for h in LABEL_HEADS}
    
    for raws, nears, fars, labels in dataloader:
        raws = raws.to(device)
        nears = nears.to(device)
        fars = fars.to(device)
        
        feat_raw = encoder(raws)
        feat_near = encoder(nears)
        feat_far = encoder(fars)
        fused = fusion(feat_raw, feat_near, feat_far)
        preds = probe(fused)
        
        loss = torch.tensor(0.0, device=device)
        num_heads = 0
        
        for head in LABEL_HEADS:
            target = labels[head].to(device)
            mask = target >= 0
            if mask.sum() == 0:
                continue
            loss = loss + F.cross_entropy(preds[head][mask], target[mask])
            num_heads += 1
            pred_cls = preds[head][mask].argmax(dim=1)
            head_correct[head] += (pred_cls == target[mask]).sum().item()
            head_total[head] += mask.sum().item()
        
        if num_heads > 0:
            loss = loss / num_heads
        total_loss += loss.item()
    
    avg_loss = total_loss / max(len(dataloader), 1)
    accs = {h: head_correct[h] / max(head_total[h], 1) for h in LABEL_HEADS}
    return avg_loss, accs


def main():
    parser = argparse.ArgumentParser(description="Train V-JEPA 2 multi-head shot probe")
    parser.add_argument("--labels", required=True, help="labels.json from clip extractor")
    parser.add_argument("--clips-dir", required=True, help="clips/ directory")
    parser.add_argument("--output-dir", default="runs/shot_v1/", help="Output directory")
    parser.add_argument("--encoder-weights", default="/home/ubuntu/vjepa2/checkpoints/vitl.pt",
                        help="Path to V-JEPA 2 pretrained weights")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--frames-per-clip", type=int, default=16)
    parser.add_argument("--frame-size", type=int, default=224)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    args = parser.parse_args()
    
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Train Shot Probe]")
    print(f"  Device: {device}")
    print(f"  Labels: {args.labels}")
    print(f"  Clips: {args.clips_dir}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Frames per clip: {args.frames_per_clip}")
    print(f"  Frame size: {args.frame_size}")
    
    # Dataset
    print(f"\n[Dataset]")
    train_ds = ShotClipDataset(args.labels, args.clips_dir, args.frames_per_clip,
                                args.frame_size, split="train", val_ratio=args.val_ratio)
    val_ds = ShotClipDataset(args.labels, args.clips_dir, args.frames_per_clip,
                              args.frame_size, split="val", val_ratio=args.val_ratio)
    
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=2, collate_fn=collate_fn, pin_memory=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=2, collate_fn=collate_fn, pin_memory=True)
    
    # Model
    print(f"\n[Model]")
    encoder = VJEPAEncoder(pretrained_path=args.encoder_weights).to(device)
    fusion = MultiViewFusion().to(device)
    probe = MultiHeadProbe(embed_dim=encoder.embed_dim).to(device)
    
    total_params = sum(p.numel() for p in probe.parameters() if p.requires_grad)
    print(f"  Encoder embed_dim: {encoder.embed_dim}")
    print(f"  Probe heads: {list(LABEL_HEADS.keys())}")
    print(f"  Probe classes: {[len(v) for v in LABEL_HEADS.values()]}")
    print(f"  Trainable params: {total_params:,}")
    
    optimizer = torch.optim.AdamW(probe.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    # Training loop
    print(f"\n[Training]")
    best_val_loss = float("inf")
    best_epoch = 0
    log = []

    for epoch in range(1, args.epochs + 1):
        train_loss, train_accs = train_one_epoch(
            encoder, fusion, probe, train_dl, optimizer, device, epoch
        )
        val_loss, val_accs = evaluate(encoder, fusion, probe, val_dl, device)
        scheduler.step()
        
        # Print progress
        acc_str = " | ".join(f"{h[:4]}:{train_accs[h]:.0%}" for h in LABEL_HEADS)
        val_str = " | ".join(f"{h[:4]}:{val_accs[h]:.0%}" for h in LABEL_HEADS)
        
        marker = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            marker = " ← best"
            # Save best model
            torch.save({
                "epoch": epoch,
                "probe_state": probe.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_accs": train_accs,
                "val_accs": val_accs,
                "label_heads": LABEL_HEADS,
                "label_to_idx": LABEL_TO_IDX,
                "args": vars(args),
            }, out / "best.pt")
        
        log.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_acc": val_accs.get("shot_type", 0.0),
        })

        print(f"  Ep {epoch:3d}/{args.epochs} | "
              f"train_loss={train_loss:.4f} [{acc_str}] | "
              f"val_loss={val_loss:.4f} [{val_str}]{marker}")
    
    # Save training log (for compare_results.py)
    with open(out / "training_log.json", "w") as f:
        json.dump({"config": vars(args), "log": log}, f, indent=2)

    # Save final model
    torch.save({
        "epoch": args.epochs,
        "probe_state": probe.state_dict(),
        "label_heads": LABEL_HEADS,
        "label_to_idx": LABEL_TO_IDX,
        "args": vars(args),
    }, out / "final.pt")
    
    print(f"\n{'='*60}")
    print(f"Training Complete")
    print(f"{'='*60}")
    print(f"  Best epoch: {best_epoch} (val_loss={best_val_loss:.4f})")
    print(f"  Models saved: {out}/best.pt, {out}/final.pt")
    print(f"\n  Label heads:")
    for head, classes in LABEL_HEADS.items():
        print(f"    {head}: {len(classes)} classes → {classes}")


if __name__ == "__main__":
    main()
