"""
train_rally_probe.py — Train V-JEPA 2 probe for rally vs break detection.

Architecture:
  3 views (raw + near + far) → V-JEPA 2 ViT-L (FROZEN) → AttentiveProbe (TRAINABLE)
  Binary classification: rally (1) or break (0)

Loads frames on-the-fly from full video files (no pre-extracted clips needed).

Usage:
    python train_rally_probe.py \
        --data datasets/IMG_3525/rally_windows.json \
        --output-dir runs/rally_v1/ \
        --epochs 30 \
        --batch-size 8

    # From merged multi-video dataset
    python train_rally_probe.py \
        --data datasets/merged/rally_windows.json \
        --output-dir runs/rally_v2/ \
        --epochs 30
"""

import json
import argparse
import os
import sys
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import cv2


# ═══ V-JEPA 2 ENCODER ═══

class VJEPAEncoder(nn.Module):
    """Frozen V-JEPA 2 ViT-L encoder. Same as shot classification."""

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
                missing, unexpected = self.encoder.load_state_dict(cleaned, strict=False)
                print(f"  Loaded V-JEPA 2 ViT-L from {ckpt_path}")
                if missing:
                    print(f"    Missing keys: {len(missing)}")
                if unexpected:
                    print(f"    Unexpected keys: {len(unexpected)}")

            for p in self.encoder.parameters():
                p.requires_grad = False
            self.encoder.eval()
            print(f"  V-JEPA 2 encoder: ViT-L, embed_dim={self.embed_dim}, FROZEN")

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


# ═══ PROBE HEAD ═══

class AttentiveProbe(nn.Module):
    """Attention-pooled binary classifier."""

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
    """Concatenate features from 3 views."""
    def forward(self, feat_raw, feat_near, feat_far):
        return torch.cat([feat_raw, feat_near, feat_far], dim=1)


# ═══ DATASET ═══

class RallyWindowDataset(Dataset):
    """
    Dataset that loads sliding windows from full videos on-the-fly.

    Each sample:
      - Reads window_size frames from raw + near + far videos
      - Returns 3 tensors [T, C, H, W] + binary label (0=break, 1=rally)
    """

    def __init__(self, data_path: str, split: str = "train", val_ratio: float = 0.15,
                 frame_size: int = 224):
        with open(data_path) as f:
            data = json.load(f)

        self.frame_size = frame_size
        self.window_size = data["metadata"]["window_size"]

        windows = data["windows"]

        # For merged datasets, video paths are in video_map
        # For single-video datasets, paths are in metadata
        if "video_map" in data:
            self.video_map = data["video_map"]
        else:
            stem = data["metadata"]["source_video"]
            self.video_map = {
                stem: {
                    "raw_video": data["metadata"]["raw_video"],
                    "near_video": data["metadata"]["near_video"],
                    "far_video": data["metadata"]["far_video"],
                }
            }
            # Add source_video to windows if missing
            for w in windows:
                if "source_video" not in w:
                    w["source_video"] = stem

        # Split
        random.seed(42)
        indices = list(range(len(windows)))
        random.shuffle(indices)
        split_idx = int(len(indices) * (1 - val_ratio))

        if split == "train":
            self.windows = [windows[i] for i in indices[:split_idx]]
        else:
            self.windows = [windows[i] for i in indices[split_idx:]]

        # Label encoding
        self.label_map = {"break": 0, "rally": 1}

        # Video capture cache (opened lazily)
        self._caps = {}

        rally_count = sum(1 for w in self.windows if w["label"] == "rally")
        break_count = len(self.windows) - rally_count
        print(f"  [{split}] {len(self.windows)} windows (rally={rally_count}, break={break_count})")

    def _get_cap(self, video_path: str) -> cv2.VideoCapture:
        """Lazily open and cache video captures."""
        if video_path not in self._caps:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                print(f"    WARNING: Cannot open {video_path}")
                return None
            self._caps[video_path] = cap
        return self._caps[video_path]

    def _load_frames(self, video_path: str, start_frame: int) -> torch.Tensor:
        """Load window_size frames from video starting at start_frame."""
        cap = self._get_cap(video_path)
        if cap is None:
            return torch.zeros(self.window_size, 3, self.frame_size, self.frame_size)

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        frames = []
        for _ in range(self.window_size):
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (self.frame_size, self.frame_size))
            frame = frame.astype(np.float32) / 255.0
            frames.append(frame)

        # Pad if too short
        while len(frames) < self.window_size:
            frames.append(frames[-1] if frames else np.zeros((self.frame_size, self.frame_size, 3), dtype=np.float32))

        tensor = torch.from_numpy(np.stack(frames))  # [T, H, W, C]
        return tensor.permute(0, 3, 1, 2)  # [T, C, H, W]

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        w = self.windows[idx]
        start = w["start_frame"]
        source = w["source_video"]
        paths = self.video_map[source]

        raw = self._load_frames(paths["raw_video"], start)
        near = self._load_frames(paths["near_video"], start)
        far = self._load_frames(paths["far_video"], start)

        label = self.label_map[w["label"]]

        return raw, near, far, label

    def __del__(self):
        for cap in self._caps.values():
            cap.release()


def collate_fn(batch):
    raws, nears, fars, labels = zip(*batch)
    return (
        torch.stack(raws),
        torch.stack(nears),
        torch.stack(fars),
        torch.tensor(labels, dtype=torch.long),
    )


# ═══ TRAINING ═══

def train_one_epoch(encoder, fusion, probe, dataloader, optimizer, device):
    probe.train()
    total_loss = 0
    correct = 0
    total = 0

    for raws, nears, fars, labels in dataloader:
        raws = raws.to(device)
        nears = nears.to(device)
        fars = fars.to(device)
        labels = labels.to(device)

        with torch.no_grad():
            feat_raw = encoder(raws)
            feat_near = encoder(nears)
            feat_far = encoder(fars)

        fused = fusion(feat_raw, feat_near, feat_far)
        logits = probe(fused)
        loss = F.cross_entropy(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return total_loss / max(len(dataloader), 1), correct / max(total, 1)


@torch.no_grad()
def evaluate(encoder, fusion, probe, dataloader, device):
    probe.eval()
    total_loss = 0
    correct = 0
    total = 0
    tp = 0  # true positive (rally predicted correctly)
    fp = 0  # false positive
    fn = 0  # false negative

    for raws, nears, fars, labels in dataloader:
        raws = raws.to(device)
        nears = nears.to(device)
        fars = fars.to(device)
        labels = labels.to(device)

        feat_raw = encoder(raws)
        feat_near = encoder(nears)
        feat_far = encoder(fars)
        fused = fusion(feat_raw, feat_near, feat_far)
        logits = probe(fused)

        loss = F.cross_entropy(logits, labels)
        total_loss += loss.item()

        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        # Rally = class 1
        tp += ((preds == 1) & (labels == 1)).sum().item()
        fp += ((preds == 1) & (labels == 0)).sum().item()
        fn += ((preds == 0) & (labels == 1)).sum().item()

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)

    return {
        "loss": total_loss / max(len(dataloader), 1),
        "accuracy": correct / max(total, 1),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def main():
    parser = argparse.ArgumentParser(description="Train V-JEPA 2 rally/break detection probe")
    parser.add_argument("--data", required=True, help="rally_windows.json from prepare_rally_data.py")
    parser.add_argument("--output-dir", default="runs/rally_v1/", help="Output directory")
    parser.add_argument("--encoder-weights", default="/home/ubuntu/vjepa2/checkpoints/vitl.pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--frame-size", type=int, default=224)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[Train Rally Probe]")
    print(f"  Device: {device}")
    print(f"  Data: {args.data}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch_size}")

    # Dataset
    print(f"\n[Dataset]")
    train_ds = RallyWindowDataset(args.data, "train", args.val_ratio, args.frame_size)
    val_ds = RallyWindowDataset(args.data, "val", args.val_ratio, args.frame_size)

    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=2, collate_fn=collate_fn, pin_memory=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=2, collate_fn=collate_fn, pin_memory=True)

    # Model
    print(f"\n[Model]")
    encoder = VJEPAEncoder(pretrained_path=args.encoder_weights).to(device)
    fusion = MultiViewFusion().to(device)
    probe = AttentiveProbe(embed_dim=encoder.embed_dim, num_classes=2).to(device)

    total_params = sum(p.numel() for p in probe.parameters() if p.requires_grad)
    print(f"  Probe: binary (rally/break)")
    print(f"  Trainable params: {total_params:,}")

    optimizer = torch.optim.AdamW(probe.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Training
    print(f"\n[Training]")
    best_val_f1 = 0
    best_epoch = 0
    log = []

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(
            encoder, fusion, probe, train_dl, optimizer, device
        )
        val = evaluate(encoder, fusion, probe, val_dl, device)
        scheduler.step()

        log.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "train_acc": round(train_acc, 6),
            "val_loss": round(val["loss"], 6),
            "val_acc": round(val["accuracy"], 6),
            "val_precision": round(val["precision"], 6),
            "val_recall": round(val["recall"], 6),
            "val_f1": round(val["f1"], 6),
        })

        marker = ""
        if val["f1"] > best_val_f1:
            best_val_f1 = val["f1"]
            best_epoch = epoch
            marker = " ← best"
            torch.save({
                "epoch": epoch,
                "probe_state": probe.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "train_loss": train_loss,
                "val_metrics": val,
                "args": vars(args),
            }, out / "best.pt")

        print(f"  Ep {epoch:3d}/{args.epochs} | "
              f"train_loss={train_loss:.4f} acc={train_acc:.0%} | "
              f"val_loss={val['loss']:.4f} acc={val['accuracy']:.0%} "
              f"P={val['precision']:.0%} R={val['recall']:.0%} F1={val['f1']:.2f}{marker}")

    # Save training log
    import json as _json
    with open(out / "training_log.json", "w") as f:
        _json.dump({"config": vars(args), "log": log}, f, indent=2)

    # Save final
    torch.save({
        "epoch": args.epochs,
        "probe_state": probe.state_dict(),
        "args": vars(args),
    }, out / "final.pt")

    print(f"\n{'='*60}")
    print(f"Training Complete")
    print(f"{'='*60}")
    print(f"  Best epoch: {best_epoch} (F1={best_val_f1:.2f})")
    print(f"  Models saved: {out}/best.pt, {out}/final.pt")


if __name__ == "__main__":
    main()
