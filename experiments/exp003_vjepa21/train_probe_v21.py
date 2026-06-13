"""
train_probe_v21.py — Train ProLens 5-head shot probe using V-JEPA 2.1 encoder.

Identical to videoPreprocessor/train_shot_probe.py EXCEPT:
  - Encoder: VJEPAEncoder21 (384×384, dense-loss checkpoint)
  - Input resize: 384×384 (not 224×224)
  - Token count per view: 4608 (not 1568)

Usage:
    conda run -n vjepa2.1 python experiments/exp003_vjepa21/train_probe_v21.py \
        --labels      videoPreprocessor/clips/labels.json \
        --clips-dir   videoPreprocessor/clips/ \
        --output-dir  videoPreprocessor/runs/shot_v21/ \
        --encoder-ckpt /home/ubuntu/vjepa2.1/checkpoints/vjepa2_1_vitl_dist_vitG_384.pt \
        --epochs 50 --frames-per-clip 16 --batch-size 4
"""

import sys
import os

# Add prolens root to path so production modules are importable
PROLENS_ROOT    = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VJEPA21_ROOT    = "/home/ubuntu/vjepa2.1"
sys.path.insert(0, PROLENS_ROOT)
sys.path.insert(0, VJEPA21_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # encoder_v21.py

from encoder_v21 import VJEPAEncoder21

# ── Re-use everything else from train_shot_probe.py ────────────────────────
import argparse
import json
import importlib
from pathlib import Path

import torch

_prod_path = str(Path(PROLENS_ROOT) / "videoPreprocessor" / "train_shot_probe.py")
spec = importlib.util.spec_from_file_location("train_shot_probe", _prod_path)
_prod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(_prod)

# Pull out the pieces we need
LABEL_HEADS     = _prod.LABEL_HEADS
ShotClipDataset = _prod.ShotClipDataset
collate_fn      = _prod.collate_fn
MultiHeadProbe  = _prod.MultiHeadProbe
MultiViewFusion = _prod.MultiViewFusion
train_one_epoch = _prod.train_one_epoch
evaluate        = _prod.evaluate


def parse_args():
    parser = argparse.ArgumentParser(description="Train V-JEPA 2.1 shot probe (exp003)")
    parser.add_argument("--labels",          required=True)
    parser.add_argument("--clips-dir",       required=True)
    parser.add_argument("--output-dir",      required=True)
    parser.add_argument("--encoder-ckpt",    default=None,
                        help="Path to V-JEPA 2.1 checkpoint "
                             "(default: /home/ubuntu/vjepa2.1/checkpoints/vjepa2_1_vitl_dist_vitG_384.pt)")
    parser.add_argument("--epochs",          type=int,   default=50)
    parser.add_argument("--batch-size",      type=int,   default=4)
    parser.add_argument("--lr",              type=float, default=1e-3)
    parser.add_argument("--weight-decay",    type=float, default=0.05)
    parser.add_argument("--frames-per-clip", type=int,   default=16)
    parser.add_argument("--val-ratio",       type=float, default=0.2)
    parser.add_argument("--seed",            type=int,   default=42)
    return parser.parse_args()


def main():
    args = parse_args()

    torch.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  exp003 — V-JEPA 2.1 Shot Probe Training")
    print(f"{'='*60}")
    print(f"  Labels     : {args.labels}")
    print(f"  Clips dir  : {args.clips_dir}")
    print(f"  Output     : {args.output_dir}")
    print(f"  Encoder    : V-JEPA 2.1 ViT-L @ 384px")
    print(f"  Device     : {device}")
    print(f"  Epochs     : {args.epochs}")
    print(f"  Batch size : {args.batch_size}")

    # ── Dataset (same API as production: file path + split name) ────────────
    print(f"\n[Dataset]")
    train_ds = ShotClipDataset(
        args.labels, args.clips_dir,
        frames_per_clip=args.frames_per_clip,
        frame_size=384,          # V-JEPA 2.1 runs at 384px
        split="train",
        val_ratio=args.val_ratio,
    )
    val_ds = ShotClipDataset(
        args.labels, args.clips_dir,
        frames_per_clip=args.frames_per_clip,
        frame_size=384,
        split="val",
        val_ratio=args.val_ratio,
    )

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=2, collate_fn=collate_fn, pin_memory=True)
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=2, collate_fn=collate_fn, pin_memory=True)

    # ── Model ────────────────────────────────────────────────────────────────
    print(f"\n[Model]")
    encoder = VJEPAEncoder21(pretrained_path=args.encoder_ckpt).to(device)
    fusion  = MultiViewFusion().to(device)
    probe   = MultiHeadProbe(embed_dim=encoder.embed_dim).to(device)

    frozen_params = sum(p.numel() for p in encoder.parameters())
    probe_params  = sum(p.numel() for p in probe.parameters() if p.requires_grad)
    print(f"  Encoder (frozen): {frozen_params/1e6:.1f}M params")
    print(f"  Probe (trainable): {probe_params/1e6:.1f}M params")

    optimizer = torch.optim.AdamW(
        probe.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs)

    # ── Training loop ────────────────────────────────────────────────────────
    print(f"\n[Training]")
    best_val_loss = float("inf")
    best_epoch    = 0
    log           = []

    for epoch in range(1, args.epochs + 1):
        train_loss, train_accs = train_one_epoch(
            encoder, fusion, probe, train_loader, optimizer, device, epoch)
        val_loss, val_accs = evaluate(
            encoder, fusion, probe, val_loader, device)
        scheduler.step()

        val_acc = val_accs.get("shot_type", 0.0)
        log.append({"epoch": epoch, "train_loss": train_loss,
                    "val_loss": val_loss, "val_acc": val_acc})

        acc_str = " | ".join(f"{h[:4]}:{train_accs[h]:.0%}" for h in LABEL_HEADS)
        val_str = " | ".join(f"{h[:4]}:{val_accs[h]:.0%}"   for h in LABEL_HEADS)
        marker  = ""

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch    = epoch
            marker        = " ← best"
            torch.save({
                "epoch":       epoch,
                "probe_state": probe.state_dict(),
                "val_loss":    val_loss,
                "val_acc":     val_acc,
                "label_heads": LABEL_HEADS,
                "args":        vars(args),
            }, output_dir / "best.pt")

        print(f"  Ep {epoch:3d}/{args.epochs} | "
              f"train_loss={train_loss:.4f} [{acc_str}] | "
              f"val_loss={val_loss:.4f} [{val_str}]{marker}")

    # Save final checkpoint + training log
    torch.save({
        "epoch":       args.epochs,
        "probe_state": probe.state_dict(),
        "label_heads": LABEL_HEADS,
        "args":        vars(args),
    }, output_dir / "final.pt")

    with open(output_dir / "training_log.json", "w") as f:
        json.dump({"config": vars(args), "log": log}, f, indent=2)

    print(f"\n{'='*60}")
    print(f"  Training Complete")
    print(f"{'='*60}")
    print(f"  Best epoch : {best_epoch}  (val_loss={best_val_loss:.4f})")
    print(f"  Saved to   : {output_dir}")


if __name__ == "__main__":
    main()
