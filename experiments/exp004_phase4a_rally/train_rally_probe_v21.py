"""
train_rally_probe_v21.py — Train V-JEPA 2.1 probe for rally vs break detection (exp004).

Identical to phase4/phase4a_rally_detection/train_rally_probe.py EXCEPT:
  - Encoder: VJEPAEncoder21 (384×384, dense-loss checkpoint from vjepa2.1)
  - Input resize: 384×384 (not 224×224)
  - Token count per view: 4608 (not 1568)

Run both and compare with compare_results.py to decide which encoder to promote.

Usage:
    conda run -n vjepa2.1 python experiments/exp004_phase4a_rally/train_rally_probe_v21.py \\
        --data phase4/phase4a_rally_detection/datasets/merged/rally_windows.json \\
        --output-dir experiments/exp004_phase4a_rally/runs/rally_v21/ \\
        --epochs 30 --batch-size 4

    # Then compare:
    conda run -n vjepa2 python experiments/exp004_phase4a_rally/compare_results.py
"""

import sys
import os
import json
import argparse
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
PROLENS_ROOT  = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXP003_DIR    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "exp003_vjepa21")
PHASE4A_DIR   = os.path.join(PROLENS_ROOT, "phase4", "phase4a_rally_detection")

sys.path.insert(0, PROLENS_ROOT)
sys.path.insert(0, EXP003_DIR)          # VJEPAEncoder21 + encoder_v21.py
sys.path.insert(0, "/home/ubuntu/vjepa2.1")  # src/

from encoder_v21 import VJEPAEncoder21  # reuse from exp003

# ── Re-use dataset + training machinery from the main phase4a script ──────────
import importlib.util

_prod_path = os.path.join(PHASE4A_DIR, "train_rally_probe.py")
spec = importlib.util.spec_from_file_location("train_rally_probe", _prod_path)
_prod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(_prod)

AttentiveProbe    = _prod.AttentiveProbe
MultiViewFusion   = _prod.MultiViewFusion
RallyWindowDataset = _prod.RallyWindowDataset
collate_fn        = _prod.collate_fn
train_one_epoch   = _prod.train_one_epoch
evaluate          = _prod.evaluate

import torch
from torch.utils.data import DataLoader


def parse_args():
    parser = argparse.ArgumentParser(description="Train V-JEPA 2.1 rally/break probe (exp004)")
    parser.add_argument("--data",          required=True, help="rally_windows.json")
    parser.add_argument("--output-dir",    required=True, help="Output directory")
    parser.add_argument("--encoder-ckpt",  default=None,
                        help="Path to V-JEPA 2.1 checkpoint "
                             "(default: /home/ubuntu/vjepa2.1/checkpoints/vjepa2_1_vitl_dist_vitG_384.pt)")
    parser.add_argument("--epochs",        type=int,   default=30)
    parser.add_argument("--batch-size",    type=int,   default=4)
    parser.add_argument("--lr",            type=float, default=5e-4)
    parser.add_argument("--frame-size",    type=int,   default=384,
                        help="V-JEPA 2.1 expects 384×384 input")
    parser.add_argument("--val-ratio",     type=float, default=0.15)
    return parser.parse_args()


def main():
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("[Train Rally Probe — V-JEPA 2.1 (exp004)]")
    print(f"  Device:     {device}")
    print(f"  Data:       {args.data}")
    print(f"  Frame size: {args.frame_size}×{args.frame_size} (V-JEPA 2.1)")
    print(f"  Epochs:     {args.epochs}  Batch: {args.batch_size}")

    # Dataset — same class, frame_size=384
    print("\n[Dataset]")
    train_ds = RallyWindowDataset(args.data, "train", args.val_ratio, args.frame_size)
    val_ds   = RallyWindowDataset(args.data, "val",   args.val_ratio, args.frame_size)

    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=2, collate_fn=collate_fn, pin_memory=True)
    val_dl   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                          num_workers=2, collate_fn=collate_fn, pin_memory=True)

    # Model — V-JEPA 2.1 encoder, same probe + fusion
    print("\n[Model]")
    encoder = VJEPAEncoder21(pretrained_path=args.encoder_ckpt).to(device)
    fusion  = MultiViewFusion().to(device)
    probe   = AttentiveProbe(embed_dim=encoder.embed_dim, num_classes=2).to(device)

    total_params = sum(p.numel() for p in probe.parameters() if p.requires_grad)
    print(f"  Encoder:  V-JEPA 2.1 ViT-L (FROZEN)")
    print(f"  Probe:    binary rally/break, {total_params:,} trainable params")

    optimizer = torch.optim.AdamW(probe.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Training loop
    print("\n[Training]")
    best_val_f1 = 0.0
    best_epoch  = 0
    log = []

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(
            encoder, fusion, probe, train_dl, optimizer, device)
        val = evaluate(encoder, fusion, probe, val_dl, device)
        scheduler.step()

        log.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "train_acc":  round(train_acc,  6),
            "val_loss":      round(val["loss"],      6),
            "val_acc":       round(val["accuracy"],  6),
            "val_precision": round(val["precision"], 6),
            "val_recall":    round(val["recall"],    6),
            "val_f1":        round(val["f1"],        6),
        })

        marker = ""
        if val["f1"] > best_val_f1:
            best_val_f1 = val["f1"]
            best_epoch  = epoch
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
    with open(out / "training_log.json", "w") as f:
        json.dump({"config": vars(args), "log": log}, f, indent=2)

    # Save final checkpoint
    torch.save({
        "epoch": args.epochs,
        "probe_state": probe.state_dict(),
        "args": vars(args),
    }, out / "final.pt")

    print(f"\n{'='*60}")
    print(f"Training Complete — V-JEPA 2.1")
    print(f"{'='*60}")
    print(f"  Best epoch: {best_epoch} (F1={best_val_f1:.2f})")
    print(f"  Saved: {out}/best.pt, {out}/final.pt, {out}/training_log.json")


if __name__ == "__main__":
    main()
