#!/usr/bin/env python3
"""
train_court_keypoints.py — Fine-tune YOLO11m-pose for court keypoint detection.

Usage:
    python train_court_keypoints.py \
        --data dataset/data.yaml \
        --epochs 100 \
        --batch 8 \
        --imgsz 640

    # Resume training
    python train_court_keypoints.py \
        --data dataset/data.yaml \
        --resume runs/court_kp/weights/last.pt
"""

import argparse
import os
import sys


def main():
    parser = argparse.ArgumentParser(description="Train YOLO11-pose for court keypoints")
    parser.add_argument("--data", required=True, help="Path to data.yaml")
    parser.add_argument("--model", default="yolo11m-pose.pt", help="Base model (default: yolo11m-pose.pt)")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--name", default="court_kp", help="Run name")
    parser.add_argument("--resume", default=None, help="Resume from checkpoint")
    parser.add_argument("--patience", type=int, default=20, help="Early stopping patience")
    parser.add_argument("--device", default="0", help="CUDA device")
    parser.add_argument("--project", default="runs", help="Project directory")
    args = parser.parse_args()

    # Check ultralytics version
    try:
        from ultralytics import YOLO
        import ultralytics
        print(f"Ultralytics version: {ultralytics.__version__}")
    except ImportError:
        print("ERROR: ultralytics not installed.")
        print("Run: pip install ultralytics --break-system-packages")
        sys.exit(1)

    # Verify data.yaml exists
    if not os.path.exists(args.data):
        print(f"ERROR: data.yaml not found at {args.data}")
        sys.exit(1)

    print(f"\n{'='*60}")
    print(f"  YOLO11 Court Keypoint Training")
    print(f"{'='*60}")
    print(f"  Model:    {args.resume or args.model}")
    print(f"  Data:     {args.data}")
    print(f"  Epochs:   {args.epochs}")
    print(f"  Batch:    {args.batch}")
    print(f"  ImgSize:  {args.imgsz}")
    print(f"  Device:   {args.device}")
    print(f"  Patience: {args.patience}")
    print(f"{'='*60}\n")

    if args.resume:
        print(f"Resuming from {args.resume}")
        model = YOLO(args.resume)
        results = model.train(
            resume=True,
        )
    else:
        model = YOLO(args.model)
        results = model.train(
            data=args.data,
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            device=args.device,
            project=args.project,
            name=args.name,
            patience=args.patience,

            # Augmentation settings tuned for court detection
            hsv_h=0.015,        # slight hue variation (different lighting)
            hsv_s=0.3,          # saturation variation
            hsv_v=0.3,          # brightness variation
            degrees=2.0,        # very slight rotation (camera isn't perfectly level)
            translate=0.05,     # slight translation
            scale=0.2,          # scale variation
            fliplr=0.5,         # horizontal flip (with flip_idx from data.yaml)
            flipud=0.0,         # no vertical flip (camera is always right-side up)
            mosaic=0.5,         # mosaic augmentation (helpful for small datasets)
            mixup=0.1,          # slight mixup

            # Training settings
            optimizer="AdamW",
            lr0=0.001,
            lrf=0.01,
            weight_decay=0.0005,
            warmup_epochs=5,
            cos_lr=True,

            # Saving
            save=True,
            save_period=10,     # save checkpoint every 10 epochs
            plots=True,
            verbose=True,
        )

    print(f"\n{'='*60}")
    print(f"  ✅ Training complete!")
    print(f"  Best model: {args.project}/{args.name}/weights/best.pt")
    print(f"  Last model: {args.project}/{args.name}/weights/last.pt")
    print(f"{'='*60}")

    # Run validation
    print("\nRunning validation on best model...")
    best_model = YOLO(f"{args.project}/{args.name}/weights/best.pt")
    metrics = best_model.val(data=args.data, device=args.device)

    print(f"\n  Validation Results:")
    print(f"  mAP50 (box): {metrics.box.map50:.4f}")
    print(f"  mAP50 (pose): {metrics.pose.map50:.4f}")
    print(f"  mAP50-95 (pose): {metrics.pose.map:.4f}")


if __name__ == "__main__":
    main()
