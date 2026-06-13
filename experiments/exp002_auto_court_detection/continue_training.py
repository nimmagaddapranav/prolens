"""Continue training from best.pt checkpoint with extended epochs."""
import os
os.environ["WANDB_MODE"] = "disabled"

from ultralytics import YOLO

model = YOLO('runs/court_kp_v13/weights/best.pt')

results = model.train(
    data='dataset/data.yaml',
    epochs=300,
    batch=8,
    imgsz=640,
    device='0',
    project='runs',
    name='court_kp_continue',
    patience=50,

    # Lower LR since we're continuing from a partly-trained model
    lr0=0.0002,
    lrf=0.01,
    weight_decay=0.0005,
    warmup_epochs=3,
    cos_lr=True,
    optimizer='AdamW',

    # Same augmentation
    hsv_h=0.015, hsv_s=0.3, hsv_v=0.3,
    degrees=2.0, translate=0.05, scale=0.2,
    fliplr=0.5, flipud=0.0,
    mosaic=0.5, mixup=0.1,

    save=True, save_period=10, plots=True, verbose=True,
)

save_dir = results.save_dir
print(f"\n{'='*60}")
print(f"Training complete! Save dir: {save_dir}")

# Final validation
best_pt = os.path.join(save_dir, 'weights', 'best.pt')
print(f"\nRunning final validation on {best_pt}...")
best_model = YOLO(best_pt)
metrics = best_model.val(data='dataset/data.yaml', device='0')
print(f"\nFinal Metrics:")
print(f"  Box  mAP50:    {metrics.box.map50:.4f}")
print(f"  Box  mAP50-95: {metrics.box.map:.4f}")
print(f"  Pose mAP50:    {metrics.pose.map50:.4f}")
print(f"  Pose mAP50-95: {metrics.pose.map:.4f}")
