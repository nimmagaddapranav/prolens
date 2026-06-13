# How To Train YOLO for Court Detection

End-to-end guide for collecting court annotations, building the dataset, and training/deploying the YOLO11m-pose court keypoint detector.

All commands run from `~/vjepa2/prolens/experiments/exp002_auto_court_detection/` unless noted.

---

## What YOLO does in ProLens

```
RAW FRAME (any video)
        │
        ▼
YOLO11m-pose ──────────────────────────────────────────────────
  Input:  one frame (640×640 resized internally)
  Output: bounding box + 22 keypoint (x, y, confidence) pairs
  Class:  "court" (always 1 class)
        │
        ▼
auto_court_detect.py
  - Pick largest bbox detection (= near court)
  - Mirror-complete left-side points from right-side
  - cv2.findHomography (RANSAC) on predicted pixel→meter pairs
        │
        ▼
court_config.json  ←  identical format to manual Phase 0 output
  - homography_pixel_to_court   (3×3)
  - homography_court_to_pixel   (3×3)
  - court_dimensions            (standard BWF meter values)

Phase 1/2/3 never know whether this was auto or manual.
```

---

## Data Sources

Two image pools are merged to train a single model:

```
SOURCE A — Our end-view images (51 annotated)
  Location: raw_data/screenshots/
  Annotation: raw_data/court_keypoint_dataset_v6.json
  Camera: iPhone end-view (same as production)
  Keypoints: 22 always-visible points (court_kp_v6 schema)
  Critical: YOLO must generalise to this view from production

SOURCE B — Roboflow broadcast dataset (1120 images)
  Location: merged_dataset_v6/  (already merged, do not re-download)
  Camera: elevated broadcast-style, full court visible
  Keypoints: same 22-point schema (mapped during build_merged_v6.py)
  Critical: provides volume + visual diversity

MERGED DATASET (ready to use)
  Location: merged_dataset_v6/
  Total: ~1171 images  (51 end-view + 1120 broadcast)
  Split: 80% train / 20% val
  Schema: kpt_shape [22, 3]  (x, y, visibility per point)
  Best trained model: runs/court_kp_v6_fixbbox2/weights/best.pt
                      (or court_kp_v6_fixbbox/ — check repro_eval output)
```

---

## 22-Keypoint Schema (court_kp_v6)

From an end-view camera, these 22 points are reliably visible:

```
Index  Point ID                Court position (meters, x=0 left, y=0 near baseline)
─────  ────────────────────    ─────────────────────────────────────────────────────
  0    net_pole_left           (0.00, 6.70)
  1    net_pole_right          (6.10, 6.70)
  2    short_near_left         (0.00, 4.72)
  3    short_near_right        (6.10, 4.72)
  4    short_near_center       (3.05, 4.72)
  5    short_near_singles_l    (0.46, 4.72)
  6    short_near_singles_r    (5.64, 4.72)
  7    short_far_left          (0.00, 8.68)
  8    short_far_right         (6.10, 8.68)
  9    short_far_center        (3.05, 8.68)
 10    short_far_singles_l     (0.46, 8.68)
 11    short_far_singles_r     (5.64, 8.68)
 12    long_near_left          (0.00, 0.76)
 13    long_near_right         (6.10, 0.76)
 14    long_near_center        (3.05, 0.76)
 15    long_near_singles_l     (0.46, 0.76)
 16    long_near_singles_r     (5.64, 0.76)
 17    long_far_left           (0.00, 12.64)
 18    long_far_right          (6.10, 12.64)
 19    long_far_center         (3.05, 12.64)
 20    far_singles_l           (0.46, 13.40)
 21    far_singles_r           (5.64, 13.40)

NOT included (near baseline invisible from end-view camera):
  near_left, near_right, near_center, near_singles_l/r  ← camera is AT this end
```

---

## Training Flow (full diagram)

```
DATA COLLECTION
─────────────────────────────────────────────────────────────────────────
  Webapp uploads                   Manual screenshots
  ──────────────                   ────────────────────
  Every upload → pipeline runs     Take screenshot from any
  Court setup → user sees          new facility / camera angle
  auto-detection result
  If user corrects it → ✅         Open court_annotator_v6.jsx
  correction saved to              in browser → click 22 points
  training_bank/                   → export → JSON file
    annotations/{job_id}_court.json
    images/{job_id}_median.jpg

  Currently: 3 corrections saved   Currently: 51 screenshots

─────────────────────────────────────────────────────────────────────────
STEP 1 · COLLECT ≥100 ANNOTATIONS  (passive — just keep using the app)
─────────────────────────────────────────────────────────────────────────

  Check current count:
  ls training_bank/annotations/ | wc -l

  Target: 100+ before retraining. Every manual court correction = 1 sample.
  The more facility types and camera angles, the better.

─────────────────────────────────────────────────────────────────────────
STEP 2 · BUILD YOLO DATASET FROM TRAINING BANK
─────────────────────────────────────────────────────────────────────────

  2a. Convert webapp bank annotations → YOLO label format:
  ──────────────────────────────────────────────────────────
  conda run -n vjepa2 python setup_dataset.py \
      --json    training_bank/annotations/ \
      --images  training_bank/images/ \
      --output  training_bank_dataset/ \
      --val-split 0.2

  Output:
    training_bank_dataset/
      images/train/*.jpg
      images/val/*.jpg
      labels/train/*.txt   ← YOLO format: cls cx cy w h kp1x kp1y kp1v ...
      labels/val/*.txt
      data.yaml

  2b. Merge with existing merged_dataset_v6/ (our 51 + Roboflow 1120):
  ──────────────────────────────────────────────────────────────────────
  # NOTE: build_training_bank.py does not yet exist — do this manually:

  mkdir -p merged_dataset_v7/images/train  merged_dataset_v7/images/val
  mkdir -p merged_dataset_v7/labels/train  merged_dataset_v7/labels/val

  cp merged_dataset_v6/images/train/* merged_dataset_v7/images/train/
  cp merged_dataset_v6/images/val/*   merged_dataset_v7/images/val/
  cp merged_dataset_v6/labels/train/* merged_dataset_v7/labels/train/
  cp merged_dataset_v6/labels/val/*   merged_dataset_v7/labels/val/

  cp training_bank_dataset/images/train/* merged_dataset_v7/images/train/
  cp training_bank_dataset/images/val/*   merged_dataset_v7/images/val/
  cp training_bank_dataset/labels/train/* merged_dataset_v7/labels/train/
  cp training_bank_dataset/labels/val/*   merged_dataset_v7/labels/val/

  # Copy data.yaml from v6 and update path:
  cp merged_dataset_v6/data.yaml merged_dataset_v7/data.yaml
  sed -i "s|merged_dataset_v6|merged_dataset_v7|g" merged_dataset_v7/data.yaml

  # Verify final image count:
  ls merged_dataset_v7/images/train/ | wc -l
  ls merged_dataset_v7/images/val/   | wc -l

─────────────────────────────────────────────────────────────────────────
STEP 3 · TRAIN YOLO11m-pose
─────────────────────────────────────────────────────────────────────────

  conda run -n vjepa2 python train_court_keypoints.py \
      --data     merged_dataset_v7/data.yaml \
      --model    yolo11m-pose.pt \
      --epochs   150 \
      --batch    16 \
      --imgsz    640 \
      --patience 25 \
      --name     court_kp_v7

  Output: runs/court_kp_v7/
    weights/best.pt    ← best val mAP checkpoint  ← USE THIS
    weights/last.pt    ← last epoch checkpoint
    results.csv        ← per-epoch metrics

  Runtime on L40S: ~15–25 min for 150 epochs with ~1200 images.

  Key metrics to watch in results.csv:
    metrics/mAP50(P)    ← box detection (target: >0.95)
    metrics/mAP50(B)    ← keypoint pose  (target: >0.90)
    val/pose_loss       ← should steadily decrease

─────────────────────────────────────────────────────────────────────────
STEP 4 · VALIDATE NEW MODEL
─────────────────────────────────────────────────────────────────────────

  # Run on production video and visualize:
  conda run -n vjepa2 python auto_court_detect.py \
      --video  ~/vjepa2/prolens/IMG_3525.mp4 \
      --model  runs/court_kp_v7/weights/best.pt \
      --output output/IMG_3525_v7.json \
      --visualize

  Inspect: output/court_overlay_auto.jpg
           → green lines should land on the NEAR court (not adjacent court)
           → all major lines visible (net, service lines, sidelines)

  # Compare reprojection error vs manual Phase 0:
  conda run -n vjepa2 python repro_eval.py \
      --auto   output/IMG_3525_v7.json \
      --manual output/IMG_3525_manual.json

  Pass criteria:
    Reprojection error < 0.05m  ← auto vs manual homography
    Visual overlay lands on correct court
    No keypoints on adjacent court

─────────────────────────────────────────────────────────────────────────
STEP 5 · DEPLOY NEW MODEL
─────────────────────────────────────────────────────────────────────────

  # Overwrite the production model:
  cp runs/court_kp_v7/weights/best.pt \
     ~/vjepa2/prolens/models/court_kp_v6_merged/weights/best.pt

  # Restart backend to pick it up:
  pkill -f uvicorn
  PYTHONUNBUFFERED=1 /home/ubuntu/miniconda3/envs/vjepa2/bin/uvicorn main:app \
      --host 0.0.0.0 --port 8000 --reload \
      --app-dir /home/ubuntu/vjepa2/prolens/backend &>> /tmp/uvicorn.log &

  # Verify backend picked up new model:
  tail -5 /tmp/uvicorn.log
```

---

## Folder Layout (Full Picture)

```
experiments/exp002_auto_court_detection/
│
├── raw_data/                          ← original annotated screenshots
│   ├── screenshots/                   ← 51 end-view PNG images
│   ├── court_keypoint_dataset_32pt.json  ← first annotation (32 pts, failed)
│   └── court_keypoint_dataset_v6.json    ← current annotation (22 pts, works)
│
├── training_bank/                     ← webapp auto-collection (grows passively)
│   ├── images/{job_id}_median.jpg     ← temporal median frame (players removed)
│   └── annotations/{job_id}_court.json ← keypoint correction from user
│
├── merged_dataset_v6/                 ← CURRENT training dataset (do not modify)
│   ├── images/train/  (~937 images)   ← 51 end-view + 886 Roboflow broadcast
│   ├── images/val/    (~234 images)
│   ├── labels/train/  (matching .txt)
│   ├── labels/val/
│   └── data.yaml
│
├── merged_dataset_v7/                 ← NEXT dataset (you build this in Step 2)
│   └── (same structure, adds training_bank images)
│
├── runs/                              ← training outputs
│   ├── court_kp_v6_fixbbox2/         ← current best model
│   │   └── weights/best.pt           ← deployed to backend
│   └── court_kp_v7/                  ← next model (after retraining)
│       └── weights/best.pt
│
├── setup_dataset.py                   ← JSON annotations → YOLO .txt labels
├── train_court_keypoints.py           ← YOLO fine-tuning
├── auto_court_detect.py               ← inference → court_config.json
├── build_merged_v6.py                 ← one-time v6 bbox patch (reference only)
└── repro_eval.py                      ← reprojection error comparison
```

---

## Key Rules

| Rule | Why |
|------|-----|
| Always merge new data with existing `merged_dataset_v6/` | Existing 1171 images are the foundation — don't retrain from scratch |
| Never train from training bank alone | Only 3–10 bank samples currently; model would catastrophically forget broadcast views |
| Validate visually on IMG_3525 before deploying | Metrics can look good while the model still picks the wrong court |
| Keep old `runs/` checkpoints | Easy to roll back if new model regresses |
| Collect end-view images aggressively | Broadcast images are plentiful; end-view from our camera angle is the scarce resource |

---

## When to Retrain

| Trigger | Action |
|---------|--------|
| `training_bank/annotations/` reaches 50+ new entries | Follow Steps 2–5 |
| Auto-detect fails on new facility / camera angle | Collect 5–10 screenshots from that setup, annotate, add to `raw_data/`, rebuild |
| Reprojection error drifts above 0.10m on recent videos | Retrain — model may have been overfit to seen venues |

Current status: **3 bank corrections collected** (target: 50+ before next retrain).
Manual Phase 0 remains the default until next retrain.

---

## Annotating New Screenshots (adding to raw_data/)

Use the court annotator tool when you have new end-view images from a new venue:

1. Open `court_annotator_v6.jsx` in a React sandbox (or the bundled HTML version)
2. Upload the screenshot
3. Click the 22 keypoints in order (tool shows the expected point name)
4. Live yellow trapezoid preview — verify it looks correct
5. Export → `court_keypoint_dataset_v6.json` (appends to existing entries)
6. Place the image file in `raw_data/screenshots/`
7. Re-run `setup_dataset.py` with the updated JSON in Step 2

---

## Resuming a Failed Training Run

```bash
# Resume from last checkpoint if training was interrupted:
conda run -n vjepa2 python train_court_keypoints.py \
    --data  merged_dataset_v7/data.yaml \
    --resume runs/court_kp_v7/weights/last.pt \
    --name  court_kp_v7
```
