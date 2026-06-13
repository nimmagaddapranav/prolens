# exp002: Automatic Court Detection

**Location:** `~/vjepa2/prolens/experiments/exp002_auto_court_detection/`
**Status:** SOLVED ✅ — Production model trained, integrated into webapp, training bank active.
**Model:** `runs/court_kp_v6_merged/weights/best.pt` (22 keypoints, YOLO11m-pose)

---

## What This Does

Replaces the manual Phase 0 court annotation step with automatic YOLO11-pose keypoint detection.
Output is identical to `court_calibration.py` — a `court_config.json` with homography matrices
that all downstream phases (Phase 1–5) consume unchanged.

**User flow (webapp):**
```
Upload video
    ↓
Auto-detect (YOLO11m-pose on temporal median frame)  ← this experiment
    ↓ good result? → proceed to Phase 1
    ↓ bad result?
Manual annotation (court_annotator_v6 in browser)
    ↓
Annotation saved as training data  ← feeds future retraining
    ↓ proceed to Phase 1
```

---

## History: How We Got Here

### Attempt 1 — 32 keypoints, 51 images (FAILED)
- Trained YOLO11m-pose on 51 end-view images annotated with all 32 Phase 0 points
- Box detection excellent (mAP50=0.97) but keypoint prediction failed (175px reproj error)
- **Root cause:** Camera is at the near baseline — near_left/near_right/etc. had 0–1 training
  samples. 64% of all keypoints had visibility=0. Only 4/32 keypoints were learnable.

### Attempt 2 — Roboflow merge, 22 keypoints (PARTIALLY FAILED)
- Merged with Roboflow broadcast dataset (1120 images, 14–16 keypoints each)
- Reduced to 22 always-visible keypoints (dropped near baseline, near singles)
- Training: 1171 images total → box mAP50=0.995
- **New failure:** On multi-court end-view footage the model detected the adjacent court,
  not the target court. Root cause: the YOLO bounding box labels in training data were
  hand-drawn and inconsistent — the model couldn't reliably pick the near court.

### Fix — Homography-projected bbox (SOLVED ✅)
- `fix_bbox_v6.py`: recomputed ALL training bboxes by projecting 4 court corners
  `[[0,0],[6.1,0],[6.1,13.4],[0,13.4]]` through `H_court→pixel` (computed from the
  annotated keypoints), then taking min/max + 2% margin
- Retrained as `court_kp_v6_merged` — model now correctly selects the near court
  (largest bbox area heuristic + geometrically correct training labels)
- **Result:** Auto 0.053m reproj error vs Manual 0.038m — both produce correct overlays

---

## 22-Keypoint Schema (v6_merged)

Index order matches YOLO keypoint output. Points ordered far→near (camera is at near end).

| Index | Point ID | Court (x, y) metres |
|-------|----------|---------------------|
| 0 | far_left | [0.00, 13.40] |
| 1 | far_singles_l | [0.46, 13.40] |
| 2 | far_center | [3.05, 13.40] |
| 3 | far_singles_r | [5.64, 13.40] |
| 4 | far_right | [6.10, 13.40] |
| 5 | long_far_left | [0.00, 12.64] |
| 6 | long_far_right | [6.10, 12.64] |
| 7 | short_far_left | [0.00, 8.68] |
| 8 | short_far_center | [3.05, 8.68] |
| 9 | short_far_right | [6.10, 8.68] |
| 10 | net_pole_left | [0.00, 6.70] |
| 11 | net_pole_right | [6.10, 6.70] |
| 12 | short_near_left | [0.00, 4.72] |
| 13 | short_near_center | [3.05, 4.72] |
| 14 | short_near_right | [6.10, 4.72] |
| 15 | long_near_left | [0.00, 0.76] |
| 16 | long_near_right | [6.10, 0.76] |
| 17 | near_left | [0.00, 0.00] |
| 18 | near_singles_l | [0.46, 0.00] |
| 19 | near_center | [3.05, 0.00] |
| 20 | near_singles_r | [5.64, 0.00] |
| 21 | near_right | [6.10, 0.00] |

Near baseline points (17–21) are rarely visible from an end-view camera but kept in schema
for completeness — mirror-completion synthesises them when right-side points are detected.

---

## Detection Pipeline (auto_court_detect.py)

```
1. Temporal median frame (30 samples, skip first 2s)
       → removes players, sharpens static court lines

2. YOLO11m-pose inference (conf=0.01 for box detection)
       → picks detection with LARGEST bbox area = near court

3. Extract keypoints with conf > 0.3

4. Mirror-completion (bidirectional)
       → for each mirror pair (e.g. net_pole_right ↔ net_pole_left):
         if one side detected and the other missing,
         project the missing court coordinate through H_c2p
         (computed from detected points) → synthetic pixel position

5. compute_homography()
       → RANSAC, threshold 0.3m (one court-line width) in court-meter space
       → H_pixel_to_court  (used by all downstream phases)
       → reprojection error in metres, inliers only

6. _compute_bbox_from_homography()
       → invert H_p2c → H_c2p
       → project court corners [[0,0],[6.1,0],[6.1,13.4],[0,13.4]] through H_c2p
       → min/max + 2% margin, clip to frame bounds
       → returns [x1, y1, x2, y2] in pixels
       (NOT the YOLO object box — homography extrapolates off-screen corners correctly)
```

**Key design decisions:**
- RANSAC threshold is in **court-meter space** (0.3m), not pixels. Rejects keypoints
  more than one court-line-width away from the fitted homography.
- Reprojection error reported is **forward direction** (pixel→court, in metres).
  This matches Phase 0's metric and allows direct comparison.
- Bbox from homography: fixes the multi-court selection failure. The YOLO object box
  is only used for selecting which detection to use (largest area = near court),
  never stored as output.

---

## Files

```
exp002_auto_court_detection/
│
├── README.md                        ← this file
│
├── auto_court_detect.py             ← MAIN SCRIPT — auto detect or manual fallback
│                                      Usage: python auto_court_detect.py \
│                                               --video ~/vjepa2/prolens/IMG_3525.mp4 \
│                                               --model runs/court_kp_v6_merged/weights/best.pt \
│                                               --output output/court_config.json \
│                                               --visualize
│
├── fix_bbox_v6.py                   ← rewrote training bbox labels using homography
│                                      (the fix that solved multi-court detection)
│
├── build_merged_v6.py               ← merges our end-view annotations with Roboflow dataset
│                                      into merged_dataset_v6/ ready for YOLO training
│
├── train_court_keypoints.py         ← fine-tunes YOLO11m-pose
│                                      Usage: python train_court_keypoints.py \
│                                               --data merged_dataset_v6/data.yaml \
│                                               --model yolo11m-pose.pt \
│                                               --epochs 150 --batch 16 --name court_kp_v7
│
├── setup_dataset.py                 ← converts raw_data/ JSON → YOLO train/val split
│
├── evaluate.py                      ← compare auto court_config vs manual (reproj error)
│
├── error_analysis.py                ← per-keypoint error breakdown after training
│
├── raw_data/
│   ├── court_keypoint_dataset_32pt.json   ← original 51-image 32pt annotations
│   ├── court_keypoint_dataset_v6.json     ← 22pt with homography-fixed bboxes
│   └── screenshots/                       ← 51 end-view images (our Birdie facility)
│
├── merged_dataset_v6/               ← final training dataset used for court_kp_v6_merged
│   ├── data.yaml                    ← kpt_shape: [22, 3], 1 class: "court"
│   ├── train/images/ + labels/
│   └── val/images/ + labels/
│
├── runs/
│   └── court_kp_v6_merged/
│       └── weights/
│           ├── best.pt              ← PRODUCTION MODEL (also at prolens/models/)
│           └── last.pt
│
├── training_bank/                   ← LIVE DATA COLLECTION from webapp users
│   ├── images/                      ← {job_id}_median.jpg — temporal median frame per upload
│   └── annotations/                 ← {job_id}_court.json — v6 format annotation per correction
│
└── output/                          ← inference outputs, overlays, debug images
    ├── IMG_3525_auto_court.json
    └── court_overlay_auto.jpg
```

---

## Training Bank — Data Collection

Every time a user uploads a video and manually corrects the court keypoints in the webapp,
two files are saved automatically:

**`training_bank/images/{job_id}_median.jpg`**
- Temporal median of 30 frames (players removed)
- Saved at auto-detect time (`/api/court/{job_id}/detect`)
- Used as the training image for YOLO

**`training_bank/annotations/{job_id}_court.json`**
- Saved when user confirms manual annotation (`/api/court/{job_id}/correct`)
- Format:
```json
{
  "job_id": "abc123",
  "image_file": "abc123_median.jpg",
  "image_size": [1920, 1080],
  "pixel_points": {
    "net_pole_left":  [412, 534],
    "net_pole_right": [1508, 534],
    ...
  },
  "court_points_meters": {
    "net_pole_left":  [0.0, 6.70],
    "net_pole_right": [6.1, 6.70],
    ...
  },
  "reprojection_error_m": 0.031,
  "mode": "manual",
  "source": "webapp_user_correction",
  "timestamp": "2026-03-20T14:32:11+00:00"
}
```

### Retraining with accumulated data

When you have ~100 annotations in `training_bank/`:

```bash
cd ~/vjepa2/prolens/experiments/exp002_auto_court_detection

# 1. Merge training bank with existing Roboflow dataset
conda run -n vjepa2 python build_merged_v6.py \
    --training-bank training_bank/ \
    --existing-dataset merged_dataset_v6/ \
    --output merged_dataset_v7/

# 2. Retrain
conda run -n vjepa2 python train_court_keypoints.py \
    --data merged_dataset_v7/data.yaml \
    --model yolo11m-pose.pt \
    --epochs 150 --batch 16 \
    --name court_kp_v7

# 3. Deploy new model
cp runs/court_kp_v7/weights/best.pt \
   ~/vjepa2/prolens/models/court_kp_v6_merged/weights/best.pt
# (restart backend to pick up new weights)
```

**Expected improvement curve:**
- 51 end-view images (current): works on our facility, may fail on novel facilities
- 100 images: reliable on most indoor facilities
- 200+ images: robust to different court colours, lighting, camera angles

---

## Webapp Integration

The production model is served by the webapp backend:

**Model path:** `~/vjepa2/prolens/models/court_kp_v6_merged/weights/best.pt`

**Backend files:**
- `backend/services/court_detection.py` — direct port of `auto_court_detect.py`
  - Same 22-point KEYPOINT_SCHEMA, same RANSAC 0.3m, same mirror-completion (bidirectional)
  - `detect_court()` saves temporal median frame to training_bank at detect time
  - `_compute_bbox_from_homography()` — homography-projected bbox (not YOLO box)
- `backend/routers/court.py`
  - `POST /{job_id}/detect` — runs auto-detect, saves median frame
  - `POST /{job_id}/correct` — accepts manual keypoints, recomputes homography, saves v6 annotation
  - `POST /{job_id}/confirm` — confirms auto result as-is (no training data saved)

**Frontend (prolens-dev-v3.html):**
- Auto tab: shows YOLO keypoints with confidence dots + yellow trapezoid from homography
- Manual tab: full v6 annotator (click diagram → click image to place points)
  - "Seed from auto-detect" pre-fills high-confidence auto keypoints for fine-tuning
  - Live yellow trapezoid updates as points are placed (4+ points triggers homography)
  - On confirm → calls `/correct` → training data saved automatically

---

## Known Limitations

1. **Near baseline points (indices 17–21)** — camera is at this end, these are almost
   never directly visible. They are synthesised by mirror-completion. Accuracy depends
   on the quality of the detected far-side + service-line points.

2. **Extreme camera angles** — if the camera is very high (bird's eye) or very low,
   the perspective will differ from both the end-view training data and the Roboflow
   broadcast data. Manual fallback is the right path here.

3. **Non-standard court colours** — the Roboflow dataset is mostly blue/green broadcast
   courts. Red or wooden courts may have lower confidence until more end-view examples
   are collected.

4. **Mirror-completed points excluded from final homography** — mirror-completed keypoints
   are stored with `confidence=0.0` and therefore excluded from `compute_homography()`
   (which filters `conf > 0.3`). They appear in the keypoints list for UI display only.
   This is intentional — they are derived from the initial homography so would add
   correlated noise rather than independent information.

---

## Coordinate Convention

Same as Phase 0 `court_calibration.py` — all downstream phases expect this:

```
X = across court   0 → 6.10 m   (left → right from camera POV)
Y = along court    0 → 13.40 m  (near baseline → far baseline)

Near baseline:  Y = 0.00 m   (camera end)
Long svc near:  Y = 0.76 m
Short svc near: Y = 4.72 m
Net:            Y = 6.70 m
Short svc far:  Y = 8.68 m
Long svc far:   Y = 12.64 m
Far baseline:   Y = 13.40 m
Centre line X:  X = 3.05 m
Singles margin: X = 0.46 m / 5.64 m
```
