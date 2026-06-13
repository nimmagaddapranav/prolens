## Session Update — March 19, 2026 (Chat Session)

### Experiment: exp002_auto_court_detection
Location: ~/vjepa2/prolens/experiments/exp002_auto_court_detection/

**Goal:** Replace manual Phase 0 court annotation with automatic YOLO11-pose keypoint detection. Manual Phase 0 stays as fallback.

**What was decided in chat:**
1. Use YOLO11m-pose (not v8, not v26) — best balance of maturity + accuracy for custom keypoints
2. All 32 Phase 0 points (exact same as court_annotator_v5.jsx), not a reduced subset
3. Training data: 51 manually annotated screenshots from Birdie Badminton facility
4. Annotate only the NEAR player's court — at inference, pick largest detection (= near court)
5. Min 4 points per image, max 32. YOLO visibility flag handles missing points.
6. Manual Phase 0 is NEVER modified — auto-detect is a new parallel path producing identical court_config.json format

**How it works:**
```
STEP 1: YOLO11-pose (learned)     → predicts 32 pixel coordinates from raw frame
STEP 2: cv2.findHomography (math) → converts pixel points to court_config.json
Same output as manual Phase 0. Phase 1/2/3 don't know the difference.
```

**Near court selection at inference:**
- YOLO may detect multiple courts in frame (adjacent courts visible)
- Always pick detection with LARGEST bounding box area = near court
- Near court is always dominant visual element from end-view camera

**Files to set up (uploaded by user):**
- `raw_data/court_keypoint_dataset_32pt.json` — annotator export (51 images, 32 keypoints each)
- `raw_data/screenshots/` — the 51 screenshot images
- `exp002_auto_court_detection.tar.gz` — experiment framework (methods/, utils/, configs/)
- `exp002_scripts.tar.gz` — training pipeline scripts

**Scripts:**
- `setup_dataset.py` — converts JSON + images → YOLO train/val split (80/20)
  ```
  python setup_dataset.py --json raw_data/court_keypoint_dataset_32pt.json --images raw_data/screenshots/ --output dataset/
  ```
- `train_court_keypoints.py` — fine-tunes YOLO11m-pose
  ```
  python train_court_keypoints.py --data dataset/data.yaml --model yolo11m-pose.pt --epochs 100 --batch 8 --imgsz 640 --name court_kp_v1
  ```
- `auto_court_detect.py` — runs trained model on new video → court_config.json
  ```
  # Auto mode
  python auto_court_detect.py --video ~/vjepa2/prolens/IMG_3525.mp4 --model runs/court_kp_v1/weights/best.pt --output output/IMG_3525_auto_court.json --visualize
  
  # Manual fallback (Phase 0 unchanged)
  python auto_court_detect.py --manual-json court_calibration.json --output court_config.json
  ```

**YOLO11 dataset format (32 keypoints):**
- kpt_shape: [32, 3] (x, y, visibility per point)
- flip_idx computed for left↔right horizontal augmentation
- Single class: "court"
- Label format: `0 cx cy w h kp1x kp1y kp1v kp2x kp2y kp2v ... (32 keypoints)`

**Point order in YOLO labels (index → point_id):**
```
0:  near_left              1:  near_right             2:  near_center
3:  far_left               4:  far_right              5:  far_center
6:  net_pole_left          7:  net_pole_right
8:  long_near_left         9:  long_near_right        10: long_near_center
11: long_near_singles_l    12: long_near_singles_r
13: short_near_left        14: short_near_right       15: short_near_center
16: short_near_singles_l   17: short_near_singles_r
18: short_far_left         19: short_far_right        20: short_far_center
21: short_far_singles_l    22: short_far_singles_r
23: long_far_left          24: long_far_right         25: long_far_center
26: long_far_singles_l     27: long_far_singles_r
28: near_singles_l         29: near_singles_r
30: far_singles_l          31: far_singles_r
```

**Training expectations:**
- ~10-15 min on L40S for 100 epochs with 51 images
- AdamW optimizer, cosine LR, patience=20 early stopping
- Key augmentations: hsv, slight rotation, scale, horizontal flip, mosaic
- Metric to watch: pose mAP50

**Validation:**
- Compare auto court_config.json vs manual court_config.json
- Reprojection error < 15px = pass
- Run Phase 1 player_filter.py with auto config to verify downstream compatibility
- overlay images saved for visual comparison

**What's NOT done yet:**
- Haven't unpacked or run anything — user is uploading files now
- Methods 2-4 (segmentation, edge+geometric) not built — only classical_cv framework exists from tar.gz
- If YOLO11 works well, Methods 2-4 may not be needed

**Dependencies:**
- ultralytics>=8.3.0 (pip install ultralytics --break-system-packages)
- OpenCV, numpy (already installed)
