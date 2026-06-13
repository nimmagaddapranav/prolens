## Session Update — March 19, 2026 (Late Evening)

### exp002: Roboflow Dataset Merge + Retrain

**What happened with first training run:**
- YOLO11m-pose trained 215 epochs on our 51 images with 32 keypoints
- Box detection excellent (mAP50=0.97) — model finds courts fine
- Keypoint prediction failed (175px reproj error, only 4/32 keypoints detected)
- Root cause: 32 keypoints with only 51 images. Many keypoints had 0-5 training samples.
- Near baseline points (near_left, near_right etc.) had literally 0 samples — camera is AT the near baseline, can't see its own feet.
- Only the short service line + net points (25-48 samples) were learnable.

**The fix: merge with Roboflow dataset**

A Roboflow badminton court keypoint dataset has been placed at:
```
~/vjepa2/prolens/experiments/BadmintonCourtDetectionOffical.v1i.yolov8.zip
```

This contains:
- 1194 broadcast-view badminton court images (elevated camera, full court visible)
- Already in YOLOv8 format (same as YOLO11 — .txt labels)
- ~14-16 keypoints per image (the visually prominent intersections)
- Class: "courtline" (we use "court" — just a rename)
- These are broadcast images where ALL court points are visible

**Tasks to execute (in order):**

1. **Unzip Roboflow dataset:**
   ```
   cd ~/vjepa2/prolens/experiments/
   unzip BadmintonCourtDetectionOffical.v1i.yolov8.zip -d roboflow_dataset/
   ```

2. **Inspect Roboflow format:**
   - Read `roboflow_dataset/data.yaml` — find `kpt_shape`, keypoint names, class names
   - Look at 3-4 label .txt files — count fields, understand keypoint layout
   - Count visible keypoints per image (how many have non-zero coordinates)

3. **Map keypoints between datasets:**
   - Roboflow has ~14-16 keypoints, we have 32
   - Find which of their keypoints correspond to which of ours
   - The overlap will be court corners, net points, service line intersections
   - Map by court coordinates (meters) — both represent the same physical court

4. **Decide FINAL keypoint schema:**
   - Use the Roboflow keypoint set as the base (those are the reliably visible ones)
   - Our 51 images get re-mapped to match this reduced schema
   - Drop our keypoints that Roboflow doesn't have (they're the unlearnable ones anyway)
   - This is the key insight: Roboflow's schema IS the set of universally visible points

5. **Merge datasets:**
   - Convert our 51-image labels from 32-keypoint to the new reduced schema
   - Combine: Roboflow images/labels + our images/labels → one dataset
   - Split: 80% train / 20% val (mix both sources in each split)
   - Write new data.yaml with correct kpt_shape

6. **Retrain YOLO11m-pose:**
   ```
   python train_court_keypoints.py \
       --data merged_dataset/data.yaml \
       --model yolo11m-pose.pt \
       --epochs 100 \
       --batch 16 \
       --imgsz 640 \
       --name court_kp_v2_merged
   ```
   - batch=16 (more data, can use larger batch)
   - 1245 images total — should converge much faster and better

7. **Test on our video:**
   ```
   python auto_court_detect.py \
       --video ~/vjepa2/prolens/IMG_3525.mp4 \
       --model runs/court_kp_v2_merged/weights/best.pt \
       --output output/IMG_3525_auto_v2.json \
       --visualize
   ```
   - Check reprojection error — target: <15px
   - Compare overlay with manual Phase 0

**Important notes:**
- Manual Phase 0 is STILL the fallback — nothing changes there
- Our 51 end-view images are critical — Roboflow only has broadcast views
- The model needs both: broadcast for "what court points look like" + end-view for "how they look from our camera"
- The combined dataset should solve the sparse keypoint problem completely
- If Roboflow uses different keypoint count, pad/truncate labels accordingly (zero-fill missing points with visibility=0)

**Previous training artifacts (can keep for reference):**
- runs/court_kp_v1/ — first attempt, 32 keypoints, 51 images (failed)
- runs/court_kp_continue/ — continued training (still failed)
