# ═══════════════════════════════════════════════════════════════
# exp002 Setup Instructions — Run on EC2 via Claude Code
# ═══════════════════════════════════════════════════════════════
#
# BEFORE RUNNING: Upload these files to EC2:
#   1. court_keypoint_dataset_32pt.json  (annotator export)
#   2. screenshots/ folder               (all 51 images)
#   3. exp002_auto_court_detection.tar.gz (from earlier chat)
#   4. These 3 scripts:
#      - setup_dataset.py
#      - train_court_keypoints.py
#      - auto_court_detect.py
#
# Upload via scp, EC2 Instance Connect, or any method you prefer.
# Place everything in: ~/vjepa2/prolens/experiments/

# ═══ STEP 1: Setup experiment folder ═══

cd ~/vjepa2/prolens/experiments/

# Unpack the experiment framework (from earlier chat)
tar xzf exp002_auto_court_detection.tar.gz
mv exp002 exp002_auto_court_detection 2>/dev/null || true

# Copy scripts into experiment
cp setup_dataset.py exp002_auto_court_detection/
cp train_court_keypoints.py exp002_auto_court_detection/
cp auto_court_detect.py exp002_auto_court_detection/

# Move your dataset files
mkdir -p exp002_auto_court_detection/raw_data
cp court_keypoint_dataset_32pt.json exp002_auto_court_detection/raw_data/
cp -r screenshots/ exp002_auto_court_detection/raw_data/screenshots/

cd exp002_auto_court_detection


# ═══ STEP 2: Activate environment + install ultralytics ═══

conda activate vjepa2
pip install ultralytics>=8.3.0 --break-system-packages


# ═══ STEP 3: Setup YOLO dataset from JSON ═══

python setup_dataset.py \
    --json raw_data/court_keypoint_dataset_32pt.json \
    --images raw_data/screenshots/ \
    --output dataset/ \
    --val-split 0.2

# This creates:
#   dataset/images/train/  (~41 images)
#   dataset/images/val/    (~10 images)
#   dataset/labels/train/  (matching .txt)
#   dataset/labels/val/    (matching .txt)
#   dataset/data.yaml


# ═══ STEP 4: Verify dataset (important!) ═══

# Quick check: view a label file
echo "=== Sample label ==="
head -1 dataset/labels/train/*.txt | head -1
echo ""

# Count files
echo "Train images: $(ls dataset/images/train/ | wc -l)"
echo "Train labels: $(ls dataset/labels/train/ | wc -l)"
echo "Val images:   $(ls dataset/images/val/ | wc -l)"
echo "Val labels:   $(ls dataset/labels/val/ | wc -l)"

# View data.yaml
echo ""
echo "=== data.yaml ==="
cat dataset/data.yaml


# ═══ STEP 5: Train YOLO11m-pose ═══

python train_court_keypoints.py \
    --data dataset/data.yaml \
    --model yolo11m-pose.pt \
    --epochs 100 \
    --batch 8 \
    --imgsz 640 \
    --name court_kp_v1 \
    --project runs

# On L40S this should take ~10-15 minutes for 100 epochs with 51 images.
# Watch for:
#   - pose mAP50 increasing over epochs
#   - Early stopping if validation plateaus (patience=20)
#
# Output:
#   runs/court_kp_v1/weights/best.pt   ← use this
#   runs/court_kp_v1/weights/last.pt
#   runs/court_kp_v1/results.csv
#   runs/court_kp_v1/confusion_matrix.png


# ═══ STEP 6: Test on your videos ═══

# Test on IMG_3525 (the video we've been using)
python auto_court_detect.py \
    --video ~/vjepa2/prolens/IMG_3525.mp4 \
    --model runs/court_kp_v1/weights/best.pt \
    --output output/IMG_3525_auto_court.json \
    --visualize

# Compare with manual Phase 0
python auto_court_detect.py \
    --video ~/vjepa2/prolens/IMG_3525.mp4 \
    --manual-json ~/vjepa2/prolens/phase0/output/court_config.json \
    --output output/IMG_3525_manual_court.json \
    --visualize

# Check the overlay images:
#   output/court_overlay_auto.jpg
#   output/court_overlay_manual.jpg


# ═══ STEP 7: Run Phase 1 with auto court config (validation) ═══

# If auto looks good, test the full pipeline:
cd ~/vjepa2/prolens

python phase1/player_filter.py \
    --video IMG_3525.mp4 \
    --court experiments/exp002_auto_court_detection/output/IMG_3525_auto_court.json \
    --output-dir phase1/output_auto_test/ \
    --compact

# Compare player detection results with manual court config


# ═══ MANUAL FALLBACK (Phase 0 preserved) ═══
#
# If auto detection gives bad results on any video:
#
#   python auto_court_detect.py \
#       --video NEW_VIDEO.mp4 \
#       --manual-json court_calibration.json \
#       --output court_config.json
#
# The manual Phase 0 flow is completely unchanged:
#   1. Extract frame: ffmpeg -i video.mp4 -vf "select=eq(n\,100)" -vframes 1 frame.jpg
#   2. Open court_annotator_v5.jsx, upload frame, click points, copy JSON
#   3. Save as court_calibration.json
#   4. Run: python phase0/court_calibration.py --input court_calibration.json --video video.mp4
#
# Nothing in Phase 0 is modified. Auto-detect is a NEW path that produces
# the same court_config.json format. Both feed into Phase 1 identically.
