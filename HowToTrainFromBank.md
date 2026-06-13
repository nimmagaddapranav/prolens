# How To Train From The Training Banks

This document covers both training banks — YOLO court detection and V-JEPA 2 shot/rally
classification — and walks through the full offline workflow from collected data to a
deployed model.

---

## Overview

ProLens collects training data automatically from every user session:

| Bank | What's collected | When | Used to train |
|------|-----------------|------|---------------|
| **YOLO bank** | Temporal median frame + keypoint annotation | When user manually corrects court keypoints | YOLO11m-pose court detector (exp002) |
| **V-JEPA 2 bank** | raw.mp4 + near.mp4 + far.mp4 | After Phase 4A completes on every upload | Phase 4A rally probe, Phase 4B shot detector, Phase 4C shot classifier |

Both banks grow passively — no extra work required during normal webapp use.

---

## Part 1 — YOLO Court Detection Bank

### Location
```
experiments/exp002_auto_court_detection/training_bank/
  images/
    {job_id}_median.jpg     ← temporal median frame (players removed)
  annotations/
    {job_id}_court.json     ← pixel_points + court_points_meters + image_size
```

### When to retrain
Retrain when the auto-detect starts failing on new facility types or camera angles.
Target: 100+ annotations before first retrain, then monthly after that.

Check current count:
```bash
ls ~/vjepa2/prolens/experiments/exp002_auto_court_detection/training_bank/annotations/ | wc -l
```

### Step 1 — Convert bank annotations to YOLO dataset

> **Note:** A dedicated merge script does not exist yet. The current `build_merged_v6.py`
> was a one-time bbox-patch script. Until a `build_training_bank.py` is written, use
> `setup_dataset.py` to convert the bank annotations and manually copy + combine with
> the existing `merged_dataset_v6/` as described below.

```bash
cd ~/vjepa2/prolens/experiments/exp002_auto_court_detection

# Step 1a — Convert webapp bank annotations → YOLO label files
conda run -n vjepa2 python setup_dataset.py \
    --json training_bank/annotations/  \
    --images training_bank/images/ \
    --output training_bank_dataset/

# Step 1b — Manually merge training_bank_dataset/ into merged_dataset_v6/
#           by copying images + labels into train/ and updating data.yaml,
#           then rename the result to merged_dataset_v7/.
#
# TODO: write build_training_bank.py with --training-bank / --existing-dataset / --output
#       flags to automate this merge step.
```

> Until `build_training_bank.py` is written, skip retraining and continue collecting
> bank annotations. The bank itself is fully operational — only the merge-to-YOLO step
> requires a new script.

### Step 2 — Retrain YOLO11m-pose

```bash
conda run -n vjepa2 python train_court_keypoints.py \
    --data merged_dataset_v7/data.yaml \
    --model yolo11m-pose.pt \
    --epochs 150 \
    --batch 16 \
    --imgsz 640 \
    --name court_kp_v7
```

Training takes ~15–20 min on L40S for 150 epochs.
Watch: `runs/court_kp_v7/` → TensorBoard or check `results.csv` for `metrics/mAP50(P)`.

### Step 3 — Validate new model

```bash
conda run -n vjepa2 python auto_court_detect.py \
    --video ~/vjepa2/prolens/IMG_3525.mp4 \
    --model runs/court_kp_v7/weights/best.pt \
    --output output/IMG_3525_v7.json \
    --visualize

# Compare reprojection error against manual ground truth
conda run -n vjepa2 python evaluate.py \
    --auto output/IMG_3525_v7.json \
    --manual validation/IMG_3525_manual.json
```

Pass criteria: reprojection error < 0.05m (auto). Inspect `output/court_overlay_auto.jpg`.

### Step 4 — Deploy new model

```bash
cp runs/court_kp_v7/weights/best.pt \
   ~/vjepa2/prolens/models/court_kp_v6_merged/weights/best.pt
```

Restart the backend to pick up new weights:
```bash
# Find the uvicorn process and restart
pkill -f uvicorn
PYTHONUNBUFFERED=1 /home/ubuntu/miniconda3/envs/vjepa2/bin/uvicorn main:app \
    --host 0.0.0.0 --port 8000 --reload \
    --app-dir /home/ubuntu/vjepa2/prolens/backend &>> /tmp/uvicorn.log &
```

---

## Part 2 — V-JEPA 2 Training Bank

### Location
```
videoPreprocessor/training_bank/
  {job_id}/
    raw.mp4         ← full match video (hardlinked, no extra disk space)
    near.mp4        ← 384×384 near player crop
    far.mp4         ← 384×384 far player crop
    meta.json       ← player names, timestamp, annotation commands
    ground_truth.json   ← added by you after offline annotation (see Step 1)
```

### What V-JEPA 2 needs per video

All three phase probes (4A, 4B, 4C) use the same `ground_truth.json` as input.
One annotation session unlocks training data for all three:

| Probe | Task | Training input |
|-------|------|----------------|
| Phase 4A | Rally vs break | raw.mp4 + ground_truth.json rally segments |
| Phase 4B | Shot moment detection | raw.mp4 + near.mp4 + far.mp4 + ground_truth.json shots |
| Phase 4C | Shot classification (5 heads) | raw.mp4 + near.mp4 + far.mp4 + ground_truth.json shot attributes |

---

### Step 1 — Annotate videos offline (VideoAnnotator)

For each `{job_id}` folder in the training bank:

1. **Open in Chrome:** `~/vjepa2/prolens/videoPreprocessor/VideoAnnotator.html`
   *(drag the .html file into Chrome — no server needed)*

2. **Upload the video:** click "Load Video" → select `training_bank/{job_id}/raw.mp4`
   *(must be H.264 for Chrome playback — iPhone uploads are HEVC, see note below)*

3. **Label the video** using keyboard shortcuts:
   ```
   Space       — play / pause
   R           — mark rally start/end
   B           — mark break start/end
   S           — mark shot (contact frame)
   1-9, 0, a-b — shot type (see taxonomy below)
   F / K       — forehand / backhand (technique)
   ← →         — straight / cross (direction)
   N / W       — normal / wide (width)
   E / O       — even / odd court side
   ```

4. **Export:** click "Export Ground Truth" → save as `ground_truth.json`

5. **Place the file:** move/copy `ground_truth.json` into `training_bank/{job_id}/`

**Shot taxonomy (v3_final):**
```
SERVES:   1=low_serve  2=high_serve  3=flick_serve  4=drive_serve
OVERHEAD: 5=clear  6=smash  7=drop
NET:      8=net_shot  9=net_kill
OTHERS:   0=lift  a=drive  b=block
```

**Note on iPhone HEVC videos:**
If `raw.mp4` won't play in Chrome (blank screen), convert it first:
```bash
ffmpeg -i training_bank/{job_id}/raw.mp4 \
       -c:v libx264 -preset fast -crf 23 -c:a aac \
       training_bank/{job_id}/raw_h264.mp4
```
Then annotate using `raw_h264.mp4`. The `ground_truth.json` frame numbers are
identical — `clip_extractor_gt.py` uses `raw.mp4` (not `raw_h264.mp4`) for
actual frame extraction so the H.264 copy is only needed for the annotator.

---

### Step 2 — Verify annotation

```bash
conda run -n vjepa2 python -c "
import json
with open('videoPreprocessor/training_bank/{job_id}/ground_truth.json') as f:
    gt = json.load(f)
rallies = [s for s in gt['segments'] if s['type']=='rally']
shots = sum(len(r.get('shots',[])) for r in rallies)
print(f'Rallies: {len(rallies)}, Total shots: {shots}')
print(f'FPS: {gt[\"metadata\"][\"fps\"]}, Frames: {gt[\"metadata\"][\"total_frames\"]}')
"
```

Aim for at least 20+ shots per video for meaningful training signal.

---

### Step 3 — Prepare Phase 4A rally data (sliding windows)

```bash
cd ~/vjepa2/prolens/phase4/phase4a_rally_detection

conda run -n vjepa2 python prepare_rally_data.py \
    --ground-truth ../../videoPreprocessor/training_bank/{job_id}/ground_truth.json \
    --raw-video ../../videoPreprocessor/training_bank/{job_id}/raw.mp4 \
    --near-video ../../videoPreprocessor/training_bank/{job_id}/near.mp4 \
    --far-video ../../videoPreprocessor/training_bank/{job_id}/far.mp4 \
    --output-dir datasets/{job_id}/
```

Output: `datasets/{job_id}/rally_windows.json`
(frame ranges + rally/break labels, no clips extracted — training loads frames on-the-fly)

Repeat for each annotated job_id. Then merge:
```bash
conda run -n vjepa2 python prepare_rally_data.py \
    --merge \
    --scan-dir datasets/ \
    --output-dir datasets/merged/
```

---

### Step 4 — Prepare Phase 4B shot detection data (sliding windows)

```bash
cd ~/vjepa2/prolens/phase4/phase4b_shot_detection

conda run -n vjepa2 python prepare_shot_data.py \
    --ground-truth ../../videoPreprocessor/training_bank/{job_id}/ground_truth.json \
    --raw-video ../../videoPreprocessor/training_bank/{job_id}/raw.mp4 \
    --near-video ../../videoPreprocessor/training_bank/{job_id}/near.mp4 \
    --far-video ../../videoPreprocessor/training_bank/{job_id}/far.mp4 \
    --output-dir datasets/{job_id}/
```

Output: `datasets/{job_id}/shot_windows.json`
(3-class windows: near_shot / far_shot / no_shot)

Merge after doing all videos:
```bash
conda run -n vjepa2 python prepare_shot_data.py \
    --merge \
    --scan-dir datasets/ \
    --output-dir datasets/merged/
```

---

### Step 5 — Extract Phase 4C shot classification clips

Each training bank job now contains two raw video options:

| File | Description |
|------|-------------|
| `raw.mp4` | Original uploaded video — no shuttle annotation |
| `raw_shuttle.mp4` | Same video with cyan shuttle blob + 8-frame trail rendered in (TrackNetV3 detections from Phase 2) |

**Option A — raw video (baseline):**
```bash
cd ~/vjepa2/prolens/videoPreprocessor

conda run -n vjepa2 python clip_extractor_gt.py \
    --ground-truth training_bank/{job_id}/ground_truth.json \
    --raw-video training_bank/{job_id}/raw.mp4 \
    --near-video training_bank/{job_id}/near.mp4 \
    --far-video training_bank/{job_id}/far.mp4 \
    --output-dir datasets/{job_id}/clips/
```

**Option B — shuttle overlay (recommended for shot classification):**
```bash
cd ~/vjepa2/prolens/videoPreprocessor

conda run -n vjepa2 python clip_extractor_gt.py \
    --ground-truth training_bank/{job_id}/ground_truth.json \
    --raw-video training_bank/{job_id}/raw_shuttle.mp4 \
    --near-video training_bank/{job_id}/near.mp4 \
    --far-video training_bank/{job_id}/far.mp4 \
    --output-dir datasets/{job_id}/clips_shuttle/
```

> **Note:** `raw_shuttle.mp4` uses TrackNetV3 detections only (~27% detection rate).
> For better coverage (~78%), re-render offline using the WASB ensemble:
> ```bash
> cd ~/vjepa2/prolens/experiments/exp001_wasb_tracknet_ensemble
> # Run WASB + ensemble first, then:
> conda run -n vjepa2 python render_shuttle_overlay.py \
>     --video ~/vjepa2/prolens/videoPreprocessor/training_bank/{job_id}/raw.mp4 \
>     --csv   output/ensemble_union.csv \
>     --output ~/vjepa2/prolens/videoPreprocessor/training_bank/{job_id}/raw_shuttle.mp4 \
>     --no-preview
> ```

Output:
```
datasets/{job_id}/clips/
  raw/     ← full-frame clips per shot
  near/    ← near player crop clips per shot
  far/     ← far player crop clips per shot
  labels.json
```

**Note:** The `meta.json` in each training_bank folder has the exact command
pre-filled with the correct paths — just copy-paste from there.

---

### Step 6 — Merge all Phase 4C datasets

After annotating multiple videos (target: 10+):

```bash
cd ~/vjepa2/prolens/videoPreprocessor

# Merge raw-video clips (Option A):
conda run -n vjepa2 python merge_datasets.py \
    --scan-dir datasets/ \
    --output-dir datasets/merged

# OR merge shuttle-overlay clips (Option B):
conda run -n vjepa2 python merge_datasets.py \
    --scan-dir datasets/ \
    --output-dir datasets/merged_shuttle \
    --clips-subdir clips_shuttle
```

> Run both merges to maintain two parallel datasets — you can train with either
> and compare accuracy. `merge_datasets.py` auto-discovers all `labels.json` files,
> prefixes clip names by source video, and produces `clips/labels.json`.

Check dataset balance:
```bash
conda run -n vjepa2 python -c "
import json
with open('datasets/merged/clips/labels.json') as f:
    d = json.load(f)
print(f'Total clips: {d[\"summary\"][\"total_clips\"]}')
print('Shot types:', d['summary']['by_type'])
print('Techniques:', d['summary']['by_technique'])
print('Directions:', d['summary']['by_direction'])
"
```

---

### Step 7 — Train Phase 4A rally probe

```bash
cd ~/vjepa2/prolens/phase4/phase4a_rally_detection

conda run -n vjepa2 python train_rally_probe.py \
    --data datasets/merged/rally_windows.json \
    --output-dir runs/rally_v2/ \
    --epochs 30 \
    --batch-size 8
```

Model saved to `runs/rally_v2/best.pt`.

---

### Step 8 — Train Phase 4B shot detection probe

```bash
cd ~/vjepa2/prolens/phase4/phase4b_shot_detection

conda run -n vjepa2 python train_shot_detector.py \
    --data datasets/merged/shot_windows.json \
    --output-dir runs/shot_det_v2/ \
    --epochs 30 \
    --batch-size 8
```

Model saved to `runs/shot_det_v2/best.pt`.

---

### Step 9 — Train Phase 4C shot classification probe

```bash
cd ~/vjepa2/prolens/videoPreprocessor

conda run -n vjepa2 python train_shot_probe.py \
    --labels datasets/merged/clips/labels.json \
    --clips-dir datasets/merged/clips/ \
    --output-dir runs/shot_v2/ \
    --epochs 50 \
    --frames-per-clip 16 \
    --batch-size 4
```

Training checkpoints: `runs/shot_v2/best.pt` (best val loss) and `runs/shot_v2/final.pt`.

Monitor loss:
```bash
tail -f runs/shot_v2/training_log.txt
```

---

### Step 10 — Deploy new models

Update the paths in `pipeline_runner.py`:

```python
# backend/services/pipeline_runner.py
VJEPA_MODEL = f"{PROLENS_ROOT}/videoPreprocessor/runs/shot_v2/best.pt"
```

For Phase 4A and 4B, update the inference scripts or their run commands in the pipeline.

Then restart the backend (same command as YOLO deploy above).

---

## How often to retrain

| Bank | Trigger |
|------|---------|
| YOLO court | Every ~50 new manual court corrections, or when auto-detect fails on a new facility |
| V-JEPA 2 rally (4A) | Every 20+ new annotated videos |
| V-JEPA 2 shot detect (4B) | Every 20+ new annotated videos |
| V-JEPA 2 shot classify (4C) | Every 10+ new annotated videos (more data-hungry — 5 heads) |

Expected accuracy improvement:
```
Phase 4C shot classification:
  1 video  (~20 shots)  → proof of concept, ~60% accuracy
  10 videos (~200 shots) → usable, ~75% accuracy
  20 videos (~400 shots) → solid, ~85% accuracy
  50 videos             → production quality
```

---

## Checking bank status

```bash
# How many videos collected
ls ~/vjepa2/prolens/videoPreprocessor/training_bank/ | wc -l

# How many are annotated (have ground_truth.json)
find ~/vjepa2/prolens/videoPreprocessor/training_bank/ -name ground_truth.json | wc -l

# How many YOLO court annotations
ls ~/vjepa2/prolens/experiments/exp002_auto_court_detection/training_bank/annotations/ | wc -l

# Total disk usage of training bank
du -sh ~/vjepa2/prolens/videoPreprocessor/training_bank/
du -sh ~/vjepa2/prolens/experiments/exp002_auto_court_detection/training_bank/
```

---

## File reference

```
prolens/
├── HowToTrainFromBank.md                      ← this file
│
├── experiments/exp002_auto_court_detection/
│   ├── training_bank/images/                  ← YOLO: median frames
│   ├── training_bank/annotations/             ← YOLO: keypoint JSONs
│   ├── build_merged_v6.py                     ← merge bank → YOLO dataset
│   ├── train_court_keypoints.py               ← YOLO training
│   └── auto_court_detect.py                   ← YOLO inference
│
└── videoPreprocessor/
    ├── training_bank/{job_id}/                ← V-JEPA 2: raw+near+far videos
    │   ├── raw.mp4
    │   ├── near.mp4
    │   ├── far.mp4
    │   ├── meta.json                          ← pre-filled annotation commands
    │   └── ground_truth.json                  ← YOU add this after annotation
    │
    ├── VideoAnnotator.html                    ← offline annotation tool
    ├── clip_extractor_gt.py                   ← gt → clips (Phase 4C)
    ├── merge_datasets.py                      ← merge multi-video clips
    ├── train_shot_probe.py                    ← Phase 4C training
    ├── inference.py                           ← Phase 4C inference
    └── datasets/
        ├── {job_id}/clips/                    ← per-video extracted clips
        └── merged/clips/                      ← merged training dataset
```
