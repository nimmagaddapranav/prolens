# ProLens — Badminton Match Analysis Pipeline
# Golden Instructions (Complete End-to-End)

## Environment

```
Machine:     AWS EC2 g6.xlarge (NVIDIA L40S GPU, 48GB VRAM)
OS:          Ubuntu 24
Conda env:   vjepa2 (/home/ubuntu/miniconda3/envs/vjepa2/)
Python:      3.12
Project:     /home/ubuntu/vjepa2/prolens/
V-JEPA 2:   /home/ubuntu/vjepa2/ (src/ + checkpoints/vitl.pt)
```

## Folder Structure

```
~/vjepa2/prolens/
├── videos/                          ← put all raw videos here
│   ├── IMG_3525.mp4
│   └── IMG_3525_web.mp4             ← H.264 version for browser
│
├── phase0/                          ← court detection
│   ├── court_annotator_v5.jsx
│   ├── court_calibration.py
│   └── output/
│       └── court_config.json
│
├── phase1/                          ← player tracking
│   ├── player_filter.py
│   └── output/
│       └── IMG_3525_tracks_players.json
│
├── phase2/                          ← rally segmentation
│   ├── motion_energy.py
│   ├── rally_segmentation.py
│   └── output/
│       ├── IMG_3525_rallies.json
│       └── IMG_3525_shuttle_filtered.csv
│
├── phase3/                          ← shot detection (automated)
│   ├── shot_detector.py
│   ├── clip_extractor.py
│   ├── rule_classifier.py
│   └── run_shot_classification.py
│
└── videoPreprocessor/               ← V-JEPA 2 pipeline hub
    ├── video_preprocessor.py        ← player crop extraction
    ├── VideoAnnotator.html          ← ground truth labeling (browser)
    ├── VideoAnnotator.jsx           ← ground truth labeling (Claude)
    ├── clip_extractor_gt.py         ← extract training clips
    ├── train_shot_probe.py          ← V-JEPA 2 multi-head training
    ├── inference.py                 ← shot classification inference
    ├── merge_datasets.py            ← merge multi-video datasets
    ├── ShotClassificationTaxonomy.md
    ├── videoPreprocessor_design_doc.md
    ├── output/                      ← player crops
    ├── clips/                       ← extracted clips + labels.json
    ├── datasets/                    ← per-video datasets (for scaling)
    └── runs/                        ← trained models
```

---

## Pipeline Overview

```
RAW VIDEO (from any user, any venue)
     │
     ▼
Phase 0: Court Detection ─────────────────→ court_config.json
     │
     ▼
Phase 1: Player Tracking ─────────────────→ tracks_players.json
     │
     ├────── PIPELINE BRANCH ──────────────── V-JEPA 2 BRANCH ──────┐
     │                                                                │
     ▼                                        ▼                      │
Phase 2: Rally Segmentation            Preprocessor                   │
     → rallies.json                    → _near.mp4, _far.mp4         │
     │                                        │                      │
     ▼                                        ▼                      │
Phase 3: Shot Detection                VideoAnnotator                 │
     → shots.json                      → ground_truth.json            │
                                              │                      │
                                              ▼                      │
                                        Clip Extractor                │
                                        → clips/ + labels.json       │
                                              │                      │
                                              ▼                      │
                                        Train V-JEPA 2                │
                                        → best.pt                    │
                                              │                      │
                                              ▼                      │
                                        Inference                     │
                                        → match_analysis.json        │
                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

---

## PHASE 0: Court Detection

**Purpose:** Detect the court polygon, compute homography for pixel↔meter mapping.

**Method:** Manual annotation of 32 court points using React tool, then calibration.

```bash
cd ~/vjepa2/prolens

# Step 1: Extract a reference frame from the video
ffmpeg -i IMG_3525.mp4 -vf "select=eq(n\,100)" -frames:v 1 phase0/ref_frame.png

# Step 2: Open court_annotator_v5.jsx in Claude
#          Upload ref_frame.png
#          Click 32 court points (corners, service lines, etc.)
#          Export → court_points.json

# Step 3: Calibrate homography
python phase0/court_calibration.py \
    --points phase0/court_points.json \
    --output phase0/output/court_config.json
```

**Output:** `phase0/output/court_config.json`
```json
{
  "homography_pixel_to_court": [...],
  "homography_court_to_pixel": [...],
  "court_dimensions": { "width_doubles": 6.1, "length": 13.4, "net": 6.7 }
}
```

---

## PHASE 1: Player Tracking

**Purpose:** Detect and track both players frame-by-frame. Assigns near/far roles.

**Method:** RT-DETR for person detection + pose estimation, filtered to 2 court players.

```bash
cd ~/vjepa2/prolens

python phase1/player_filter.py \
    --video IMG_3525.mp4 \
    --court phase0/output/court_config.json \
    --output-dir phase1/output/ \
    --compact
```

**Output:** `phase1/output/IMG_3525_tracks_players.json`
```json
{
  "metadata": { "fps": 30, "total_frames": 1529 },
  "frames": [
    {
      "frame_idx": 0,
      "players": [
        { "role": "near", "bbox": [x1,y1,x2,y2], "pose": {...} },
        { "role": "far",  "bbox": [x1,y1,x2,y2], "pose": {...} }
      ]
    }
  ]
}
```

---

## PHASE 2: Rally Segmentation

**Purpose:** Segment video into rallies (active play) and breaks (rest periods).

**Method:** Motion energy analysis + shuttle tracking + player posture signals.

```bash
cd ~/vjepa2/prolens

# Step 1: Compute motion energy + signals
python phase2/motion_energy.py \
    --video IMG_3525.mp4 \
    --tracks phase1/output/IMG_3525_tracks_players.json \
    --court phase0/output/court_config.json \
    --output-dir phase2/output/

# Step 2: Segment rallies from signals
python phase2/rally_segmentation.py \
    --signals phase2/output/IMG_3525_signals.json \
    --output phase2/output/IMG_3525_rallies.json
```

**Output:** `phase2/output/IMG_3525_rallies.json`
```json
{
  "rallies": [
    { "idx": 1, "start_frame": 90, "end_frame": 210, "duration_sec": 4.0 }
  ],
  "breaks": [
    { "idx": 1, "start_frame": 0, "end_frame": 90 }
  ]
}
```

---

## PHASE 3: Shot Detection (Automated)

**Purpose:** Detect individual shot moments within rallies using signal fusion.

**Method:** Three signals — shuttle direction reversal, wrist angular velocity spike,
shuttle-player proximity. Two-pass: anchors (2+ signals) + gap-fill (alternation rule).

```bash
cd ~/vjepa2/prolens

python phase3/run_shot_classification.py \
    --video IMG_3525.mp4 \
    --rallies phase2/output/IMG_3525_rallies.json \
    --tracks phase1/output/IMG_3525_tracks_players.json \
    --shuttle phase2/output/IMG_3525_shuttle_filtered.csv \
    --court phase0/output/court_config.json
```

**Output:** `phase3/output/IMG_3525_shots.json`

---

## PREPROCESSOR: Player Crop Extraction

**Purpose:** Extract per-player tracking crops for V-JEPA 2 multi-view input.

**V-JEPA 2 receives 3 views per clip:**
- Raw video (full frame) → rally dynamics, shuttle, court positioning
- Near player crop (384×384) → biomechanics, shot type, technique
- Far player crop (384×384) → biomechanics, shot type, technique

```bash
cd ~/vjepa2/prolens/videoPreprocessor

python video_preprocessor.py \
    --video ../IMG_3525.mp4 \
    --tracks ../phase1/output/IMG_3525_tracks_players.json \
    --output-dir output/

# Add --court-behind flag ONLY if there is a court behind the far player
```

**Output:**
```
output/
├── IMG_3525_near.mp4          ← 384×384 near player tracking crop
├── IMG_3525_far.mp4           ← 384×384 far player tracking crop
└── preprocess_config.json
```

**Note:** Phase 0-3 pipeline uses the RAW video (coordinates unchanged).
Preprocessor outputs are ONLY for VideoAnnotator + V-JEPA 2.

---

## VIDEO CONVERSION (for browser annotation)

**Purpose:** Convert video to H.264 for browser playback in VideoAnnotator.

iPhone/camera videos are often MPEG-4 Simple Profile → browsers reject them.

```bash
# Check format
ffprobe IMG_3525.mp4 2>&1 | grep "Stream.*Video"
# If NOT h264, convert:
ffmpeg -i IMG_3525.mp4 -c:v libx264 -preset fast -crf 23 -c:a aac IMG_3525_web.mp4
```

---

## ANNOTATION: Ground Truth Labeling

**Purpose:** Manually label rallies, breaks, and shots with full taxonomy.

**Tool:** VideoAnnotator.html (open in Chrome, works locally, no server needed)

### Taxonomy (v3_final)

```
SHOT TYPES (12):
  SERVES:   low_serve [1], high_serve [2], flick_serve [3], drive_serve [4]
  OVERHEAD: clear [5], smash [6], drop [7]
  NET:      net_shot [8], net_kill [9]
  OTHERS:   lift [0], drive [a], block [b]

ATTRIBUTES (5 per shot):
  Technique:  forehand [F], backhand [B]
  Direction:  straight [Z], cross [C], body [X]
  Width:      normal [N], wide [W]
  Court side: even [,], odd [.]
```

### Annotation Workflow

```bash
# 1. Open VideoAnnotator.html in Chrome (double-click the file)
# 2. Upload the H.264 video (IMG_3525_web.mp4)
# 3. For each segment chronologically:

#    START BREAK → scrub to end → Enter
#    START RALLY → for each shot:
#      [M] clip start → scrub → [M] clip end →
#      type key → technique → direction → width → court side → auto-saves
#    → END RALLY [Enter]

# 4. Export → ground_truth.json
# 5. Save to videoPreprocessor/ folder (or datasets/VIDEO_NAME/)
```

### Keyboard Shortcuts

```
NAVIGATION:
  ← →              Frame ±1
  Shift + ← →      Frame ±10
  Space             Play / Pause
  0.25x/0.5x/1x/2x Playback speed buttons

SEGMENTS:
  Start Rally / Start Break buttons
  Enter             End current segment

SHOT CLIPPING:
  M                 Mark clip START → scrub → M mark clip END

PLAYER & SERVE:
  P                 Toggle player: NEAR ↔ FAR
  V                 Toggle serve: YES ↔ NO

LABELING (5 steps after clip end):
  1-9, 0, a, b     Shot type (see taxonomy above)
  F / B             Forehand / Backhand
  Z / C / X         Straight / Cross / Body
  N / W             Normal / Wide
  , / .             Even / Odd court

CORRECTIONS:
  Backspace         Go back one label step
  Escape            Cancel current clip
  ✕ button          Delete shot or segment in timeline

HELP:
  Click "Help" tab on right panel for shot definitions
```

### Common Confusions (check Help tab for full details)

```
Drop vs Net Shot:  Drop = OVERHEAD from backcourt. Net shot = AT the net, underarm.
Clear vs Lift:     Clear = OVERHEAD. Lift = UNDERARM. Both go deep.
Net Shot vs Kill:  Net shot = GENTLE (tumbles). Net kill = AGGRESSIVE (fast down).
Block vs Lift:     Block stays LOW (near net). Lift goes HIGH to backcourt.
Direction vs Width: Direction = which SIDE. Width = how close to SIDELINE. Independent.
```

### Output: ground_truth.json

```json
{
  "metadata": { "fps": 30, "taxonomy_version": "v3_final" },
  "segments": [
    { "type": "break", "idx": 1, "start_frame": 0, "end_frame": 58 },
    { "type": "rally", "idx": 1, "start_frame": 58, "end_frame": 250,
      "shots": [
        { "shot_idx": 1, "player": "near", "is_serve": true,
          "shot_type": "flick_serve", "technique": "backhand",
          "direction": "straight", "width": "normal", "court_side": "even",
          "clip_start_frame": 109, "clip_end_frame": 168 }
      ]
    }
  ]
}
```

---

## CLIP EXTRACTION: Training Clips from Ground Truth

**Purpose:** Cut 3-view video clips for each annotated shot.

```bash
cd ~/vjepa2/prolens/videoPreprocessor

python clip_extractor_gt.py \
    --ground-truth ground_truth.json \
    --raw-video ../IMG_3525.mp4 \
    --near-video output/IMG_3525_near.mp4 \
    --far-video output/IMG_3525_far.mp4 \
    --output-dir clips/
```

**Output:**
```
clips/
├── raw/                          ← full-frame clips
│   ├── r1_s1_flick_serve_near.mp4
│   ├── r1_s2_smash_far.mp4
│   └── ...
├── near/                         ← near player crop clips
├── far/                          ← far player crop clips
└── labels.json                   ← all labels for training
```

---

## TRAINING: V-JEPA 2 Multi-Head Probe

**Purpose:** Train 5 classification heads on frozen V-JEPA 2 encoder features.

**Architecture:**
```
3 clips (raw + near + far)
     │ each [B, T=16, C=3, H=224, W=224]
     ▼
V-JEPA 2 ViT-L Encoder (FROZEN, 1024-dim)
     │ → 3 sets of feature tokens
     ▼
Concat (fuse 3 views)
     │ → [B, 3*N, 1024]
     ▼
5 AttentiveProbe heads (TRAINABLE):
  Head 1: shot_type  (12-class)
  Head 2: technique  (2-class)
  Head 3: direction  (3-class)
  Head 4: width      (2-class)
  Head 5: court_side (2-class)
```

### Single Video Training

```bash
cd ~/vjepa2/prolens/videoPreprocessor

python train_shot_probe.py \
    --labels clips/labels.json \
    --clips-dir clips/ \
    --output-dir runs/shot_v1/ \
    --epochs 50 \
    --frames-per-clip 16 \
    --batch-size 4
```

### Multi-Video Training (after annotating multiple videos)

```bash
cd ~/vjepa2/prolens/videoPreprocessor

# Step 1: For each video, run preprocess + annotate + extract clips
#          Save to datasets/VIDEO_NAME/

# Step 2: Merge all datasets
python merge_datasets.py \
    --scan-dir datasets/ \
    --output-dir datasets/merged

# Step 3: Train on merged dataset
python train_shot_probe.py \
    --labels datasets/merged/clips/labels.json \
    --clips-dir datasets/merged/clips/ \
    --output-dir runs/shot_v2/ \
    --epochs 50 \
    --frames-per-clip 16 \
    --batch-size 4
```

**Output:**
```
runs/shot_v1/
├── best.pt       ← best validation loss checkpoint
└── final.pt      ← last epoch checkpoint
```

---

## INFERENCE: Shot Classification

**Purpose:** Classify shots using the trained V-JEPA 2 probe.

### Mode A: Validate against ground truth

```bash
cd ~/vjepa2/prolens/videoPreprocessor

python inference.py \
    --labels clips/labels.json \
    --clips-dir clips/ \
    --model runs/shot_v1/best.pt \
    --output match_analysis.json
```

### Mode B: Production inference on new video

```bash
cd ~/vjepa2/prolens/videoPreprocessor

python inference.py \
    --shots ../phase3/output/IMG_3525_shots.json \
    --raw-video ../IMG_3525.mp4 \
    --near-video output/IMG_3525_near.mp4 \
    --far-video output/IMG_3525_far.mp4 \
    --model runs/shot_v1/best.pt \
    --output match_analysis.json
```

**Output:** `match_analysis.json`
```json
{
  "shots": [
    {
      "player": "near",
      "predictions": {
        "shot_type":  { "prediction": "smash",    "confidence": 0.87 },
        "technique":  { "prediction": "forehand",  "confidence": 0.93 },
        "direction":  { "prediction": "cross",     "confidence": 0.78 },
        "width":      { "prediction": "wide",      "confidence": 0.95 },
        "court_side": { "prediction": "even",      "confidence": 0.99 }
      }
    }
  ],
  "summary": {
    "by_type": { "smash": 3, "clear": 5, "drop": 2, ... },
    "accuracy_vs_gt": { "shot_type": "87.5%", ... }
  }
}
```

---

## COMPLETE PIPELINE: New Video End-to-End

For any new video from anyone in the world:

```bash
cd ~/vjepa2/prolens

# ═══ Phase 0: Court Detection ═══
ffmpeg -i NEW_MATCH.mp4 -vf "select=eq(n\,100)" -frames:v 1 phase0/ref_frame.png
# → Annotate in Claude (court_annotator_v5.jsx) → court_points.json
python phase0/court_calibration.py \
    --points phase0/court_points.json \
    --output phase0/output/court_config.json

# ═══ Phase 1: Player Tracking ═══
python phase1/player_filter.py \
    --video NEW_MATCH.mp4 \
    --court phase0/output/court_config.json \
    --output-dir phase1/output/ --compact

# ═══ Phase 2: Rally Segmentation ═══
python phase2/motion_energy.py \
    --video NEW_MATCH.mp4 \
    --tracks phase1/output/NEW_MATCH_tracks_players.json \
    --court phase0/output/court_config.json \
    --output-dir phase2/output/
python phase2/rally_segmentation.py \
    --signals phase2/output/NEW_MATCH_signals.json \
    --output phase2/output/NEW_MATCH_rallies.json

# ═══ Phase 3: Shot Detection ═══
python phase3/run_shot_classification.py \
    --video NEW_MATCH.mp4 \
    --rallies phase2/output/NEW_MATCH_rallies.json \
    --tracks phase1/output/NEW_MATCH_tracks_players.json \
    --shuttle phase2/output/NEW_MATCH_shuttle_filtered.csv \
    --court phase0/output/court_config.json

# ═══ Preprocessor: Player Crops ═══
cd videoPreprocessor
python video_preprocessor.py \
    --video ../NEW_MATCH.mp4 \
    --tracks ../phase1/output/NEW_MATCH_tracks_players.json \
    --output-dir output/

# ═══ V-JEPA 2: Shot Classification ═══
python inference.py \
    --shots ../phase3/output/NEW_MATCH_shots.json \
    --raw-video ../NEW_MATCH.mp4 \
    --near-video output/NEW_MATCH_near.mp4 \
    --far-video output/NEW_MATCH_far.mp4 \
    --model runs/shot_v1/best.pt \
    --output match_analysis.json
```

---

## SCALING: Adding More Training Data

```bash
cd ~/vjepa2/prolens/videoPreprocessor

# ═══ For each new video to annotate ═══

# 1. Convert to H.264 (if needed)
ffmpeg -i ../NEW_VIDEO.mp4 -c:v libx264 -preset fast -crf 23 -c:a aac NEW_VIDEO_web.mp4

# 2. Preprocess (player crops)
python video_preprocessor.py \
    --video ../NEW_VIDEO.mp4 \
    --tracks ../phase1/output/NEW_VIDEO_tracks_players.json \
    --output-dir datasets/NEW_VIDEO/preprocessed/

# 3. Annotate (open VideoAnnotator.html, upload _web.mp4, export)
#    Save ground_truth.json → datasets/NEW_VIDEO/ground_truth.json

# 4. Extract clips
python clip_extractor_gt.py \
    --ground-truth datasets/NEW_VIDEO/ground_truth.json \
    --raw-video ../NEW_VIDEO.mp4 \
    --near-video datasets/NEW_VIDEO/preprocessed/NEW_VIDEO_near.mp4 \
    --far-video datasets/NEW_VIDEO/preprocessed/NEW_VIDEO_far.mp4 \
    --output-dir datasets/NEW_VIDEO/clips/

# ═══ After all videos annotated ═══

# 5. Merge datasets
python merge_datasets.py \
    --scan-dir datasets/ \
    --output-dir datasets/merged

# 6. Re-train
python train_shot_probe.py \
    --labels datasets/merged/clips/labels.json \
    --clips-dir datasets/merged/clips/ \
    --output-dir runs/shot_v2/ \
    --epochs 50 \
    --frames-per-clip 16 \
    --batch-size 4

# 7. Validate
python inference.py \
    --labels datasets/merged/clips/labels.json \
    --clips-dir datasets/merged/clips/ \
    --model runs/shot_v2/best.pt \
    --output match_analysis_v2.json
```

### Dataset Scaling Targets

```
CURRENT:      1 video  →  16 clips  →  overfits (proof of concept)
NEXT:         5 videos →  ~80 clips →  direction bias fixed
GOOD:        20 videos → ~320 clips →  solid per-head accuracy
PRODUCTION:  50 videos → ~800 clips →  robust model
```

---

## FILE REFERENCE

| File | Location | Purpose |
|------|----------|---------|
| court_calibration.py | phase0/ | Court homography calibration |
| player_filter.py | phase1/ | Player detection + tracking |
| motion_energy.py | phase2/ | Motion signals computation |
| rally_segmentation.py | phase2/ | Rally/break segmentation |
| shot_detector.py | phase3/ | Automated shot moment detection |
| run_shot_classification.py | phase3/ | Phase 3 pipeline orchestrator |
| video_preprocessor.py | videoPreprocessor/ | Player crop extraction |
| VideoAnnotator.html | videoPreprocessor/ | Ground truth labeling (browser) |
| VideoAnnotator.jsx | videoPreprocessor/ | Ground truth labeling (Claude) |
| clip_extractor_gt.py | videoPreprocessor/ | Extract training clips |
| merge_datasets.py | videoPreprocessor/ | Merge multi-video datasets |
| train_shot_probe.py | videoPreprocessor/ | V-JEPA 2 probe training |
| inference.py | videoPreprocessor/ | Shot classification inference |

## KEY CHECKPOINTS

| File | Location | What |
|------|----------|------|
| vitl.pt | ~/vjepa2/checkpoints/ | V-JEPA 2 ViT-L pretrained encoder (FROZEN) |
| best.pt | videoPreprocessor/runs/shot_v1/ | Trained 5-head probe (TRAINABLE) |
| court_config.json | phase0/output/ | Court homography + dimensions |
| ground_truth.json | videoPreprocessor/ | Human-labeled shots |
| labels.json | videoPreprocessor/clips/ | Training labels + clip paths |
| match_analysis.json | videoPreprocessor/ | Inference results |
