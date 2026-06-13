

cd ~/vjepa2/prolens/videoPreprocessor

# ═══ FOLDER STRUCTURE ═══
# Each video gets its own subfolder for ground truth + clips

datasets/
├── IMG_3525/
│   ├── ground_truth.json          ← annotated in VideoAnnotator
│   ├── clips/
│   │   ├── raw/
│   │   ├── near/
│   │   ├── far/
│   │   └── labels.json            ← from clip_extractor_gt.py
│   └── preprocessed/
│       ├── IMG_3525_near.mp4
│       └── IMG_3525_far.mp4
│
├── IMG_3526/
│   ├── ground_truth.json
│   ├── clips/
│   │   ├── raw/
│   │   ├── near/
│   │   ├── far/
│   │   └── labels.json
│   └── preprocessed/
│       ├── IMG_3526_near.mp4
│       └── IMG_3526_far.mp4
│
├── IMG_3527/
│   └── ... (same structure)
│
├── merged/                         ← AUTO-GENERATED for training
│   ├── clips/
│   │   ├── raw/
│   │   ├── near/
│   │   └── far/
│   └── labels.json                 ← combined from all videos
│
└── runs/
    └── shot_v2/
        └── best.pt






****************************************************************************



cd ~/vjepa2/prolens/videoPreprocessor

# ═══════════════════════════════════════════════════════════
# FOR EACH NEW VIDEO (repeat for all 10):
# ═══════════════════════════════════════════════════════════

# Example: IMG_3526.mp4

# 1. Run Phase 0-1 from prolens/ (if not done)
# 2. Preprocess
python video_preprocessor.py \
    --video ../IMG_3526.mp4 \
    --tracks ../phase1/output/IMG_3526_tracks_players.json \
    --output-dir datasets/IMG_3526/preprocessed/

# 3. Annotate in VideoAnnotator → export ground_truth.json
#    Save to: datasets/IMG_3526/ground_truth.json

# 4. Extract clips
python clip_extractor_gt.py \
    --ground-truth datasets/IMG_3526/ground_truth.json \
    --raw-video ../IMG_3526.mp4 \
    --near-video datasets/IMG_3526/preprocessed/IMG_3526_near.mp4 \
    --far-video datasets/IMG_3526/preprocessed/IMG_3526_far.mp4 \
    --output-dir datasets/IMG_3526/clips/


# ═══════════════════════════════════════════════════════════
# AFTER ALL VIDEOS ARE ANNOTATED + CLIPPED:
# ═══════════════════════════════════════════════════════════

# Auto-discover and merge all datasets
python merge_datasets.py \
    --scan-dir datasets/ \
    --output-dir datasets/merged

# OR list them explicitly
python merge_datasets.py \
    --datasets datasets/IMG_3525/clips \
              datasets/IMG_3526/clips \
              datasets/IMG_3527/clips \
    --output-dir datasets/merged


# ═══════════════════════════════════════════════════════════
# TRAIN ON MERGED DATASET
# ═══════════════════════════════════════════════════════════

python train_shot_probe.py \
    --labels datasets/merged/clips/labels.json \
    --clips-dir datasets/merged/clips/ \
    --output-dir runs/shot_v2/ \
    --epochs 50 \
    --frames-per-clip 16 \
    --batch-size 4


# ═══════════════════════════════════════════════════════════
# INFERENCE WITH NEW MODEL
# ═══════════════════════════════════════════════════════════

python inference.py \
    --labels datasets/merged/clips/labels.json \
    --clips-dir datasets/merged/clips/ \
    --model runs/shot_v2/best.pt \
    --output match_analysis_v2.json
```

**What the merge does:**
```
datasets/
├── IMG_3525/clips/
│   ├── raw/r1_s1_flick_serve_near.mp4
│   ├── labels.json  (16 clips)
│
├── IMG_3526/clips/
│   ├── raw/r1_s1_low_serve_near.mp4    ← SAME name as 3525!
│   ├── labels.json  (20 clips)
│
├── IMG_3527/clips/
│   ├── labels.json  (18 clips)
│
└── merged/clips/                        ← OUTPUT
    ├── raw/
    │   ├── IMG_3525_r1_s1_flick_serve_near.mp4   ← prefixed, no conflict
    │   ├── IMG_3526_r1_s1_low_serve_near.mp4     ← prefixed, no conflict
    │   └── ...
    ├── near/
    ├── far/
    └── labels.json  (54 clips combined, paths updated)
