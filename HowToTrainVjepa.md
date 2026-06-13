# How To Train V-JEPA 2 (Multi-Video)

End-to-end guide for collecting videos, annotating shots, and training the V-JEPA 2 shot classification probe.

---

## Overview

```
VIDEO SOURCES
─────────────────────────────────────────────────────────────────────
  You (manual)                     Webapp uploads
  ─────────────                    ────────────────
  Your own videos                  Any user's uploaded video
  recorded with iPhone             processed through pipeline
  or any camera

                    ▼                              ▼
─────────────────────────────────────────────────────────────────────
STEP 1 · RUN THE PIPELINE (produces the 3 video views)
─────────────────────────────────────────────────────────────────────

  Manual path:                     Webapp path (automatic):
  ─────────────                    ────────────────────────
  python phase1/run_tracking.py    Upload → Court detect → Player
  python phase1/player_filter.py   naming → Pipeline runs
  python videoPreprocessor/        → training bank populated
      video_preprocessor.py        automatically
  → _near.mp4, _far.mp4
  → copy to training_bank/         training_bank/{job_id}/
      {your_name}/                   raw.mp4       ← full frame
        raw.mp4  (your original)     near.mp4      ← 384×384 near
        near.mp4                     far.mp4       ← 384×384 far
        far.mp4                      meta.json

─────────────────────────────────────────────────────────────────────
STEP 2 · ANNOTATE (offline, you do this for every video)
─────────────────────────────────────────────────────────────────────

  For EACH job folder in training_bank/:

  1. Open videoPreprocessor/VideoAnnotator.html in Chrome
  2. Upload raw.mp4 from that job folder
  3. Label every shot using keyboard shortcuts:
       Space = mark shot contact frame
       1-9 / a-b = shot type
       f/b = forehand/backhand
       s/c/o = straight/cross/body
       etc.
  4. Export → ground_truth.json
  5. Save ground_truth.json INTO that same job folder

  training_bank/{job_id}/
    raw.mp4
    near.mp4
    far.mp4
    meta.json
    ground_truth.json   ← you just added this

─────────────────────────────────────────────────────────────────────
STEP 3 · EXTRACT CLIPS (per video)
─────────────────────────────────────────────────────────────────────

  Run clip_extractor_gt.py for EACH annotated job:

  conda run -n vjepa2 python videoPreprocessor/clip_extractor_gt.py \
      --ground-truth training_bank/{job_id}/ground_truth.json \
      --raw-video    training_bank/{job_id}/raw.mp4 \
      --near-video   training_bank/{job_id}/near.mp4 \
      --far-video    training_bank/{job_id}/far.mp4 \
      --output-dir   datasets/{job_id}/

  Output per video:
  datasets/{job_id}/
    raw/     r1_s1_smash_near.mp4, r1_s2_drop_far.mp4, ...
    near/    r1_s1_smash_near.mp4, ...
    far/     r1_s1_smash_near.mp4, ...
    labels.json   ← shot labels + clip file paths

  Repeat for every job_id that has ground_truth.json.
  The meta.json in each bank folder shows the exact commands.

─────────────────────────────────────────────────────────────────────
STEP 4 · MERGE ALL DATASETS INTO ONE
─────────────────────────────────────────────────────────────────────

  conda run -n vjepa2 python videoPreprocessor/merge_datasets.py \
      --scan-dir datasets/ \
      --output-dir datasets/merged

  This auto-discovers all datasets/{job_id}/ folders that have
  a labels.json and merges them, prefixing clip names to avoid
  collisions (e.g. job1_r1_s1_smash.mp4, job2_r1_s1_drop.mp4).

  datasets/merged/
    clips/
      raw/     all clips from all videos
      near/    all clips from all videos
      far/     all clips from all videos
      labels.json   ← unified dataset (all shots, all videos)

─────────────────────────────────────────────────────────────────────
STEP 5 · TRAIN V-JEPA 2 PROBE
─────────────────────────────────────────────────────────────────────

  conda run -n vjepa2 python videoPreprocessor/train_shot_probe.py \
      --labels      datasets/merged/clips/labels.json \
      --clips-dir   datasets/merged/clips/ \
      --output-dir  runs/shot_v2/ \
      --epochs 50 \
      --frames-per-clip 16 \
      --batch-size 4

  Output:
    runs/shot_v2/
      best.pt    ← best val-loss checkpoint  ← USE THIS
      final.pt   ← last epoch checkpoint

─────────────────────────────────────────────────────────────────────
STEP 6 · USE THE NEW MODEL IN WEBAPP
─────────────────────────────────────────────────────────────────────

  Update VJEPA_MODEL path in pipeline_runner.py to point to
  runs/shot_v2/best.pt, or keep shot_v1/best.pt until v2 is better.
```

---

## Folder Layout (Full Picture)

```
videoPreprocessor/
│
├── training_bank/                ← auto-populated by webapp
│   ├── {job_id_A}/               ← webapp upload
│   │   ├── raw.mp4
│   │   ├── near.mp4
│   │   ├── far.mp4
│   │   ├── meta.json
│   │   └── ground_truth.json     ← YOU add this (Step 2)
│   ├── {job_id_B}/               ← another webapp upload
│   └── {your_manual_video}/      ← video you ran manually
│       └── (same structure)
│
├── datasets/                     ← clip_extractor output (Step 3)
│   ├── {job_id_A}/
│   │   ├── raw/, near/, far/
│   │   └── labels.json
│   ├── {job_id_B}/
│   │   └── ...
│   └── merged/                   ← merge_datasets output (Step 4)
│       └── clips/
│           ├── raw/, near/, far/
│           └── labels.json       ← FINAL TRAINING INPUT
│
└── runs/
    ├── shot_v1/best.pt           ← current model
    └── shot_v2/best.pt           ← after retraining (Step 5)
```

---

## Key Rules

| Rule | Why |
|------|-----|
| Never re-merge without re-extracting clips | `merge_datasets.py` reads from `datasets/{id}/`, not from `training_bank/` |
| Add new videos → re-run Steps 3→4→5 | Steps 3 and 4 are cheap (<1 min each); Step 5 is the GPU cost |
| Don't delete old `datasets/{id}/` folders | `--scan-dir` picks them all up automatically |
| Quality over quantity for annotations | 1 badly labelled video hurts more than 1 missing video |
| ~20 videos → solid accuracy, ~50 → production | Per architecture benchmarks |

---

## Practical Schedule

- **After every batch of 5–10 webapp uploads** — annotate all of them (Step 2 per video), then run Steps 3→4→5 once.
- **Manual videos** — run `video_preprocessor.py` first to get near/far crops, then drop into `training_bank/` and follow the same steps.
