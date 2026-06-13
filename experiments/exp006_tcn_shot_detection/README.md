# exp006 — TCN Shot Detection

**Created:** March 22, 2026
**Status:** Scoped, not yet implemented
**Isolation:** All code lives in `experiments/exp006_tcn_shot_detection/`. Nothing in `phase*/` or `backend/` is touched.

---

## Why This Experiment

Phase 3 detects shots by finding peaks in per-frame wrist acceleration — a single-frame
heuristic with no temporal context. It doesn't know what came before or after. Results on
IMG_3525:

| Metric | Phase 3 |
|--------|---------|
| Recall | 1.000 (all 16 GT shots found) |
| Precision | 0.800 (4 false positives) |
| F1 | 0.889 |
| Avg frame offset | 0.0 frames |

Recall is perfect — the wrist spike catches every shot. The problem is **false positives**:
4 extra detections inside rallies where a wrist movement looked like a shot (repositioning,
shadow swings, post-shot follow-through).

Phase 3 also has **no concept of shot spacing**: it can fire twice within 10 frames and
count them as two separate shots. Minimum gap suppression (currently 20 frames) is the
only guard.

A Temporal Convolutional Network (TCN) sees a 3-second window around every frame. It can
learn:
- A real shot is **preceded** by a player approaching the shuttle
- A real shot is **followed** by a shuttle trajectory change or player repositioning
- Two wrist spikes 8 frames apart are the same shot, not two
- A wrist spike during a walking break is not a shot

---

## Relationship to the Rest of the Pipeline

```
Phase 1: Player tracking → tracks_players.json
   │
   ├── exp005: Compute per-frame signals (wrist speed, knee flexion, etc.)
   │           → feature vector per frame  ← exp006 INPUT
   │
   └── exp006 (THIS): TCN on per-frame features
                      → shot probability curve per frame
                      → shot contact frames (post-processing)
                      → same output format as Phase 3 shots.json

Phase 3 (main pipeline): unchanged
Phase 4C / V-JEPA 2 (shot classification): unchanged
Phase 5 (fusion): unchanged
```

exp006 produces output in the **same JSON format as Phase 3** (`shots.json`) so Phase 5
fusion can consume it without modification if/when we decide to promote.

---

## Ground Truth Available

| Video | Rallies | Shots | Frames |
|-------|---------|-------|--------|
| IMG_3525 | 4 | 16 | 1,529 |
| match2 | 6 | 26 | ~2,600 |
| **Total** | **10** | **42** | **~4,100** |

Ground truth source: `videoPreprocessor/ground_truth.json` and
`inputVideos/match2/ground_truth.json`. Each shot has:
```json
{
  "clip_start_frame": 109,
  "clip_end_frame":   168,
  "shot_type":        "flick_serve",
  "player":           "near"
}
```

`clip_start_frame` = shot contact zone start. This is the reference frame for detection.
The "contact moment" is approximately `clip_start_frame + 10` (mid-zone).

42 shots is small for a neural network. This is why:
1. The TCN is kept **very small** (< 50K parameters)
2. We use **leave-one-out cross-validation** (train on match2, test on IMG_3525 and vice versa)
3. Heavy **temporal augmentation** (time shifts, speed perturbation)
4. As more videos are annotated via VideoAnnotator, the bank grows automatically

---

## Input Features

Per-frame feature vector: **15 dimensions**, all computed from Phase 1 tracks
(same computation as exp005 `motion_energy_v2.py` — reused, not duplicated).

```
Dim  Name                    Source                       Why
───  ──────────────────────  ───────────────────────────  ─────────────────────────────
 0   near_wrist_speed        landmarks_xy[15/16] diff     Primary shot signal — arm swing
 1   far_wrist_speed         landmarks_xy[15/16] diff     Same for far player
 2   near_angular_velocity   joint_angles temporal diff   Full-body swing rate
 3   far_angular_velocity    joint_angles temporal diff   Same for far player
 4   near_body_angle_dev     body_angles deviation        Lunge/reach depth
 5   far_body_angle_dev      body_angles deviation        Same for far player
 6   near_knee_flexion       joint_angles.left/right_knee Athletic vs standing posture
 7   far_knee_flexion        joint_angles.left/right_knee Same for far player
 8   near_arm_elevation      body_angles.left_arm_elev    Overhead shot position
 9   far_arm_elevation       body_angles.left_arm_elev    Same for far player
10   near_court_speed        foot_point → homography      Approach to shot position
11   far_court_speed         foot_point → homography      Same for far player
12   shuttle_speed           TrackNetV3 CSV               Shuttle trajectory (26.7% coverage)
13   shuttle_in_flight       TrackNetV3 CSV               Binary — shuttle visible
14   inter_player_dist       court positions              Court context (net vs back)
```

All features are **z-score normalized per video** before training to remove
camera-distance and resolution effects across different recordings.

---

## Label Generation

From each shot's `[clip_start_frame, clip_end_frame]`, generate a **soft Gaussian label**
centered at the contact moment:

```
contact_frame = clip_start_frame + (clip_end_frame - clip_start_frame) // 3
label[t]      = exp(-(t - contact_frame)² / (2 × σ²))   where σ = 4 frames

Background frames (outside any shot zone ±30f) = 0.0
Transition zone (±30f but outside Gaussian peak) = interpolated
```

Why soft labels:
- The exact contact frame is annotated as a zone, not a single frame
- Penalizing detections that are 2 frames early less harshly than 30 frames early
- Prevents the model from learning sharp on/off boundaries that don't exist in reality

For evaluation, a detection is **TP if its peak falls within ±20 frames** of any GT
contact frame (same tolerance as Phase 3 currently uses ±30f, we tighten to ±20f).

---

## Model Architecture

```
Input: [T, 15]  — full video sequence, T frames, 15 features
         │
         ▼
  ┌─────────────────────────────────────────────────────┐
  │  Feature projection: Linear(15 → 32) + LayerNorm   │
  └─────────────────────────────────────────────────────┘
         │
         ▼
  ┌─────────────────────────────────────────────────────┐
  │  TCN Block 1: DilatedConv1D(32→32, k=7, d=1)       │
  │              + ReLU + LayerNorm + Residual          │
  │  Receptive field: 7 frames (~0.24s)                 │
  └─────────────────────────────────────────────────────┘
         │
         ▼
  ┌─────────────────────────────────────────────────────┐
  │  TCN Block 2: DilatedConv1D(32→32, k=7, d=2)       │
  │              + ReLU + LayerNorm + Residual          │
  │  Receptive field: 19 frames (~0.65s)                │
  └─────────────────────────────────────────────────────┘
         │
         ▼
  ┌─────────────────────────────────────────────────────┐
  │  TCN Block 3: DilatedConv1D(32→32, k=7, d=4)       │
  │              + ReLU + LayerNorm + Residual          │
  │  Receptive field: 43 frames (~1.5s)                 │
  └─────────────────────────────────────────────────────┘
         │
         ▼
  ┌─────────────────────────────────────────────────────┐
  │  TCN Block 4: DilatedConv1D(32→32, k=7, d=8)       │
  │              + ReLU + LayerNorm + Residual          │
  │  Receptive field: 91 frames (~3.1s at 29fps)        │
  └─────────────────────────────────────────────────────┘
         │
         ▼
  ┌─────────────────────────────────────────────────────┐
  │  Output head: Conv1D(32→1, k=1) + Sigmoid           │
  └─────────────────────────────────────────────────────┘
         │
         ▼
  Output: [T, 1] — shot probability per frame (0.0–1.0)
```

**Why TCN (not LSTM/Transformer):**
- Fixed receptive field = deterministic, no vanishing gradients
- Causal convolutions = same latency as Phase 3 (no look-ahead needed for inference)
- Parallelises over time during training — fast on small GPU
- ~45K parameters total — trains in < 5 minutes on 42 shots

**Parameter count:**
- Feature projection: 15×32 + 32 = 512
- 4 TCN blocks: 4 × (32×32×7 + 32) = 4 × 7,200 = 28,800
- Residual projections: 0 (same dim throughout)
- Output head: 32 + 1 = 33
- **Total: ~29K parameters** — very small, low overfitting risk at 42 samples

---

## Training

### Data split
```
Leave-one-out cross-validation (LOO-CV):
  Fold 1: Train on match2 (26 shots), Test on IMG_3525 (16 shots)
  Fold 2: Train on IMG_3525 (16 shots), Test on match2 (26 shots)

As more videos are annotated → Fold N: Train on all but one video, Test on held-out
```

### Augmentation (applied per training step)
```python
# Time shift: randomly shift all features ±5 frames (wraps)
# Speed perturbation: resample sequence at 0.9x or 1.1x speed (nearest-neighbor)
# Feature dropout: randomly zero 1-2 feature dims per step (p=0.1 per dim)
# Gaussian noise: N(0, 0.02) added to all features
```

### Loss
```python
# Focal BCE to handle severe class imbalance (shots ~5% of frames)
# α = 0.25, γ = 2.0
loss = focal_bce(pred, soft_label) + 0.1 × l2_regularization
```

### Hyperparameters
```
Optimizer:   AdamW, lr=1e-3, weight_decay=1e-4
Scheduler:   CosineAnnealing, T_max=100
Epochs:      100 (early stop patience=20 on val detection-F1)
Batch size:  1 video (full sequence per step — small enough to fit)
```

---

## Post-Processing: Probability Curve → Shot Events

```
1. Smooth output with Gaussian kernel σ=3 frames
2. Find local maxima (peaks) in smoothed probability curve
3. Keep peaks where probability > 0.4 (threshold)
4. Enforce minimum shot spacing: suppress weaker peak if two peaks < 20 frames apart
5. Each surviving peak → one shot detection at that frame
6. Assign player (near/far) by checking which player's wrist speed is higher at peak frame
```

---

## Output Format

Same as `phase3/output/{video}_shots.json` for Phase 5 compatibility:

```json
{
  "metadata": {
    "source": "exp006_tcn_shot_detection",
    "model": "runs/shot_tcn_v1/best.pt",
    "total_shots_detected": 18
  },
  "shots": [
    {
      "shot_idx": 1,
      "contact_frame": 115,
      "contact_time_sec": 3.97,
      "player": "near",
      "confidence": 0.87,
      "detection_signals": {
        "tcn_probability": 0.87,
        "peak_wrist_speed": 42.3,
        "wrist_player": "near"
      }
    }
  ]
}
```

Note: no `shot_type` — that remains V-JEPA 2 Phase 4C's job.

---

## Evaluation Criteria

**Primary metric:** Shot detection F1 at ±20 frame tolerance (tighter than Phase 3's ±30f)

| Metric | Phase 3 baseline | exp006 target | Promote threshold |
|--------|-----------------|--------------|-------------------|
| Precision | 0.800 | ≥ 0.90 | ≥ 0.85 |
| Recall | 1.000 | ≥ 0.90 | ≥ 0.85 |
| F1 | 0.889 | ≥ 0.92 | ≥ 0.90 |
| Avg frame offset | 0.0f | ≤ 10f | ≤ 15f |
| FPs in break zones | 0 | 0 | 0 |

Recall is expected to drop slightly (from 1.0 → 0.90) as the TCN learns to suppress
false positives. That trade-off is acceptable — a missed shot at Phase 3 level can still
be recovered by V-JEPA 2 Phase 4C which has its own detection logic.

---

## Experiment Structure

```
exp006_tcn_shot_detection/
├── README.md                        ← this file
├── feature_extractor.py             ← reads tracks_players.json → [T, 15] tensor
│                                       (thin wrapper around exp005 signal logic)
├── label_generator.py               ← reads ground_truth.json → soft Gaussian labels
├── tcn_model.py                     ← TCN architecture (DilatedConv1D blocks)
├── train_shot_tcn.py                ← LOO-CV training loop, saves best.pt per fold
├── inference_shot_tcn.py            ← loads model, runs on new video, writes shots.json
├── eval_shot_tcn.py                 ← compares TCN output vs Phase 3 vs ground truth
├── runs/
│   ├── fold1_train_match2/          ← trained on match2, tested on IMG_3525
│   │   ├── best.pt
│   │   └── training_log.json
│   └── fold2_train_IMG3525/         ← trained on IMG_3525, tested on match2
│       ├── best.pt
│       └── training_log.json
└── output/
    ├── IMG_3525_shots_tcn.json      ← TCN shot detections
    ├── match2_shots_tcn.json
    └── eval_comparison.json         ← Phase 3 vs TCN side-by-side metrics
```

---

## Run Order

```bash
# Step 1: Extract features for both videos
conda run -n vjepa2 python experiments/exp006_tcn_shot_detection/feature_extractor.py \
    --video IMG_3525
conda run -n vjepa2 python experiments/exp006_tcn_shot_detection/feature_extractor.py \
    --video match2

# Step 2: Train (LOO-CV, both folds)
conda run -n vjepa2 python experiments/exp006_tcn_shot_detection/train_shot_tcn.py

# Step 3: Inference on test videos
conda run -n vjepa2 python experiments/exp006_tcn_shot_detection/inference_shot_tcn.py \
    --video IMG_3525 --model runs/fold1_train_match2/best.pt
conda run -n vjepa2 python experiments/exp006_tcn_shot_detection/inference_shot_tcn.py \
    --video match2 --model runs/fold2_train_IMG3525/best.pt

# Step 4: Evaluate vs Phase 3 baseline
conda run -n vjepa2 python experiments/exp006_tcn_shot_detection/eval_shot_tcn.py
```

Expected total runtime: < 10 minutes (feature extraction + training + inference).

---

## Promotion Path

If exp006 meets promote thresholds:
1. `tcn_model.py` + trained `best.pt` → `phase3/tcn_shot_detector/`
2. `run_shot_classification.py` gets an optional `--use-tcn` flag
3. Retrain on full dataset (both videos) → `phase3/runs/shot_tcn_v1/`
4. Default remains rule-based until validated on 5+ videos

**The rule-based Phase 3 stays as fallback** — if tracks are missing or pose data is
poor quality, fall back to wrist_spike heuristic automatically.

---

## Dependency on Other Experiments

| Depends on | What we take |
|-----------|-------------|
| exp005 | `motion_energy_v2.py` signal computation logic (wrist speed, knee flexion, arm elevation) — imported directly, not duplicated |
| Phase 1 output | `*_tracks_players.json` — 33-point MediaPipe pose per frame |
| VideoAnnotator GT | `ground_truth.json` — shot clip ranges per rally |

Does NOT depend on:
- V-JEPA 2 encoder or checkpoints
- Phase 2 rally boundaries (TCN works on raw frame features)
- TrackNetV3 shuttle detection (shuttle features degrade gracefully to 0 when missing)

---

## Future Scaling

Every video processed through the webapp automatically produces:
- `phase1/output/{video}_tracks_players.json` ← feature input
- `videoPreprocessor/training_bank/{job_id}/ground_truth.json` ← labels (after annotation)

As the bank grows:
- 10 videos → LOO-CV across 10 folds, model becomes robust
- 50 videos → k-fold (k=5), near-production quality
- No changes to the training pipeline — just add more videos to the data scan

The TCN retrains in < 10 minutes regardless of dataset size (small model, short sequences).
Monthly retrains from the webapp training bank keep the model current.
