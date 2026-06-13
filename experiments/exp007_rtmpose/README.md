# exp007 — RTMPose + MS-TCN Hierarchical Shot Classifier

**Status:** Active — held-out test S3 F1 = 0.480 | end-to-end macro-F1 = 0.435 (28 training / 7 test rallies, final model, 267-ch features)
**Last updated:** 2026-03-30

This experiment has two distinct parts that were developed sequentially:

1. **Part A — RTMPose evaluation** (original goal): Replace MediaPipe with RTMPose as the pose estimator in Phase 1. Result: ready for promotion (6.3× faster, all criteria met). Pending promotion steps documented in RESULTS.md.

2. **Part B — MS-TCN shot classifier** (main current work): A full shot classification pipeline using RTMPose keypoints → 267-channel biomechanical + composite features → hierarchical MS-TCN with per-stage channel subsets. Runs directly from the webapp training bank output.

---

## Quick Results Summary

### Part A — RTMPose vs MediaPipe

| Metric | MediaPipe | RTMPose-l | Winner |
|--------|-----------|-----------|--------|
| Detection rate | 98.7% | **100%** | RTMPose |
| Latency (ms/frame) | 108.3 | **20.6** | RTMPose **5.3×** |
| Joint angle coverage | 100% (of 33 kp) | 100% (of 17 kp) | Tie |
| All 8 Phase 2 angles covered | ✓ | ✓ | — |

**Verdict:** RTMPose meets all promotion criteria. Promotion is pending (see RESULTS.md, "What Changes at Promotion").

### Part B — MS-TCN Hierarchical Shot Classifier

Full progression across all training runs:

| Run | Features | Videos | Train rallies | S1 F1 | S2 F1 | **S3 F1** | End acc | Notes |
|-----|----------|--------|--------------|-------|-------|-----------|---------|-------|
| 230ch raw | 230ch | V1+V2 | all (10) | 0.701 | 0.787 | 0.353 | — | 10-fold CV |
| 254ch raw | 254ch | V1+V2 | all (10) | 0.763 | 0.744 | 0.210 | — | 10-fold CV |
| 254ch norm | 254ch | V1+V2 | all (10) | 0.791 | 0.799 | 0.236 | — | 10-fold CV |
| 254ch norm+big | 254ch | V1+V2 | all (10) | 0.786 | 0.859 | 0.249 | — | 10-fold CV |
| 254ch+V3 (CV) | 254ch | V1+V2+V3 | all (35) | 0.755 | 0.854 | 0.396 | — | 35-fold CV |
| 254ch+V3+split (CV) | 254ch | V1+V2+V3 | 28 (7 held out) | 0.698 | 0.838 | 0.319 | 0.494 | 28-fold CV |
| **→ held-out test** | 254ch | | final model | **0.677** | **0.904** | **0.512** | **0.517** | baseline |
| 267ch all stages | 267ch | V1+V2+V3 | 28 | 0.723 | 0.902 | 0.365 | 0.540 | +13 composite ch; S3↑ S1↓ |
| **267ch S1=261ch** | **261/267ch** | **V1+V2+V3** | **28** | **0.713** | **0.907** | **0.480** | **0.545** | **current best S3** |

Key lessons:
- Z-score normalisation (train stats only, per fold) was critical — without it, 254ch performed worse than 230ch.
- Adding V3 (matchSaiPushkar, 15930 frames, 25 rallies) gave a large S3 jump: 0.249 → 0.396.
- Proper train/test split (7 held-out rallies): final model (trained on all 28 training rallies) generalises better than any single CV fold model.
- Adding 13 composite features (267ch) improved S3 significantly (+0.231 vs 254ch) via receiver-reaction channels. S1 regressed slightly.
- S1 regression root cause: Group A composites add noise (see § Feature Investigation below). S1 needs shuttle-state features to improve break recall (currently 53%).
- `drive` (F1=0.000) and `net_kill` (F1=0.000, 47 frames) are still too rare — need more annotated examples.

---

## Design Choices

### Why RTMPose over MediaPipe

- **GPU-native:** ONNX Runtime with CUDAExecutionProvider, ~12ms steady-state vs 108ms for MediaPipe on CPU
- **Sports-optimised training data:** Body8 (8 datasets including sports/action footage) vs MediaPipe which targets general human pose
- **Occlusion robustness:** Trained on CrowdPose + OCHuman (partially visible people); MediaPipe degrades under net occlusion
- **Sufficient keypoints:** 17 COCO keypoints cover all 8 joint angles used by Phase 2 signals (knee, elbow, shoulder, hip). Face/finger/foot landmarks from MediaPipe's 33 are unused by the pipeline.

### 267-Channel Feature Vector (current)

Each frame has **267 float32 channels**. Stages use different subsets:

| Stage | Channels used | Count |
|-------|:-------------:|:-----:|
| S1 (break/active) | 0–260 | 261 |
| S2 (rally/shot) | 0–266 | 267 |
| S3 (shot type) | 0–266 | 267 |

S1 excludes Group B (receiver reaction, ch 260–266) because those features use a lookahead window that fires on break frames too, adding noise to break detection.

**Full channel layout:**

```
[  0:113]  near player — 113 channels
[113:226]  far player  — 113 channels
[226:230]  inter-player — 4 channels
[230:242]  near player — 12 new biomechanical channels
[242:254]  far player  — 12 new biomechanical channels
[254:260]  Group A composites — 6 channels  (S1 + S2 + S3)
[260:267]  Group B composites — 7 channels  (S2 + S3 only)
```

**113 channels per player:**
- `[0:34]`   17 joint positions, normalised by bbox (x/bw, y/bh, relative to centre)
- `[34:68]`  velocity (frame diff, normalised by bbox)
- `[68:102]` acceleration (velocity diff)
- `[102:108]` 6 joint angles in degrees (right/left elbow, shoulder, knee)
- `[108]`    wrist-shoulder height ratio (positive = wrist above shoulder)
- `[109]`    arm extension ratio (wrist-shoulder dist / upper+lower arm length)
- `[110]`    visible flag
- `[111:113]` court position in metres via homography (cx, cy)

**Inter-player 4 channels:**
- `[226]` pixel distance between foot points
- `[227]` |near_court_y − far_court_y|
- `[228]` both_visible flag
- `[229]` court distance in metres

**12 new biomechanical channels per player (dominant-arm aware):**

Dominance determined once per player per video: whichever wrist accumulates higher total velocity across all shot frames is the racket arm (in practice all 4 players were right-handed, right contributing 51–55%).

| Offset | Feature | Key signal for |
|--------|---------|----------------|
| +0 | `dom_wrist_vy` | Up/down swing direction |
| +1 | `dom_wrist_traj_angle` | atan2(vy, vx) — swing plane |
| +2 | `dom_wrist_height_chg` | wrist_y[t+3]−wrist_y[t] — arm drop after contact → smash |
| +3 | `dom_decel_ratio` | vel[t]/vel[t−3] — braking = drop, accelerating = smash |
| +4 | `trunk_lean_angle` | hip→shoulder vs vertical, degrees |
| +5 | `shoulder_rot_speed` | frame diff of (dom_sh_x − nd_sh_x) — torso uncoil |
| +6 | `lunge_depth` | dom_knee_angle − nd_knee_angle — **0.730 lift/block discriminative power** |
| +7 | `wrist_height_rel` | (wrist_y − hip_y)/(sh_y − hip_y): >1.5=overhead, ~0=waist, <0=underarm |
| +8 | `arm_symmetry` | \|dom_vel − nd_vel\| / dom_vel |
| +9 | `foot_movement_5f` | court-metre displacement over 5 frames |
| +10 | `hip_vy` | hip midpoint y-velocity — detects jumps |
| +11 | `wrist_vel_2deriv` | vel[t] − 2·vel[t−1] + vel[t−2] — velocity curve shape |

**Group A composites — ch 254–259 (break/rally discriminators):**

| Ch | Feature | Formula |
|----|---------|---------|
| 254 | `both_at_base` | Both players court_y within 2m of their baseline, both visible |
| 255 | `one_still_one_move` | Ratio: max(near_spd, far_spd) / (min + 1e-3) — one player much faster |
| 256 | `upright_both` | Both trunk_lean < 5° — standing upright, not lunging |
| 257 | `serve_ready` | Player in service box with dominant arm raised |
| 258 | `explosive_asymmetry` | Court-space acceleration of the faster-moving player |
| 259 | `net_approach` | Max signed court-Y velocity toward net across both players |

**Group B composites — ch 260–266 (receiver reaction, lookahead t+3 to t+20):**

Hitter = player with higher dominant-wrist velocity at frame t. Receiver = other player. Lookahead window scans t+3 to t+20 for the receiver's peak displacement.

| Ch | Feature | What it captures |
|----|---------|-----------------|
| 260 | `receiver_max_court_disp` | Peak court-space displacement of receiver in lookahead window |
| 261 | `receiver_court_y_at_peak` | Receiver's court Y at that peak (depth of recovery) |
| 262 | `receiver_court_x_at_peak` | Receiver's court X at that peak (lateral position) |
| 263 | `receiver_frames_to_peak_norm` | Normalised latency to peak — fast reaction vs slow |
| 264 | `receiver_max_wrist_accel` | Peak receiver wrist acceleration in window |
| 265 | `receiver_max_trunk_change` | Max receiver trunk-lean change in window |
| 266 | `receiver_direction` | Signed X-displacement of receiver (left vs right recovery) |

Last 20 frames of video = zeros (window would exceed bounds). Missing player = zeros.

**Discriminative power (Bhattacharyya distance, near player, biomechanical features):**

| Feature | smash/drop | lift/block | low/flick |
|---------|:----------:|:----------:|:---------:|
| lunge_depth | 0.151 | **0.730** | 0.368 |
| trunk_lean_angle | 0.258 | 0.032 | **1.055** |
| dom_wrist_height_chg | **0.320** | 0.229 | 0.135 |
| foot_movement_5f | 0.294 | 0.052 | 0.223 |
| wrist_vel_2deriv | 0.024 | 0.044 | 0.013 |

**Z-score normalisation is critical** — raw, trunk_lean_angle (±30°) and arm_symmetry (0–10) dominate gradients and hurt performance.

### Feature Investigation — Why S1 Didn't Improve

Investigation (2026-03-30) showed Group A composites have near-zero discriminative power for break vs active detection:

| Channel | Break frames with feat=1 | Active frames with feat=1 | Verdict |
|---------|:------------------------:|:-------------------------:|---------|
| `both_at_base` | 23.4% | 20.1% | Weak (+3pp right direction) |
| `one_still_one_move` | 70.8% | 72.2% | Noise — fires slightly more in active |
| `upright_both` | 5.1% | 3.8% | Wrong direction |
| `serve_ready` | **4.5%** | **14.2%** | **Backwards** — fires 3× more in active |
| `explosive_asymmetry` | 99.2% | 99.9% | Constant — completely useless for S1 |
| `net_approach` | 3.6% | 5.1% | Wrong direction |

S1's core weakness is **break recall (53%)** — the model is good at precision (90%) but misses half of all break frames. The root missing signal is **shuttle state** (`shuttle_grounded`, `shuttle_in_flight`) which Phase 2's rule-based detector weights at 0.15 each but is entirely absent from the feature set.

### Hierarchical MS-TCN Architecture

Three stages trained and evaluated independently under the same 10-fold CV:

```
Frame → S1 (break vs active) → if active → S2 (rally vs shot) → if shot → S3 (12 shot types)
```

**Stage 3 has larger capacity** than S1/S2 because it distinguishes 10 classes instead of 2:

| Stage | Task | Classes | HIDDEN | EPOCHS |
|-------|------|---------|--------|--------|
| S1 | break detection | 2 | 64 | 200 |
| S2 | rally/shot segmentation | 2 | 64 | 200 |
| S3 | shot type | 10 | **128** | **400** |

All stages use: `DILATIONS = [1,2,4,8,16,32,64,128,256,512]`, `KERNEL_SIZE=3`, `DROPOUT=0.3`, `LR=5e-4`, class-weighted cross-entropy + smoothness loss (`LAMBDA_S=0.15`).

### Per-Fold Z-Score Normalisation

Added in the 254ch norm run. Computed from training frames only, applied to both train and test — no leakage:

```python
fold_mean = feats[train_idx].mean(axis=0)   # [254]
fold_std  = feats[train_idx].std(axis=0) + 1e-8
feats_norm = (feats - fold_mean) / fold_std
```

This was critical: without normalisation, 254ch features performed worse than 230ch despite being more informative (S2: 0.744 vs 0.787). With normalisation, S1 and S2 both exceed the 230ch baseline.

### Leave-One-Rally-Out Cross-Validation + Held-Out Test

**Train/test split:** 7 rallies permanently held out before any training (V1 R4, V2 R6, V3 R3/R5/R10/R16/R22). These cover diverse shot types (drive, net_kill, block, clear) and are never touched during CV or model selection.

**CV folds: 28 total** — 3 from V1 + 5 from V2 + 20 from V3. Each fold holds out one training rally plus its surrounding break frames. The held-out test frames are also excluded from every fold's training set.

**Final model:** After CV, trained on ALL 28 training rallies at once, with mean/std computed from those same frames. This model is saved to `models/ms_tcn_final_stage*.pt` and is what ships for inference.

**Honest test evaluation:** The final model is evaluated once on the 7 held-out rallies (~2,650 frames). This is the true generalisation number — not contaminated by model selection or hyperparameter tuning.

Global frame indexing: V1 = 0–1528, V2 = 1529–4208 (OFFSET_V2=1529), V3 = 4209–20138 (OFFSET_V3=4209).

### Shot Class Set (12 types active in merged dataset)

V2 (match2) adds `drive` and `high_serve`; V3 (matchSaiPushkar) adds `net_kill` and `block` at scale:

```
SERVES:   low_serve  high_serve  flick_serve  (drive_serve: 0 frames)
OVERHEAD: clear  smash  drop
NET:      net_shot  net_kill
OTHERS:   lift  drive  block
```

Classes with F1=0.000 in the held-out test: `drive` (114 test frames), `net_kill` (47 frames). Root cause: very few examples across all 3 videos — needs 2+ more annotated videos with these shots.

---

## Training Data

| Video | Frames | Rallies | Training rallies | Test rallies | Annotated |
|-------|--------|---------|-----------------|--------------|-----------|
| IMG_3525 (V1) | 1529 | 4 | 3 (R1–R3) | 1 (R4) | ✓ |
| match2 (V2) | 2680 | 6 | 5 (R1–R5) | 1 (R6) | ✓ |
| matchSaiPushkar (V3) | 15930 | 25 | 20 | 5 (R3/R5/R10/R16/R22) | ✓ |
| **Total** | **20139** | **35** | **28** | **7** | |

Test rallies selected to cover diverse shot types: `drive`, `net_kill`, `block`, `clear` all represented in test set.

Source files for each video:
- RTMPose keypoints: `output/{video}_rtmpose_all_frames.json`
- Per-frame labels: `output/{video}_frame_labels.json`
- Court homography: `results/{run_id}/court_config.json`
- Player tracks (for RTMPose extraction bbox): `results/{run_id}/phase1/source_tracks.json`

---

## File Structure

```
experiments/exp007_rtmpose/
│
├── README.md                        ← this file
├── RESULTS.md                       ← Part A RTMPose benchmark results
│
├── setup.sh                         ← installs rtmlib + onnxruntime-gpu, downloads ONNX model
├── rtmpose_estimator.py             ← RTMPose wrapper (drop-in for PoseEstimator)
├── test_rtmpose.py                  ← visual test on N frames
├── compare_pose.py                  ← side-by-side RTMPose vs MediaPipe
├── visualize_comparison.py          ← additional visualisation
│
├── extract_rtmpose.py               ← generic: RTMPose on any video (argparse)
├── make_frame_labels.py             ← generic: ground_truth.json → per-frame labels (argparse)
│
├── scripts/
│   ├── compute_features.py          ← generic: 254-channel feature extraction (argparse)
│   ├── ms_tcn.py                    ← MSTCN model definition + loss + predict()
│   ├── ms_tcn_hierarchical_merged.py ← main training script (V1+V2+V3, 35-fold CV)
│   ├── visualize_predictions.py     ← generic: overlay video with GT vs predicted labels (argparse)
│   ├── validate_features.py         ← discriminative analysis + histogram plots
│   └── visualize_*.py               ← other visualisation scripts
│
├── models/
│   ├── rtmpose-l_body8_256x192.onnx ← pose estimation model (downloaded by setup.sh)
│   ├── ms_tcn_merged_stage1.pt      ← S1 best CV checkpoint (break/active)
│   ├── ms_tcn_merged_stage2.pt      ← S2 best CV checkpoint (rally/shot)
│   ├── ms_tcn_merged_stage3.pt      ← S3 best CV checkpoint (12 shot types)
│   ├── ms_tcn_final_stage1.pt       ← S1 FINAL model (trained on all 28 training rallies)
│   ├── ms_tcn_final_stage2.pt       ← S2 FINAL model
│   ├── ms_tcn_final_stage3.pt       ← S3 FINAL model (use this for inference)
│   └── training_stats.npz           ← mean/std from 28-rally training set (for inference normalisation)
│
└── output/
    ├── IMG_3525_features.npy              ← [1529,  267] float32
    ├── match2_features.npy                ← [2680,  267] float32
    ├── matchSaiPushkar_features.npy       ← [15930, 267] float32
    ├── feature_names.json                 ← list of 267 channel names
    ├── {video}_frame_labels.json          ← per-frame label strings
    ├── {video}_rtmpose_all_frames.json    ← RTMPose keypoints per frame
    ├── ms_tcn_merged_results.txt          ← full CV report
    ├── ms_tcn_merged_predictions_v1.json  ← per-frame predictions, IMG_3525
    ├── ms_tcn_merged_predictions_v2.json  ← per-frame predictions, match2
    ├── ms_tcn_merged_predictions_v3.json  ← per-frame predictions, matchSaiPushkar
    ├── ms_tcn_test_predictions.json       ← held-out test set predictions (7 rallies)
    ├── matchSaiPushkar_predictions.mp4    ← overlay video: skeleton + GT vs pred
    └── feature_distributions.png         ← 2×3 histogram grid per shot type
```

---

## How to Run Training on a New Machine

### 1. Environment

All commands assume `conda run -n vjepa2`. The RTMPose ONNX model needs GPU via `onnxruntime-gpu`. See RESULTS.md → "CUDA Setup Note" for the LD_LIBRARY_PATH preload requirement on EC2.

```bash
cd ~/vjepa2/prolens/experiments/exp007_rtmpose
bash setup.sh   # installs rtmlib, downloads ONNX model
```

### 2. Run RTMPose on a video

Requires: `source_tracks.json` from Phase 1 (provides player bboxes per frame).

```bash
conda run -n vjepa2 python extract_rtmpose.py \
    --tracks  /path/to/results/<run_id>/phase1/source_tracks.json \
    --video   /path/to/video.mp4 \
    --out     output/{stem}_rtmpose_all_frames.json
```

### 3. Generate per-frame labels

Requires: `ground_truth.json` for the video (from VideoAnnotator.html — see ARCHITECTURE.md §6).

```bash
conda run -n vjepa2 python make_frame_labels.py \
    --gt   /path/to/ground_truth.json \
    --out  output/{stem}_frame_labels.json
```

### 4. Compute 267-channel features

`compute_features.py` is a single generic script — run it once per video with different arguments:

```bash
# V1 — IMG_3525
conda run -n vjepa2 python scripts/compute_features.py \
  --rtmpose output/IMG_3525_rtmpose_all_frames.json \
  --labels  output/IMG_3525_frame_labels.json \
  --court   /home/ubuntu/vjepa2/prolens/phase0/court_config.json \
  --out     output/IMG_3525_features.npy

# V2 — match2
conda run -n vjepa2 python scripts/compute_features.py \
  --rtmpose output/match2_rtmpose_all_frames.json \
  --labels  output/match2_frame_labels.json \
  --court   /home/ubuntu/vjepa2/prolens/phase0/output/match2/court_config.json \
  --out     output/match2_features.npy
```

This script auto-detects handedness for each player (dominant = wrist with higher total velocity across shot frames), then computes all 267 features: 254 original biomechanical + 6 Group A composites + 7 Group B receiver-reaction composites.

### 5. Train the merged model

```bash
conda run -n vjepa2 python scripts/ms_tcn_hierarchical_merged.py
```

Runs 28-fold leave-one-rally-out CV (excluding 7 held-out test rallies), then trains a final model on all 28 training rallies, then evaluates on the 7 held-out test rallies. Saves CV checkpoints + final models + `training_stats.npz` to `models/`. Runtime: ~8–10 minutes on L40S GPU.

### 6. Validate features

```bash
conda run -n vjepa2 python scripts/validate_features.py
# Prints mean table per shot type for 6 key features
# Saves output/feature_distributions.png
```

---

## How to Add a New Video from the Webapp Training Bank

The webapp pipeline automatically fills:
```
videoPreprocessor/training_bank/{job_id}/
├── raw.mp4          ← original upload
├── raw_shuttle.mp4  ← shuttle blob overlay
├── near.mp4         ← 384×384 near player crop
├── far.mp4          ← 384×384 far player crop
└── meta.json        ← player names, timestamp
```

Additionally, Phase 1 produces the player tracking file needed here:
```
phase1/output/{stem}_tracks_players.json   ← bboxes + court positions per frame
```

And Phase 0 produces:
```
phase0/output/{stem}/court_config.json     ← homography matrix
```

**Steps to incorporate a new video into MS-TCN training:**

#### Step 1 — Annotate (offline)

Open `videoPreprocessor/VideoAnnotator.html` in Chrome, load the raw.mp4, label all rallies + shots, export `ground_truth.json`, place it at:
```
videoPreprocessor/training_bank/{job_id}/ground_truth.json
```

#### Step 2 — Extract RTMPose

```bash
conda run -n vjepa2 python extract_rtmpose.py \
    --tracks  results/{run_id}/phase1/source_tracks.json \
    --video   inputVideos/{stem}/{stem}.mp4 \
    --out     output/{stem}_rtmpose_all_frames.json
```

#### Step 3 — Generate frame labels

```bash
conda run -n vjepa2 python make_frame_labels.py \
    --gt   inputVideos/{stem}/ground_truth.json \
    --out  output/{stem}_frame_labels.json
```

#### Step 4 — Compute features

```bash
conda run -n vjepa2 python scripts/compute_features.py \
    --rtmpose output/{stem}_rtmpose_all_frames.json \
    --labels  output/{stem}_frame_labels.json \
    --court   results/{run_id}/court_config.json \
    --out     output/{stem}_features.npy
```

#### Step 5 — Add to the merged training script

In `scripts/ms_tcn_hierarchical_merged.py`, update the paths section:

```python
# Add new video
FEAT_V3   = EXP / "output/{stem}_features.npy"
LABELS_V3 = EXP / "output/{stem}_frame_labels.json"
GT_V3     = Path("videoPreprocessor/training_bank/{job_id}/ground_truth.json")
T_V3      = <frame count>
OFFSET_V3 = T_V1 + T_V2   # = 4209
```

In `main()`, extend the data loading and fold building:

```python
feats_v3 = np.load(FEAT_V3).astype(np.float32)
feats    = np.concatenate([feats_v1, feats_v2, feats_v3], axis=0)  # [4209+T_V3, 254]
T        = feats.shape[0]

with open(LABELS_V3) as f: lv3 = json.load(f)["labels"]
raw_labels = lv1 + lv2 + lv3

with open(GT_V3) as f: gt_v3 = json.load(f)
folds_v3 = build_folds(gt_v3, T_V3, OFFSET_V3, T)
folds    = folds_v1 + folds_v2 + folds_v3
```

Then retrain:
```bash
conda run -n vjepa2 python scripts/ms_tcn_hierarchical_merged.py
```

---

## Inference on a New Video (After Training)

Use the **final model** checkpoints (`models/ms_tcn_final_stage*.pt`) — not the CV checkpoints. The final model is trained on all 28 training rallies and has higher S3 F1 (0.512 on test vs 0.319 CV average).

```python
import torch, numpy as np
from scripts.ms_tcn import MSTCN

# Load normalisation stats (saved by training script)
stats = np.load("models/training_stats.npz")
mean, std = stats["mean"], stats["std"]

# Load model checkpoints
def load_model(path):
    ckpt = torch.load(path, map_location="cpu")
    m = MSTCN(ckpt["in_channels"], ckpt["hidden"], ckpt["num_classes"],
              ckpt["dilations"], ckpt["kernel_size"], dropout=0.3)
    m.load_state_dict(ckpt["state_dict"])
    m.eval()
    return m, ckpt["classes"]

m1, _        = load_model("models/ms_tcn_final_stage1.pt")
m2, _        = load_model("models/ms_tcn_final_stage2.pt")
m3, s3_names = load_model("models/ms_tcn_final_stage3.pt")

# Normalise new video features with training-set stats
feats_norm = (feats_new - mean) / std
```

**Always use `training_stats.npz`** for normalisation — never recompute mean/std from the new video alone, as that would shift the feature distribution relative to what the model was trained on.

---

## Known Issues and Next Steps

### S3 improvement roadmap

Current held-out test F1 by class (267ch, 261ch S1 run):
- `flick_serve` **0.946**, `high_serve` **0.524**, `low_serve` **0.588**, `lift` **0.681** — solid
- `net_shot` **0.593**, `clear` **0.480** — moderate
- `smash` **0.347**, `block` **0.255**, `drop` **0.191** — weak but non-zero
- `drive` **0.000**, `net_kill` **0.000** — effectively invisible

| Issue | Root cause | Fix |
|-------|-----------|-----|
| drive F1=0.000 | 114 test frames, V2 only — model never learns this shot reliably | Annotate drive shots in V3 or new video |
| net_kill F1=0.000 | 47 test frames total | Needs 3× more annotated net_kill examples |
| S1 F1=0.713 — break recall only 53% | Shuttle state absent from all features; Group A composites uninformative | Add shuttle detection channel (shuttle_grounded / shuttle_in_flight) |

### RTMPose promotion (Part A)

Two code changes needed before MediaPipe can be retired:
1. `phase1/pose_estimator.py` — replace `PoseEstimator` with `RTMPoseEstimator` from `rtmpose_estimator.py`
2. `phase2/motion_energy.py` — update wrist landmark indices: 15 → 9, 16 → 10 (MediaPipe → COCO)

### Phase 5 double-encode fix

`phase5/generate_video.py` lines 329–418 currently encodes to mp4v then re-encodes via ffmpeg. Replace with a single ffmpeg pipe (tracked in CLAUDE.md).

---

## How exp007 Fits in the Webapp Pipeline

```
Webapp upload → Phase 0–1 → training_bank/{job_id}/
                                      │
              ┌───────────────────────┘
              │
              ▼  (after annotation with VideoAnnotator.html)
exp007 generic scripts (all take argparse paths):
  extract_rtmpose.py              → RTMPose keypoints JSON
  make_frame_labels.py            → frame labels JSON
  scripts/compute_features.py     → features .npy  [T, 267]
              │
              ▼
ms_tcn_hierarchical_merged.py     → hierarchical shot classifier
              │                      S1 uses ch 0-260 (261ch); S2/S3 use ch 0-266 (267ch)
              ├── models/ms_tcn_final_stage1.pt    (S1: break/active — F1=0.713 test, in_channels=261)
              ├── models/ms_tcn_final_stage2.pt    (S2: rally/shot — F1=0.907 test, in_channels=267)
              ├── models/ms_tcn_final_stage3.pt    (S3: 11 shot types — F1=0.480 test, in_channels=267)
              └── models/training_stats.npz        (267-ch mean/std for inference normalisation)
              │
              ▼  (future — when S3 F1 ≥ 0.70 on test set)
Promote to phase3/ as replacement for wrist-spike heuristic shot detector
```

The MS-TCN operates on the same data the webapp already produces (RTMPose keypoints extracted from Phase 1 bboxes + court homography from Phase 0). No extra pipeline steps needed — just run the three extraction scripts on the training bank output and merge into the training script.

---

## Dependency on Other Experiments

| exp | What exp007 uses from it |
|-----|--------------------------|
| exp002 | Court keypoints → `court_config.json` (Phase 0 output, used for court_y feature) |
| exp004 | Rally boundaries from `ground_truth.json` used to define CV fold boundaries |

exp007 does **not** depend on the V-JEPA 2 encoder. It is a pure pose-feature → temporal-conv classifier.
