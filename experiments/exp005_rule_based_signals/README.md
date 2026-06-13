# exp005 — Rule-Based Signal Improvement

**Created:** March 22, 2026
**Status:** In progress
**Goal:** Fix NOISE/WEAK signals in Phase 2 rally segmentation without touching the main pipeline.

---

## Background

Phase 2 `motion_energy.py` uses a dual-channel (break_score + rally_energy) weighted sum
to segment rallies from breaks. Evaluation against ground truth on IMG_3525 revealed:

| Metric | Current |
|--------|---------|
| Rally Frame F1 | 0.561 |
| Avg Rally IoU | 0.497 |
| Avg boundary error | ~100 frames (3.3s) |
| State score transition lag | 40.8 frames avg |

### Root Cause Findings (from `phase2/eval_rule_based.py`)

```
Signal                   Role              Rally%  Break%  Discrim   Grade
-----------------------  ----------------  ------  ------  -------   -----
either_explosive         rally_indicator   88.2%   97.4%    0.092    NOISE   ← INVERTED
one_still_one_moving     break_indicator   17.6%   37.3%    0.197    WEAK    ← actually OK
low_angular_vel          break_indicator   31.6%   16.1%    0.154    WEAK
both_upright             break_indicator   49.6%   91.1%    0.415    MODERATE ✓
both_at_base             break_indicator   61.9%   34.5%    0.274    MODERATE (partially inverted)
```

All continuous signals (break_score, rally_energy, state_score) show ~0.01–0.03
separation between rally and break frames — effectively random.

---

## What's Wrong and Why

### 1. `either_explosive` — INVERTED (highest priority fix)
```python
# Current code in motion_energy.py:
EXPLOSIVE_SPEED = 2.5   # m/s  ← brisk walk is 1.8–2.5 m/s
near_expl = (speed > 2.5) OR (accel > 4.0)
either_explosive = near_expl OR far_expl   # OR = one player triggers it
```
During breaks, the far player walks quickly to collect the shuttle (~2–3 m/s).
This single player fires `either_explosive = True` → pollutes rally_energy channel.
**This signal is actively hurting Phase 2.**

### 2. `EXPLOSIVE_SPEED` threshold too low
2.5 m/s = brisk human walk. Badminton rally sprint = 4–5 m/s.
Threshold needs to be 3.8–4.5 m/s to exclude walking.

### 3. `kb = smoothing_window × 3 = 15` frames → 40-frame transition lag
Boolean signals are smoothed over 15 frames before being used.
This means Phase 2 takes ~0.5s to react to a rally start/end.

### 4. Unused pose data
The following fields exist in `phase1/output/*_tracks_players.json`
but are **never read** by `motion_energy.py`:

| Field | Location | What it measures |
|-------|----------|-----------------|
| Wrist pixel position | `landmarks_xy[15]`, `landmarks_xy[16]` | Temporal diff = wrist velocity |
| Knee angle | `joint_angles.left_knee`, `right_knee` | Static value — flexion depth |
| Elbow angle | `joint_angles.left_elbow`, `right_elbow` | Arm extension |
| Arm elevation | `body_angles.left_arm_elevation` | Overhead shot position |
| Hip angle | `joint_angles.left_hip`, `right_hip` | Forward lean depth |

---

## New Signals to Evaluate

### S1. Wrist velocity — expected strongest rally signal
```
Source:  landmarks_xy[15] and [16], frame-to-frame pixel distance
Why:     Every shot (smash/clear/serve/drive) generates wrist speed 30–100px/frame.
         During breaks all 4 wrists move <10px/frame.
         Phase 3 already uses this as wrist_spike for shot detection —
         Phase 2 needs the continuous windowed version.
Signal:  max(near_wrist_speed, far_wrist_speed), 8-frame window
Expect:  Strong rally indicator. Separation > 0.30.
```

### S2. Knee flexion depth — expected strongest break indicator
```
Source:  joint_angles.left_knee + right_knee (already in tracks, never used as static value)
Why:     Walking/standing (break) = knees 160–175°.
         Athletic ready (rally) = knees 135–155°.
         Deep lunge = 100–130°.
         Clean biomechanical signal with no temporal computation needed.
Signal:  avg knee angle across both players, both knees
         > 158° = standing = break,  < 150° = bent = rally
Expect:  MODERATE to STRONG break indicator. Separation > 0.25.
```

### S3. Fix `either_explosive` — threshold + logic change
```
Current: speed > 2.5 m/s OR accel > 4.0 (catches walking)
Fix A:   speed > 4.0 m/s AND accel > 5.0 (requires real sprint)
Fix B:   Remove explosive from rally_energy entirely.
         Replace with wrist_velocity (S1) as the primary rally indicator.
Expect:  Removes inverted signal. Improves separation by ~0.09 from baseline.
```

### S4. Shuttle detection veto logic
```
Current: shuttle_in_flight is a weighted additive term (weight 0.15).
         TrackNetV3 detects shuttle in only 26.7% of frames.
Fix:     When shuttle IS detected with high confidence, treat as veto:
         rally_energy = max(rally_energy, 0.8)  ← override weak signals
         A confirmed in-flight shuttle is definitive proof of a rally.
Expect:  Eliminates false breaks during rallies where shuttle IS tracked.
```

### S5. Arm elevation (data already stored, never read)
```
Source:  body_angles.left_arm_elevation in tracks
Why:     High elevation (>60°) = overhead shot position = rally.
         Zero code to compute — just read the existing field.
Signal:  max(near_arm_elevation, far_arm_elevation) > 50° = rally
Expect:  WEAK to MODERATE rally signal. Adds overhead shot coverage.
```

### S6. Reduce smoothing window
```
Current: kb = smoothing_window × 3 = 15 frames → 40-frame lag
Fix:     kb = smoothing_window × 1 = 5 frames → ~12-frame lag
         This alone should cut boundary error from ~100f to ~60f.
Expect:  Boundary error improvement. No discrimination improvement.
```

---

## What This Experiment Does NOT Change

- `phase2/motion_energy.py` — not touched
- `phase2/run_rally_segmentation.py` — not touched
- `phase3/run_shot_classification.py` — not touched
- `phase4/` — not touched
- `phase5/` — not touched
- `backend/` (webapp) — not touched
- Any other `phase*/` code

All changes live inside `experiments/exp005_rule_based_signals/` only.

---

## Experiment Structure

```
exp005_rule_based_signals/
├── README.md                    ← this file
├── motion_energy_v2.py          ← modified copy of phase2/motion_energy.py
│                                   (new signals added, thresholds fixed)
├── run_exp005.py                ← runs motion_energy_v2 on IMG_3525 + match2,
│                                   saves energy JSON to output/
├── eval_exp005.py               ← calls phase2/eval_rule_based.py logic on
│                                   exp005 output to measure improvement
├── output/
│   ├── IMG_3525_energy_v2.json  ← per-frame signals (new version)
│   ├── IMG_3525_rallies_v2.json ← rally segmentation output
│   ├── IMG_3525_eval_v2.json    ← metrics vs ground truth
│   └── signal_comparison.json  ← side-by-side old vs new signal discrimination
└── results/
    └── summary.md               ← filled in after experiment runs
```

---

## Success Criteria

| Metric | Current | Target | Promote threshold |
|--------|---------|--------|------------------|
| Rally Frame F1 | 0.561 | ≥ 0.75 | ≥ 0.70 |
| Avg Rally IoU | 0.497 | ≥ 0.70 | ≥ 0.65 |
| Boundary error | ~100f | ≤ 45f | ≤ 60f |
| `either_explosive` discrim | 0.092 (NOISE) | ≥ 0.30 | ≥ 0.20 |
| New wrist_velocity discrim | — | ≥ 0.35 | ≥ 0.25 |
| New knee_flexion discrim | — | ≥ 0.30 | ≥ 0.20 |

If all "Promote threshold" targets are met → promote `motion_energy_v2.py`
to `phase2/motion_energy.py` and re-run full pipeline.

---

## Run Order

```bash
# Step 1: Run improved signals on IMG_3525
conda run -n vjepa2 python experiments/exp005_rule_based_signals/run_exp005.py \
    --video IMG_3525

# Step 2: Evaluate and compare vs baseline
conda run -n vjepa2 python experiments/exp005_rule_based_signals/eval_exp005.py \
    --video IMG_3525

# Step 3: Check results/summary.md
# Step 4: If passing, repeat for match2 (once Phase 2/3 is run on match2)
# Step 5: Decide promotion
```

---

## V-JEPA 2.1 Inference Status (parallel task)
Background inference jobs running during this experiment:
- PID 1962 → `exp004/output/IMG_3525_rallies_v21.json`
- PID 2034 → `exp004/output/match2_rallies_v21.json`

Check status: `ls -la experiments/exp004_phase4a_rally/output/`
