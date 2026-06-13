# Phase 2: Rally Segmentation & Shuttle Tracking

## Overview

Phase 2 takes per-frame player data from Phase 1 and determines **when rallies happen**.
It uses a dual-channel scoring system — one channel detects break indicators, the other
detects rally indicators — cross-validated with TrackNetV3 shuttle tracking. The output
is a structured list of rally/break segments with timestamps, server identification,
and per-frame energy scores.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         PHASE 2 PIPELINE                                    │
│                                                                             │
│  ┌──────────────────┐         ┌──────────────────┐                         │
│  │ *_tracks_players  │         │  Original Video   │                        │
│  │ .json (Phase 1)   │         │  IMG_3525.mp4     │                        │
│  └────────┬─────────┘         └────────┬──────────┘                        │
│           │                            │                                    │
│           ▼                            ▼                                    │
│  ┌─────────────────┐         ┌──────────────────┐                          │
│  │  Motion Energy   │         │  TrackNetV3       │                         │
│  │  Calculator      │         │  Shuttle Detector │                         │
│  │  (13 player      │         │  (subprocess →    │                         │
│  │   signals)       │         │   CSV → X-bounds  │                         │
│  │                  │         │   filter)          │                        │
│  └────────┬─────────┘         └────────┬──────────┘                        │
│           │                            │                                    │
│           ▼                            ▼                                    │
│  ┌──────────────────────────────────────────────────┐                      │
│  │  Dual-Channel Scoring (per frame)                 │                     │
│  │                                                    │                    │
│  │  Channel A: Break Score (10 signals, sum=1.0)     │                     │
│  │    → "How confident are we this is a BREAK?"      │                     │
│  │                                                    │                    │
│  │  Channel B: Rally Energy (8 signals, sum=1.0)     │                     │
│  │    → "How confident are we this is a RALLY?"      │                     │
│  │                                                    │                    │
│  │  Combined:                                         │                    │
│  │    rally_conf  = rally_energy × (1 - break_score) │                     │
│  │    break_conf  = break_score × (1 - rally_energy) │                     │
│  │    state_score = rally_conf - break_conf           │                    │
│  │                  range: -1 (pure break)            │                     │
│  │                      to +1 (pure rally)            │                    │
│  └──────────────────────┬───────────────────────────┘                      │
│                         │                                                   │
│                         ▼                                                   │
│  ┌──────────────────────────────────────┐                                  │
│  │  Rally Detector (state machine)       │                                 │
│  │                                        │                                │
│  │  state_score < break_thresh → BREAK   │                                 │
│  │  state_score > rally_thresh → RALLY   │                                 │
│  │                                        │                                │
│  │  + min duration filters               │                                 │
│  │  + merge short gaps                   │                                 │
│  │  + server identification              │                                 │
│  └──────────────────────┬───────────────┘                                  │
│                         │                                                   │
│                         ▼                                                   │
│                  ┌──────────────┐                                           │
│                  │  Outputs:     │                                          │
│                  │  rallies.json │                                          │
│                  │  energy.json  │                                          │
│                  │  plot.png     │                                          │
│                  │  overlay.mp4  │                                          │
│                  │  shuttle.csv  │                                          │
│                  └──────────────┘                                           │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Prerequisites (Input from Phase 1)

```
Required:
  ../phase1/output/IMG_3525_tracks_players.json   ← filtered player tracks
  ../phase0/court_config.json                      ← homography + court dims

Optional (for shuttle + video outputs):
  ../IMG_3525.mp4                                  ← original match video
  TrackNetV3/ckpts/TrackNet_best.pt                ← TrackNetV3 weights
  TrackNetV3/ckpts/InpaintNet_best.pt              ← InpaintNet weights
```

**Fields consumed from tracks JSON:**

```
Per frame, per player:
  foot_point          → court-meter position, speed, acceleration
  role                → "near" or "far"
  pose.body_angles
    torso_lean        → body angle deviation (break/rally signal)
    trunk_flexion     → deep bend detection
    leg_spread        → leg stretch (rally signal)
  pose.joint_angles   → angular velocity between frames
  pose.landmarks_xy   → wrist height (arm-raised detection)
  bbox                → bbox area change, player proximity for shuttle filter
```

---

## Installation

```bash
# One-time setup
pip install pycocotools parse --break-system-packages

# TrackNetV3 setup (clones repo, downloads weights)
bash setup_tracknet.sh
```

---

## Files

| File | Purpose |
|------|---------|
| `run_rally_segmentation.py` | **Main pipeline** — orchestrates all steps |
| `motion_energy.py` | Dual-channel signal computation (10 break + 8 rally signals) |
| `shuttle_detector.py` | TrackNetV3 subprocess → CSV → X-bounds filter → state classification |
| `shuttle_video.py` | Shuttle trail overlay on original video |
| `rally_detector.py` | Break-first state machine → rally/break segments |
| `rally_plot.py` | 5-panel matplotlib timeline |
| `rally_video_overlay.py` | RALLY/BREAK banner + energy bar overlay on video |
| `court_skeleton_video.py` | Black bg + court wireframe + skeletons + shuttle trail |
| `setup_tracknet.sh` | TrackNetV3 clone + weights download |

---

## Run Instructions

### Full Pipeline (with shuttle detection)

```bash
cd ~/vjepa2/prolens/phase2

python run_rally_segmentation.py \
    --tracks ../phase1/output/IMG_3525_tracks_players.json \
    --court ../phase0/court_config.json \
    --video ../IMG_3525.mp4 \
    --break-thresh 0.20 \
    --min-break-conf 0.05 \
    --min-break 1.0 \
    --min-rally 1.0
```

### Without Shuttle (faster, skips TrackNetV3)

```bash
python run_rally_segmentation.py \
    --tracks ../phase1/output/IMG_3525_tracks_players.json \
    --court ../phase0/court_config.json \
    --video ../IMG_3525.mp4 \
    --no-shuttle \
    --break-thresh 0.20 \
    --min-break-conf 0.05 \
    --min-break 1.0 \
    --min-rally 1.0
```

### Court Skeleton Video (after pipeline completes)

```bash
python court_skeleton_video.py --video ../IMG_3525.mp4 \
    --tracks ../phase1/output/IMG_3525_tracks_players.json \
    --court ../phase0/court_config.json \
    --shuttle output/IMG_3525_shuttle_filtered.csv
```

### Pipeline Options

| Flag | Description | Default |
|------|-------------|---------|
| `--break-thresh` | state_score below this = break | `0.20` |
| `--rally-thresh` | state_score above this = rally | (same as break-thresh) |
| `--min-break-conf` | minimum break_confidence to confirm | `0.05` |
| `--min-break` | minimum break duration (sec) | `1.0` |
| `--min-rally` | minimum rally duration (sec) | `1.0` |
| `--merge-gap` | merge breaks within this gap (sec) | `1.0` |
| `--no-shuttle` | skip TrackNetV3 shuttle detection | off |

---

## Outputs

```
output/
├── IMG_3525_rallies.json             ← rally/break segments
├── IMG_3525_energy.json              ← per-frame dual-channel scores
├── IMG_3525_energy_plot.png          ← 5-panel timeline
├── IMG_3525_rallies_overlay.mp4      ← video with RALLY/BREAK banner
├── IMG_3525_shuttle.csv              ← raw TrackNetV3 CSV (all courts)
├── IMG_3525_shuttle_filtered.csv     ← filtered CSV (our court only)
├── IMG_3525_shuttle_trail.mp4        ← original video + shuttle trail
└── IMG_3525_court_skeleton.mp4       ← black bg + court + skeletons + shuttle
```

---

## Metric Definitions

### Body Angle (torso_lean)

The angle between vertical (perpendicular to floor) and the torso/spine line.

```
                  │ vertical
                  │
                  │╲ ← body angle
                  │ ╲
                  │  ╲ torso/spine
                  │   ╲
          ────────┴────╲────── floor
              mid-hip

  0° = perfectly upright (vertical and spine overlap)
 15° = slight lean (walking, standing casually)
 45° = moderate bend (reaching for shuttle)
 71° = deep lean (full lunge to retrieve shuttle)
 90° = horizontal (theoretical maximum)
```

**Measured from:** mid-hip point → mid-shoulder point, compared to vertical.
**Source landmark:** MediaPipe hips (23, 24) and shoulders (11, 12).
**Used in Phase 2:** `deep_body_dev` rally signal (weight 0.14) — deep deviation
indicates active play, not walking.

---

### Leg Stretch (leg_spread → normalized)

The angle between the two legs, measured at the hips.

```
  Standing (legs together):     Moderate lunge:         Deep lunge/split:

          O                          O                        O
          |                         /|                       /|\
          |     ≈ 15-20°           / |    ≈ 70°            / | \   ≈ 120°
          |                       /  |                    /  |  \
         /|\                     /    \                  /   |   \
        / | \                   /      \                /    |    \
       |  |  |                 /        \              /     |     \
  Leg Stretch: 0.00      Leg Stretch: 0.50      Leg Stretch: 1.00
```

**Raw value:** `leg_spread` in degrees (angle at hip between left and right thigh).
**Display normalization:** `leg_norm = (leg_spread - 20) / 100`

| leg_spread | Leg Stretch | Meaning |
|-----------|-------------|---------|
| ≤ 20° | 0.00 | Standing, legs together |
| 45° | 0.25 | Walking stride |
| 70° | 0.50 | Moderate lunge |
| 95° | 0.75 | Deep lunge |
| ≥ 120° | 1.00 | Full split / maximum stretch |

**Source landmark:** MediaPipe hips (23, 24) and knees (25, 26).
**Used in Phase 2:** `deep_leg_stretch` rally signal (weight 0.10) — wide stance
indicates active rally movement.

---

### Trunk Flexion

Forward/backward bend of the entire torso.

```
  Upright (~170°):        Moderate bend (~130°):     Deep bend (~90°):

       O                       O                       O──
       |                      /                       /
       |                     /                       /
       |                    /                       /
      ─┴─                 ─┴─                     ─┴─
  trunk_flexion: 170°   trunk_flexion: 130°    trunk_flexion: 90°
```

**Measured from:** Angle between shoulder→hip line and hip→knee line.
**0° = fully folded, 180° = perfectly straight.**

---

### Angular Velocity

Rate of change of joint angles between consecutive frames.

```
  Frame N:    elbow = 120°
  Frame N+1:  elbow = 85°
  Angular velocity = |120 - 85| = 35°/frame

  Walking:     angular velocity ≈ 2-5°/frame  (smooth, slow)
  Rally swing: angular velocity ≈ 20-50°/frame (explosive)
```

**Computed for:** All 12 joint angles, averaged across both players.
**Used in Phase 2:**
  - `high_angular_vel` rally signal (weight 0.16) — KEY differentiator
  - `low_angular_vel` break signal (weight 0.12) — confirms walking, not playing

---

### Frame Differencing (frame_diff_energy)

Global pixel-level change between consecutive video frames.

```
  Still scene:     frame_diff ≈ 0.02 (sensor noise only)
  Walking:         frame_diff ≈ 0.10-0.30 (moderate motion)
  Rally action:    frame_diff ≈ 0.15-0.50 (fast movement)
  Scene change:    frame_diff ≈ 0.80+ (camera move, lights)
```

**Important:** Walking to collect the shuttle can generate MORE frame differencing
than actual rally play. This is why `high_frame_diff` has low weight (0.05)
in the rally channel.

---

## Dual-Channel Signal Architecture

### Channel A: Break Score (10 signals)

Signals that indicate the rally is NOT happening.

| Signal | Weight | Source | Fires when |
|--------|--------|--------|-----------|
| `both_at_base` | 0.12 | foot_point vs ready position | Both players near center baseline |
| `shuttle_grounded` | 0.15 | TrackNetV3 state | Shuttle on floor or not visible |
| `net_approach` | 0.08 | foot_point vs net line | Either player walking to net |
| `both_walk_still` | 0.10 | speed + acceleration | Both players walking or still |
| `one_still_one_move` | 0.12 | speed per player | One player still, other walking (collecting shuttle) |
| `low_angular_vel` | 0.12 | joint angle changes | Both players have low joint angular velocity |
| `upright_posture` | 0.10 | torso_lean | Both players standing upright |
| `service_diagonal` | 0.08 | foot_points | Players in diagonal service positions |
| `players_close` | 0.06 | inter-player distance | Players close together (< 6m) |
| `arm_raised` | 0.07 | wrist landmark height | Server holding shuttle above shoulder |

**Key insight:** The signals `one_still_one_move`, `low_angular_vel`, and `upright_posture`
were added specifically to detect **walking breaks** (collecting shuttle, returning to
position) which generate enough motion to look like rallies to simple speed-based detectors.

---

### Channel B: Rally Energy (8 signals)

Signals that indicate active rally play.

| Signal | Weight | Source | Fires when |
|--------|--------|--------|-----------|
| `explosive_move` | 0.18 | speed + acceleration | Burst of speed or acceleration |
| `shuttle_in_flight` | 0.15 | TrackNetV3 state | Shuttle detected and moving |
| `high_angular_vel` | 0.16 | joint angle changes | Fast joint swings (racquet swing) |
| `deep_body_dev` | 0.14 | torso_lean | Deep lean/lunge/reach |
| `deep_leg_stretch` | 0.10 | leg_spread | Wide leg stance (lunge) |
| `high_frame_diff` | 0.05 | pixel differencing | Scene motion (low weight — unreliable) |
| `high_torso_dyn` | 0.10 | torso_lean rate of change | Rapid upper body rotation |
| `far_apart_moving` | 0.12 | distance + speed | Players far apart and both moving |

---

### Score Combination

```
Per frame:
  break_score  = weighted sum of Channel A signals  (0 to 1)
  rally_energy = weighted sum of Channel B signals  (0 to 1)

Cross-validation:
  rally_conf  = rally_energy × (1 - break_score)   ← rally suppressed by break signals
  break_conf  = break_score × (1 - rally_energy)   ← break suppressed by rally signals

  state_score = rally_conf - break_conf             ← range: -1 to +1

Decision:
  state_score < 0.20  → BREAK
  state_score ≥ 0.20  → RALLY
```

---

## TrackNetV3 Shuttle Detection

### How it works

```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│  Frame N-2   │     │  Frame N-1   │     │  Frame N     │
│              │     │              │     │              │
│      🏸      │     │        🏸    │     │          🏸  │
└──────┬───────┘     └──────┬───────┘     └──────┬───────┘
       │                    │                    │
       └────────────────────┼────────────────────┘
                            ▼
                   ┌──────────────────┐
                   │  TrackNetV3 CNN   │
                   │  3-frame input    │
                   │  → heatmap        │
                   │  → argmax (x, y)  │
                   └────────┬─────────┘
                            │
                            ▼
                   ┌──────────────────┐
                   │  CSV output       │
                   │  Frame,Vis,X,Y    │
                   │  1529 rows        │
                   └────────┬─────────┘
                            │
                            ▼
                   ┌──────────────────┐
                   │  X-bounds filter  │   ← rejects adjacent court
                   │  (court sideline  │
                   │   interpolation)  │
                   └────────┬─────────┘
                            │
                            ▼
                   ┌──────────────────┐
                   │  State classifier │
                   │  speed-based:     │
                   │  moving → FLIGHT  │
                   │  still → GROUND   │
                   │  gone → NOT_VIS   │
                   └──────────────────┘
```

### Adjacent Court Filtering (X-bounds)

```
Your court (end-view, trapezoid):

     far-left (109)─────────far-right (657)     ← narrow at far end
         \                         /
          \   OUR COURT           /
           \   shuttle OK ✓      /
            \                   /
             \                 /
    near-left (935)────near-right (1956)         ← wide at near end


Adjacent court shuttle at x=700+  → OUTSIDE sidelines → REJECTED
Our shuttle at x=400              → INSIDE sidelines  → KEPT ✓
```

For any Y level, the filter interpolates the left and right sideline X positions
from the court polygon, adds 15% margin, and checks if the shuttle's X falls
between them. Works for any camera angle (end-view, corner-view, side-view).

### Shuttle State Classification

| State | Condition | Break weight | Rally weight |
|-------|-----------|-------------|-------------|
| `IN_FLIGHT` | Detected + avg speed > 3 px/frame | 0.0 | 1.0 |
| `ON_GROUND` | Detected + stationary for 5+ frames | 1.0 | 0.0 |
| `NOT_VISIBLE` | Not detected | 0.7 | 0.0 |

### Two CSV outputs

```
IMG_3525_shuttle.csv              ← raw TrackNetV3 (includes adjacent court)
IMG_3525_shuttle_filtered.csv     ← after X-bounds filter (our court only)
```

The filtered CSV is used by `court_skeleton_video.py` for shuttle trail rendering.

---

## Rally Detector State Machine

```
                    ┌─────────┐
                    │  START  │
                    │ (BREAK) │
                    └────┬────┘
                         │
            state_score > rally_thresh?
                    ┌────┴────┐
                    │  RALLY  │◄──────────────────────┐
                    └────┬────┘                       │
                         │                             │
            state_score < break_thresh?               │
            AND break_conf > min_break_conf?           │
                    ┌────┴────┐                       │
                    │  BREAK  │                       │
                    └────┬────┘                       │
                         │                             │
            duration > min_break?                     │
                YES: confirm break                     │
                NO: revert to RALLY ──────────────────┘
```

**Post-processing:**
- Rallies shorter than `--min-rally` are absorbed into surrounding breaks
- Breaks shorter than `--min-break` are absorbed into surrounding rallies
- Adjacent breaks within `--merge-gap` are merged

---

## Output JSON Schemas

### rallies.json

```json
{
  "rallies": [
    {
      "rally_idx": 1,
      "start_frame": 36,
      "end_frame": 210,
      "start_time": 1.2,
      "end_time": 7.0,
      "duration": 5.8,
      "server": "near",
      "server_confidence": 0.80,
      "avg_rally_conf": 0.55
    }
  ],
  "breaks": [
    {
      "break_idx": 1,
      "start_frame": 0,
      "end_frame": 35,
      "start_time": 0.0,
      "end_time": 1.17,
      "duration": 1.17,
      "avg_break_score": 0.20
    }
  ],
  "summary": {
    "total_rallies": 4,
    "total_breaks": 4,
    "rally_time_sec": 45.4,
    "break_time_sec": 7.0,
    "rally_pct": 87,
    "serves": {"near": 1, "far": 3}
  }
}
```

### energy.json (per-frame)

```json
{
  "metadata": { "fps": 30, "total_frames": 1529 },
  "frames": [
    {
      "frame_idx": 0,
      "t": 0.0,
      "break_score": 0.197,
      "rally_energy": 0.197,
      "break_conf": 0.155,
      "rally_conf": 0.042,
      "state_score": -0.113,
      "near_speed": 0.0,
      "far_speed": 0.0,
      "inter_player_dist": 8.5,
      "frame_diff": 0.023,
      "both_at_base": false,
      "one_still_one_moving": true,
      "low_angular_vel": true,
      "both_upright": true,
      "either_explosive": false,
      "shuttle_state": "not_visible"
    }
  ]
}
```

---

## Known Limitations

| Issue | Current Solution | Status |
|-------|-----------------|--------|
| Walking breaks look like rallies (high frame diff) | 3 new break signals: one_still_one_move, low_angular_vel, upright_posture | ✅ Improved |
| Adjacent court shuttle detected | X-bounds sideline filter | ✅ Fixed |
| TrackNetV3 outputs in original resolution (not 512x288) | Parser doesn't scale coordinates | ✅ Fixed |
| TrackNetV3 flickers between adjacent shuttles | X-bounds filter rejects out-of-court detections | ✅ Handled |
| Shuttle not detected when in player's hand | NOT_VISIBLE gets 0.7 break weight (uncertain) | ⚠️ Partial |
| Rally thresholds need tuning per video | Adjustable via CLI flags | ⚠️ Manual |
| Server identification accuracy | Based on who moves first after break | ⚠️ Approximate |

---

## Quick Reference: Complete Phase 2 Run

```bash
cd ~/vjepa2/prolens/phase2

# One-time setup
pip install pycocotools parse --break-system-packages
bash setup_tracknet.sh

# Full pipeline (with shuttle)
python run_rally_segmentation.py \
    --tracks ../phase1/output/IMG_3525_tracks_players.json \
    --court ../phase0/court_config.json \
    --video ../IMG_3525.mp4 \
    --break-thresh 0.20 \
    --min-break-conf 0.05 \
    --min-break 1.0 \
    --min-rally 1.0

# Court skeleton video (with filtered shuttle trail)
python court_skeleton_video.py --video ../IMG_3525.mp4 \
    --tracks ../phase1/output/IMG_3525_tracks_players.json \
    --court ../phase0/court_config.json \
    --shuttle output/IMG_3525_shuttle_filtered.csv
```

---

## What Goes Into Phase 3

Phase 3 (Shot Classification) will consume:

```
From Phase 2:
  rallies.json         → rally boundaries (process shots within each rally)
  shuttle_filtered.csv → shuttle trajectory per rally (shot endpoint detection)

From Phase 1:
  *_tracks_players.json → player pose per frame within each rally

Shot classification targets:
  - Serve type (forehand/backhand, high/low, short/long)
  - Clear / drop / smash / drive / net shot / lift
  - Shot placement (cross-court, straight, to body)
  - Shot timing relative to shuttle trajectory
```
