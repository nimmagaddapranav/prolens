# Phase 1: Player Detection, Tracking & Pose Estimation

## Overview

Phase 1 takes raw badminton match video and produces structured per-frame data:
player positions in court meters, 33-point skeletal pose, joint angles, body angles,
and role assignments (near/far). This data feeds directly into Phase 2 (rally segmentation).

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         PHASE 1 PIPELINE                                │
│                                                                         │
│  ┌──────────┐    ┌───────────────┐    ┌───────────┐    ┌────────────┐  │
│  │  Video    │───►│  RT-DETR-X    │───►│  Court    │───►│  BoT-SORT  │  │
│  │  Frame    │    │  (person det) │    │  Filter   │    │  Tracker   │  │
│  └──────────┘    └───────────────┘    └───────────┘    └─────┬──────┘  │
│                                                              │         │
│                   Detects all          Rejects people        │         │
│                   persons in           outside court     Assigns       │
│                   frame (COCO          polygon (pixel    persistent    │
│                   class 0)             + court-meter     IDs +         │
│                                        bounds)           shirt-color   │
│                                                          re-ID         │
│                                                              │         │
│                                                              ▼         │
│                                                    ┌──────────────┐    │
│                                                    │  Role        │    │
│                                                    │  Assignment  │    │
│                                                    │  (majority   │    │
│                                                    │   vote on    │    │
│                                                    │   court pos) │    │
│                                                    └──────┬───────┘    │
│                                                           │            │
│                                                           ▼            │
│                  ┌──────────────┐                ┌──────────────┐      │
│                  │  MediaPipe   │◄───────────────│  Tracked     │      │
│                  │  Pose        │                │  Players     │      │
│                  │  (33 points) │                │  [near, far] │      │
│                  └──────┬───────┘                └──────────────┘      │
│                         │                                              │
│                         ▼                                              │
│                  ┌──────────────┐                                      │
│                  │  Angle       │                                      │
│                  │  Computation │                                      │
│                  │  12 joint +  │                                      │
│                  │  6 body      │                                      │
│                  └──────┬───────┘                                      │
│                         │                                              │
│                         ▼                                              │
│                  ┌──────────────┐                                      │
│                  │  *_tracks    │                                      │
│                  │  .json       │──────────────────► Phase 2           │
│                  └──────────────┘                                      │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Prerequisites (Input from Phase 0)

Phase 0 produces `court_config.json` which Phase 1 requires. It contains:

```
court_config.json
├── homography_pixel_to_court    ← 3x3 matrix: pixel coords → court meters
├── homography_court_to_pixel    ← 3x3 matrix: court meters → pixel coords
├── court_dimensions
│   ├── length: 13.4             ← full court length (meters)
│   ├── width_doubles: 6.1       ← doubles court width
│   ├── width_singles: 5.18      ← singles court width
│   ├── singles_offset: 0.46     ← sideline offset
│   ├── net: 6.7                 ← net position (meters from near baseline)
│   ├── short_svc_near: 4.72     ← short service line (near)
│   ├── short_svc_far: 8.68      ← short service line (far)
│   ├── long_svc_near: 0.76      ← long service line (near)
│   ├── long_svc_far: 12.64      ← long service line (far)
│   └── center_x: 3.05           ← center line x
├── frame_size
│   ├── width: 1920
│   └── height: 1080
└── pixel_points                  ← reference pixel landmarks
```

**Expected folder structure before starting Phase 1:**

```
prolens/
├── phase0/
│   ├── court_config.json         ← REQUIRED
│   └── court_mask.png            ← optional (for Phase 2)
├── phase1/                       ← all Phase 1 .py files go here
│   └── output/                   ← created automatically
├── phase2/                       ← Phase 2 files (later)
└── IMG_3525.mp4                  ← match video
```

---

## Installation

```bash
# One-time setup (on EC2 g6.xlarge with L40S GPU)
pip install ultralytics==8.3.0 lapx==0.5.10 mediapipe==0.10.18 --break-system-packages

# RT-DETR-X weights download automatically on first run (~130MB)
```

**Hardware:** Tested on EC2 g6.xlarge (NVIDIA L40S 48GB VRAM, 4 vCPUs, 16GB RAM).
Processing speed: ~6 fps with pose, ~15 fps without pose.

---

## Files

### Core Pipeline (run in order)

| # | File | Purpose |
|---|------|---------|
| 1 | `validate.py` | Quick diagnostic on 5 sample frames — verifies detector, court filter, tracker all work |
| 2 | `run_tracking.py` | **Main pipeline** — produces `*_tracks.json` and `*_tracked.mp4` |
| 3 | `PlayerSelector.jsx` | UI artifact — upload a tracked frame + JSON, assign NEAR/FAR IDs, export `player_config.json` |
| 4 | `player_filter.py` | Filters `*_tracks.json` to selected players → `*_tracks_players.json` |
| 5 | `run_dashboard.py` | Reads filtered JSON + video → 4 dashboard videos |
| 6 | `court_skeleton_video.py` | Reads filtered JSON → court wireframe + skeleton video on black background |

### Modules (imported by pipeline scripts)

| File | Purpose |
|------|---------|
| `detector.py` | RT-DETR-X person detector (COCO class 0, conf≥0.5) |
| `tracker.py` | BoT-SORT tracker + shirt-color re-ID + majority-vote role assignment |
| `court_geometry.py` | Homography projection, asymmetric court polygon filter, side classification |
| `pose_estimator.py` | MediaPipe Pose: 33 landmarks → 12 joint angles + 6 body angles |
| `visualizer.py` | Draws bounding boxes, skeletons, angles, court overlay on video frames |
| `dashboard_visualizer.py` | Composite dashboard: bird's-eye map, masked court, annotated frame |

---

## Run Instructions

### Step 1: Validate (quick test)

```bash
cd ~/vjepa2/prolens/phase1

python validate.py --video ../IMG_3525.mp4 \
    --court ../phase0/court_config.json \
    --n 5
```

**What it checks:** detector loads, court polygon projects correctly, tracker produces IDs,
pose estimation returns landmarks. Saves 5 diagnostic images to `output/`.

**Expected output:**
```
[Validate] Processing frame 0 ...
  Detections: 5 → Court filtered: 2 → Tracked: 2
  Player ID:1 [near] conf=0.95 foot=(1200, 900)
  Player ID:3 [far] conf=0.87 foot=(400, 600)
  Poses: 2 valid / 2 total
```

### Step 2: Full Tracking Pipeline

```bash
python run_tracking.py --video ../IMG_3525.mp4 \
    --court ../phase0/court_config.json \
    --compact
```

**Options:**

| Flag | Description | Default |
|------|-------------|---------|
| `--model-size x` | RT-DETR model: `l` (large) or `x` (extra-large) | `x` |
| `--det-conf 0.5` | Detection confidence threshold | `0.5` |
| `--track-thresh 0.3` | BoT-SORT high association threshold | `0.3` |
| `--track-buffer 300` | Frames to keep lost tracks alive (10s at 30fps) | `300` |
| `--compact` | Compact JSON (landmarks as arrays, not dicts) | off |
| `--no-pose` | Skip pose estimation (faster, detection+tracking only) | off |
| `--tracks-only` | JSON only, skip annotated video output | off |
| `--max-frames 300` | Process only first N frames (for testing) | all |

**Outputs:**
```
output/
├── IMG_3525_tracks.json       ← full tracks (all detected persons)
└── IMG_3525_tracked.mp4       ← annotated video with boxes, IDs, skeletons
```

**Console shows stable IDs:**
```
Frame 100/1529 (6.2 fps) | det: 6 → court: 2 → tracked: 2 [near=ID:1 far=ID:3]
Frame 200/1529 (6.3 fps) | det: 5 → court: 2 → tracked: 2 [near=ID:1 far=ID:3]
```

### Step 3: Player ID Assignment (UI)

Open the `PlayerSelector.jsx` artifact in Claude chat:
1. Upload a frame from `IMG_3525_tracked.mp4` (screenshot any frame showing both players)
2. Upload `output/IMG_3525_tracks.json`
3. Click NEAR for the near player's ID, FAR for the far player's ID
4. Click **Export player_config.json**
5. Save `player_config.json` into the `phase1/` directory

**Exported format:**
```json
{
  "player_assignments": {
    "near_player": { "track_id": 1 },
    "far_player": { "track_id": 3 }
  }
}
```

### Step 4: Filter to Selected Players

```bash
python player_filter.py --config player_config.json \
    --tracks output/IMG_3525_tracks.json
```

**Output:** `output/IMG_3525_tracks_players.json` — contains only the two selected players.

### Step 5: Dashboard Videos

```bash
python run_dashboard.py --video ../IMG_3525.mp4 \
    --tracks output/IMG_3525_tracks_players.json \
    --court ../phase0/court_config.json
```

**Note:** Dashboard reads from pre-filtered JSON (no re-detection). Much faster.

**Outputs:**
```
output/
├── IMG_3525_dashboard.mp4     ← composite (all panels in one video)
├── IMG_3525_birdeye.mp4       ← bird's-eye court map with position trails
├── IMG_3525_annotated.mp4     ← original video + bounding boxes + skeletons
└── IMG_3525_masked.mp4        ← black background, court lines, skeletons, angles
```

### Step 6: Court Skeleton Video (optional)

```bash
python court_skeleton_video.py --video ../IMG_3525.mp4 \
    --tracks output/IMG_3525_tracks_players.json \
    --court ../phase0/court_config.json
```

**Output:** `output/IMG_3525_court_skeleton.mp4` — full-resolution black background with
red court lines, net, player skeletons (green=near, pink=far), body angle + leg stretch annotations.

---

## Detection & Filtering Pipeline Detail

```
RT-DETR-X detects 6 persons in frame
     │
     ▼
┌────────────────────────────────────────────────┐
│ COURT POLYGON FILTER (court_geometry.py)        │
│                                                  │
│ 1. Foot point = bottom-center of bbox            │
│                                                  │
│ 2. Check pixel polygon:                          │
│    • Near side (bottom of frame): expanded 15%   │
│    • Sidelines: expanded 15%                     │
│    • Far side (top of frame): 0% expansion       │
│      (tight — rejects spectators behind          │
│       far baseline)                              │
│                                                  │
│ 3. Why asymmetric?                               │
│    • Homography is unstable at far baseline      │
│      (near vanishing point)                      │
│    • Court-meter check fails there               │
│    • Tight pixel polygon is the only reliable    │
│      filter at the far end                       │
│                                                  │
│ Result: 6 detections → 2-3 on court              │
└────────────────────────────────────────────────┘
```

---

## Tracking & Role Assignment Detail

```
┌─────────────────────────────────────────────────┐
│ BoT-SORT TRACKER (tracker.py)                    │
│                                                   │
│ Advantages over ByteTrack:                        │
│ • Camera motion compensation (sparse optical flow)│
│ • Better Kalman filter (XYWH state space)         │
│ • Proximity threshold for spatial association      │
│                                                   │
│ Parameters:                                       │
│   track_buffer = 300 (10 sec — far player can     │
│                       disappear for several sec)  │
│   track_high_thresh = 0.3 (low for far player)    │
│   track_low_thresh = 0.05 (catches edge cases)    │
│   proximity_thresh = 0.5 (spatial association)     │
│   gmc_method = sparseOptFlow (camera motion)      │
│                                                   │
│ + SHIRT-COLOR RE-ID:                              │
│   When BoT-SORT assigns new ID after occlusion:   │
│   1. Extract HSV histogram from upper 40% of bbox │
│      (shirt region, ignores legs/shoes)            │
│   2. Compare with lost player's stored histogram   │
│   3. If correlation > 0.5 → remap new ID to old   │
│   Handles: coach/bystander overlap on court        │
└─────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────┐
│ ROLE ASSIGNMENT                                   │
│                                                   │
│ foot_point → homography → court_y (meters)        │
│                                                   │
│ court_y < 6.7m (net) → vote "near"               │
│ court_y ≥ 6.7m (net) → vote "far"                │
│                                                   │
│ Role = majority vote across all frames            │
│ (player on near side 95% of time → role = "near") │
│                                                   │
│ Conflict: two tracks claim "far"                  │
│ → most votes wins, loser gets "near" or "unknown" │
└─────────────────────────────────────────────────┘
```

---

## Pose Estimation Detail

```
┌─────────────────────────────────────────────────┐
│ MEDIAPIPE POSE (pose_estimator.py)               │
│                                                   │
│ Input: player bbox crop (padded 15%)              │
│ Output per player:                                │
│                                                   │
│ 33 Landmarks (x, y, visibility):                  │
│   0: nose                                         │
│   11-12: shoulders                                │
│   13-14: elbows                                   │
│   15-16: wrists                                   │
│   23-24: hips                                     │
│   25-26: knees                                    │
│   27-28: ankles                                   │
│   ... (full MediaPipe body)                       │
│                                                   │
│ 12 Joint Angles (degrees):                        │
│   left_shoulder, right_shoulder                   │
│   left_elbow, right_elbow                         │
│   left_hip, right_hip                             │
│   left_knee, right_knee                           │
│   left_ankle, right_ankle                         │
│   left_wrist, right_wrist                         │
│                                                   │
│ 6 Body Angles (degrees):                          │
│   torso_lean      ← lateral tilt (-/+ degrees)   │
│   trunk_flexion   ← forward bend (~170° upright)  │
│   shoulder_tilt   ← shoulder line angle           │
│   shoulder_rotation ← arm twist                   │
│   hip_rotation    ← hip twist                     │
│   leg_spread      ← angle between legs            │
│                     (~30° standing, 100°+ lunge)  │
└─────────────────────────────────────────────────┘
```

---

## Output JSON Schema

`*_tracks.json` / `*_tracks_players.json`:

```json
{
  "metadata": {
    "video": "IMG_3525.mp4",
    "fps": 30,
    "resolution": [1920, 1080],
    "total_frames": 1529,
    "processed_frames": 1529,
    "model_size": "x",
    "pose_enabled": true,
    "pose_complexity": 1,
    "player_filter": {
      "near_track_id": 1,
      "far_track_id": 3,
      "entries_before": 3262,
      "entries_after": 3010
    }
  },
  "frames": [
    {
      "frame_idx": 0,
      "timestamp_sec": 0.0,
      "raw_detections": 6,
      "court_filtered": 2,
      "players": [
        {
          "track_id": 1,
          "role": "near",
          "bbox": [980.5, 420.2, 1280.1, 1020.8],
          "confidence": 0.95,
          "foot_point": [1130.3, 1020.8],
          "pose": {
            "valid": true,
            "confidence": 0.87,
            "landmarks_xy": [[x,y], ...],
            "landmarks_vis": [0.95, ...],
            "joint_angles": {
              "left_elbow": 145.2,
              "right_elbow": 88.5,
              "left_knee": 155.0,
              "right_knee": 170.2,
              ...
            },
            "body_angles": {
              "torso_lean": -3.2,
              "trunk_flexion": 165.8,
              "shoulder_tilt": 88.5,
              "leg_spread": 45.0,
              ...
            }
          }
        },
        {
          "track_id": 3,
          "role": "far",
          "bbox": [300.1, 480.5, 520.3, 660.2],
          "confidence": 0.87,
          "foot_point": [410.2, 660.2],
          "pose": { "valid": true, ... }
        }
      ]
    }
  ]
}
```

---

## player_config.json Schema

```json
{
  "player_assignments": {
    "near_player": { "track_id": 1 },
    "far_player": { "track_id": 3 }
  },
  "metadata": {
    "source_tracks": "IMG_3525_tracks.json",
    "assigned_at": "2026-03-13T12:00:00.000Z"
  }
}
```

---

## Dashboard Outputs Detail

| Video | Content | Keys on |
|-------|---------|---------|
| `*_dashboard.mp4` | All panels composited | Role |
| `*_birdeye.mp4` | Bird's-eye court map, position dots (green=near, pink=far), movement trails, speed, cumulative distance | **Role** (not ID) — trails stay continuous even if ID changes |
| `*_annotated.mp4` | Original video + bounding boxes + skeletons + joint angle labels | Role colors |
| `*_masked.mp4` | Black background, red court lines, net, player skeletons, body angle + leg stretch annotations | Role colors |
| `*_court_skeleton.mp4` | Full-res black background, red court wireframe in camera perspective, net (yellow), skeletons, body angles, leg stretch | Role colors |

**Important:** Dashboard reads from pre-filtered JSON (`*_tracks_players.json`), not re-running detection. This ensures consistent IDs and is much faster.

---

## What Goes Into Phase 2

Phase 2 (Rally Segmentation) reads `*_tracks_players.json` and extracts:

```
Phase 1 Output                          Phase 2 Usage
──────────────────────────────────────── ────────────────────────────
foot_point + homography                → court-meter displacement, speed, acceleration
                                         (per player per frame)

role ("near"/"far")                    → which player is which for all signals

pose.body_angles.torso_lean            → body angle deviation from upright (rally signal)
pose.body_angles.trunk_flexion         → deep lunge/crouch detection
pose.body_angles.leg_spread            → leg stretch (rally signal, weight 0.10)

pose.joint_angles (12 angles)          → angular velocity between frames (rally signal)

bbox                                   → bbox area change (secondary signal)

foot_point (near) vs READY_POSITIONS   → "both at base" (break signal, weight 0.18)

foot_point (near+far) distance         → inter-player distance (break/rally signal)

pose.landmarks_xy[15,16] (wrists)     → arm-raised detection (pre-serve, break signal)
```

**Phase 2 dual-channel architecture uses these to compute:**

| Channel A: Break Score (7 signals) | Channel B: Rally Energy (8 signals) |
|-------------------------------------|--------------------------------------|
| Both at ready position (0.18) | Explosive movement (0.17) |
| Shuttle grounded (0.18) | Shuttle in flight (0.15) |
| Net approach (0.15) | High angular velocity (0.14) |
| Both walking/still (0.15) | Deep body deviation (0.12) |
| Service box diagonal (0.12) | Deep leg stretch (0.10) |
| Players close together (0.12) | High frame differencing (0.12) |
| Arm raised pre-serve (0.10) | High torso dynamics (0.08) |
|  | Far apart and moving (0.12) |

---

## Known Limitations & Edge Cases

| Issue | Current Solution | Status |
|-------|-----------------|--------|
| Spectator behind far baseline | Tight polygon (0% far expansion) | ✅ Fixed |
| Coach/bystander ON court overlaps player | Shirt-color re-ID restores ID | ✅ Handled |
| Far player jumps at baseline | BoT-SORT maintains track through brief gaps; color re-ID as backup | ⚠️ ID may change briefly |
| Far player ID changes (3→6→18) | Roles stay consistent (keyed by court position); dashboard keyed by role | ✅ Roles stable |
| Adjacent court players detected | Court polygon filter rejects them | ✅ Fixed |
| Homography unstable at far baseline | Court-meter check skipped; pixel polygon used instead | ✅ Workaround |
| End-switch (players swap sides) | Not yet handled — needs manual re-assignment | ❌ Future |
| Doubles (4 players) | Tracker supports it (no singles constraint); needs UI update for 4 IDs | ⚠️ Partial |

---

## Quick Reference: Complete Run Sequence

```bash
cd ~/vjepa2/prolens/phase1

# 1. Validate
python validate.py --video ../IMG_3525.mp4 --court ../phase0/court_config.json --n 5

# 2. Full tracking
python run_tracking.py --video ../IMG_3525.mp4 --court ../phase0/court_config.json --compact

# 3. PlayerSelector UI → export player_config.json

# 4. Filter
python player_filter.py --config player_config.json --tracks output/IMG_3525_tracks.json

# 5. Dashboard
python run_dashboard.py --video ../IMG_3525.mp4 \
    --tracks output/IMG_3525_tracks_players.json \
    --court ../phase0/court_config.json

# 6. Court skeleton video
python court_skeleton_video.py --video ../IMG_3525.mp4 \
    --tracks output/IMG_3525_tracks_players.json \
    --court ../phase0/court_config.json

# ═══ Move to Phase 2 ═══
cd ../phase2

python run_rally_segmentation.py \
    --tracks ../phase1/output/IMG_3525_tracks_players.json \
    --court ../phase0/court_config.json \
    --video ../IMG_3525.mp4
```
