# Phase 1: Player Detection, Tracking & Pose Estimation

RT-DETR detection + ByteTrack tracking + MediaPipe Pose for badminton match analysis.  
Fixed end-view camera. Uses `court_config.json` from Phase 0.

## Architecture

```
Video Frames
    │
    ▼
┌──────────────┐
│  RT-DETR-L   │  person class only, conf ≥ 0.5
└──────┬───────┘
       │  raw detections
       ▼
┌──────────────┐
│  Court Filter │  foot-point inside court polygon (homography)
└──────┬───────┘
       │  court-filtered detections
       ▼
┌──────────────┐
│  ByteTrack   │  persistent track IDs, Kalman prediction
└──────┬───────┘
       │  tracked players
       ▼
┌──────────────┐
│  Role Assign  │  near/far via homography → court coords
└──────┬───────┘
       │
       ▼
┌──────────────┐
│ MediaPipe    │  33 landmarks per player (padded crop)
│ Pose         │  12 joint angles + 6 body angles
└──────┬───────┘
       │
       ▼
┌──────────────┐
│  Output      │  annotated video + JSON (tracks + pose + angles)
└──────────────┘
```

## Setup (EC2 g6.xlarge / L40S)

```bash
pip install ultralytics==8.3.0 --break-system-packages
pip install supervision==0.25.0 --break-system-packages
pip install lapx==0.5.10 --break-system-packages
pip install mediapipe==0.10.18 --break-system-packages
```

## Usage

```bash
# Full pipeline (detection + tracking + pose)
python run_tracking.py --video match.mp4 --court court_config.json

# Without pose (faster, detection + tracking only)
python run_tracking.py --video match.mp4 --court court_config.json --no-pose

# Compact JSON (smaller file, landmarks as flat arrays)
python run_tracking.py --video match.mp4 --court court_config.json --compact

# Validation (5 sample frames with diagnostic panels)
python validate.py --video match.mp4 --court court_config.json --n 5
```

## Computed Angles

### Joint Angles (12)
| Angle | Vertex | Useful For |
|-------|--------|------------|
| left/right_elbow | Elbow | Arm extension during shots |
| left/right_shoulder | Shoulder | Arm elevation, overhead reach |
| left/right_wrist | Wrist | Racket angle at impact |
| left/right_hip | Hip | Lunge depth, stance width |
| left/right_knee | Knee | Bend during ready position |
| left/right_ankle | Ankle | Foot positioning |

### Body Angles (6)
| Angle | Description | Useful For |
|-------|-------------|------------|
| torso_lean | Lateral lean, signed (+right, -left) | Balance analysis |
| trunk_flexion | Forward bend at hips | Reach analysis |
| left/right_arm_elevation | Arm angle relative to torso | Overhead vs underhand |
| head_tilt | Head vs vertical | Gaze direction proxy |
| leg_spread | Angle between knees at hip midpoint | Lunge/stance width |
| shoulder_tilt | Shoulder line vs horizontal | Body rotation |

## Output JSON Schema

```json
{
  "metadata": {
    "video": "match.mp4",
    "fps": 30,
    "pose_enabled": true,
    "pose_complexity": 1
  },
  "frames": [
    {
      "frame_idx": 0,
      "timestamp_sec": 0.0,
      "players": [
        {
          "track_id": 1,
          "role": "near",
          "bbox": [x1, y1, x2, y2],
          "confidence": 0.92,
          "foot_point": [cx, y2],
          "pose": {
            "valid": true,
            "confidence": 0.87,
            "landmarks": [
              {"name": "nose", "x": 450.2, "y": 310.5, "visibility": 0.95},
              ...
            ],
            "joint_angles": {
              "left_elbow": 145.2,
              "right_elbow": 92.1,
              "left_knee": 168.3,
              ...
            },
            "body_angles": {
              "torso_lean": -3.2,
              "trunk_flexion": 165.8,
              "right_arm_elevation": 78.4,
              ...
            }
          }
        }
      ]
    }
  ]
}
```

## Files

| File | Description |
|------|-------------|
| `run_tracking.py` | Main pipeline script |
| `validate.py` | Quick diagnostic on sample frames |
| `detector.py` | RT-DETR-L person detector |
| `tracker.py` | ByteTrack + role assignment |
| `court_geometry.py` | Homography-based court filtering |
| `pose_estimator.py` | MediaPipe pose + angle computation |
| `visualizer.py` | Draws boxes, skeletons, angles, court |
| `player_filter.py` | Downstream: filter tracks to selected players |
| `PlayerSelector.jsx` | UI: assign player IDs for downstream |
