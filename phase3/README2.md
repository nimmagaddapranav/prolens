# Phase 3: Shot Detection & Classification — Design Document

## 1. Overview

Phase 3 detects individual shot moments within rallies and classifies each shot
by type. It uses a **hybrid approach**: V-JEPA 2 as the primary classifier
(requires labeled training data) with a rule-based fallback for immediate results
before training data exists.

```
INPUT                               OUTPUT
─────────────────────               ──────────────────────
rallies.json (Phase 2)              shots.json (per-shot moments)
shuttle_filtered.csv (Phase 2)      match_analysis.json (classified shots)
tracks_players.json (Phase 1)       clips/ (32-frame video clips)
court_config.json (Phase 0)         labels.csv (from labeling tool)
IMG_3525.mp4 (original video)       shot_model.pt (trained V-JEPA 2 probe)
```

---

## 2. Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         PHASE 3 PIPELINE                                │
│                                                                         │
│  Step 1: SHOT DETECTION                                                 │
│  ┌─────────────┐    ┌────────────────┐    ┌──────────────────┐         │
│  │ rallies.json │───►│ Shot Detector   │───►│ shots.json       │        │
│  │ shuttle.csv  │    │ (shuttle reversal│   │ [{frame, player, │        │
│  │ tracks.json  │    │  + wrist spike)  │   │   clip_range}]   │        │
│  └─────────────┘    └────────────────┘    └────────┬─────────┘         │
│                                                     │                   │
│  Step 2: CLIP EXTRACTION                            │                   │
│  ┌──────────────┐                                   │                   │
│  │ Original      │──┐                               │                   │
│  │ Video         │  │   ┌────────────────┐          │                   │
│  └──────────────┘  ├──►│ Clip Extractor  │◄─────────┘                  │
│  ┌──────────────┐  │   │ (32-frame clips │                              │
│  │ tracks.json   │──┘   │  per shot)      │                             │
│  └──────────────┘      └────────┬───────┘                              │
│                                 │                                       │
│                    ┌────────────┴────────────┐                          │
│                    ▼                         ▼                          │
│  Step 3: LABELING TOOL              Step 5: INFERENCE                  │
│  ┌────────────────────┐      ┌──────────────────────┐                  │
│  │ ShotLabeler UI      │      │ V-JEPA 2 + probe     │                 │
│  │ (React artifact)    │      │ → shot_type           │                 │
│  │                     │      │                       │                 │
│  │ • Play clip         │      │ Rule-based fallback   │                 │
│  │ • Show pose overlay │      │ → shot_type (if no    │                 │
│  │ • Select shot type  │      │   trained model)      │                 │
│  │ • Export labels.csv │      └───────────┬──────────┘                  │
│  └─────────┬──────────┘                  │                              │
│            │                              │                              │
│            ▼                              ▼                              │
│  Step 4: V-JEPA 2 TRAINING      ┌──────────────────┐                   │
│  ┌────────────────────┐          │ match_analysis    │                  │
│  │ train_shot_probe.py │          │ .json             │                  │
│  │ (existing pipeline) │          │ (per-shot types,  │                  │
│  │ labels.csv → model  │          │  placement, stats)│                  │
│  └────────────────────┘          └──────────────────┘                   │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Sub-Problems (in build order)

### 3.1 Shot Detection — WHEN does each shot happen?

A "shot" = the moment a player strikes the shuttle. Within a single rally,
there are multiple shots (serve, return, clear, smash, etc.). We need to
find the exact frame of each contact.

```
Rally 3: frames 720-900

  Time:     ────────────────────────────────────────────►
  Shuttle:  near serves ──► far returns ──► near clears ──► far smashes ──►
  Shots:        shot 1         shot 2          shot 3          shot 4
  Frames:       725            752              781             810
```

**Three detection signals combined:**

```
┌────────────────────────────────────────────────────────────┐
│ Signal 1: SHUTTLE DIRECTION REVERSAL                        │
│                                                              │
│ Shuttle X/Y trajectory over time:                            │
│                                                              │
│   position ──────╲                ╱──────                   │
│                    ╲              ╱                           │
│                     ╲────────────╱                            │
│                          ▲                                    │
│                     reversal = shot moment                    │
│                                                              │
│ How: compute shuttle velocity direction per frame.           │
│ When direction reverses (dot product < 0) → shot candidate.  │
│                                                              │
│ Source: shuttle_filtered.csv                                  │
└────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────┐
│ Signal 2: WRIST ANGULAR VELOCITY SPIKE                      │
│                                                              │
│ angular_vel ─────╱╲───────────────────────                  │
│                 ╱  ╲                                         │
│                ╱    ╲                                        │
│  ─────────────╱      ╲───────────                           │
│                 ▲                                             │
│            swing = shot moment                               │
│                                                              │
│ How: compute angular velocity of wrist joint (landmark       │
│ 15/16) between consecutive frames. Spike above threshold     │
│ → shot candidate.                                            │
│                                                              │
│ Source: tracks_players.json (pose.joint_angles)               │
└────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────┐
│ Signal 3: SHUTTLE-PLAYER PROXIMITY                          │
│                                                              │
│ Shuttle position enters player's bounding box region        │
│ (expanded slightly for racquet reach):                       │
│                                                              │
│   ┌──────────┐                                              │
│   │ player   │    🏸 ←── shuttle approaching                │
│   │ bbox     │  🏸                                          │
│   │    🏸    │ ←── shuttle inside bbox = contact zone       │
│   │          │                                               │
│   └──────────┘                                              │
│                                                              │
│ Source: tracks_players.json (bbox) + shuttle_filtered.csv    │
└────────────────────────────────────────────────────────────┘

FUSION:
  All 3 signals agree within ±3 frames → CONFIRMED SHOT
  2 of 3 agree                         → PROBABLE SHOT
  1 of 3 only                          → CANDIDATE (low confidence)
```

**Output: shots.json**
```json
{
  "shots": [
    {
      "shot_idx": 1,
      "rally_idx": 1,
      "contact_frame": 725,
      "contact_time": 24.17,
      "player": "near",
      "confidence": 0.95,
      "detection_signals": {
        "shuttle_reversal": true,
        "wrist_spike": true,
        "shuttle_proximity": true
      },
      "clip_range": [709, 741]
    }
  ]
}
```

---

### 3.2 Clip Extraction — 32-frame video clips per shot

For each detected shot, extract a short video clip centered on the contact frame.
These clips are the input for both the labeling tool and V-JEPA 2.

```
Contact frame: 725
Clip range:    [725-16, 725+16] = [709, 741]  (32 frames)

  ─── 16 frames before ─── CONTACT ─── 16 frames after ───
  [709 710 711 ... 724]     [725]    [726 727 ... 740 741]
  ◄── approach/setup ──►   strike   ◄── follow-through ──►
```

**Why 32 frames (not 16 or 64):**
- 16 frames: too short to see approach + follow-through
- 32 frames: ~1 second at 30fps — captures full shot motion
- 64 frames: diminishing returns, harder for V-JEPA 2

**Clip includes metadata sidecar:**
```json
{
  "shot_idx": 1,
  "video": "IMG_3525.mp4",
  "contact_frame": 725,
  "clip_frames": [709, 741],
  "player": "near",
  "player_pose_at_contact": {
    "body_angle": 45.2,
    "leg_stretch": 0.73,
    "arm_height": "above_shoulder",
    "court_position": [2.1, 3.5]
  },
  "shuttle_at_contact": {
    "position": [800, 350],
    "velocity": [-12.3, -8.5],
    "speed_px": 14.9
  }
}
```

---

### 3.3 Shot Labeling Tool (ShotLabeler.jsx)

A React artifact for manual labeling of detected shots. This produces the
training data for V-JEPA 2.

```
┌──────────────────────────────────────────────────────────┐
│  ShotLabeler                                              │
│                                                            │
│  ┌────────────────────┐  Shot 7/42  Rally 2               │
│  │                    │                                    │
│  │   [video clip      │  Player: NEAR                     │
│  │    playing]        │  Body Angle: 45.2°                │
│  │                    │  Leg Stretch: 0.73                 │
│  │                    │  Court Position: mid-court         │
│  │                    │  Shuttle Speed: 14.9 px/f          │
│  └────────────────────┘                                    │
│                                                            │
│  ◄ Prev  [▶ Play]  Next ►    Frame: 725/1529             │
│                                                            │
│  ┌─ SERVES ──────────────────────────────────────────┐    │
│  │ [Short Serve] [Long Serve] [Flick Serve]          │    │
│  ├─ OVERHEAD ────────────────────────────────────────┤    │
│  │ [Def Clear] [Att Clear] [Smash] [Drop Shot]      │    │
│  ├─ NET PLAY ────────────────────────────────────────┤    │
│  │ [Net Drop] [Net Kill] [Net Lift]                  │    │
│  ├─ MID-COURT ───────────────────────────────────────┤    │
│  │ [FH Drive] [BH Drive] [Cross Drop]               │    │
│  ├─ DEFENSE ─────────────────────────────────────────┤    │
│  │ [Def Lift]                                        │    │
│  └───────────────────────────────────────────────────┘    │
│                                                            │
│  [Skip / Unsure]              [Export labels.csv]         │
└──────────────────────────────────────────────────────────┘
```

**Workflow:**
1. Upload `shots.json` + video
2. Tool auto-plays each clip, shows pose metadata
3. Click shot type button → saved to labels
4. Skip uncertain clips
5. Export `labels.csv`

**labels.csv format:**
```csv
shot_idx,rally_idx,contact_frame,player,shot_type,clip_path
1,1,725,near,short_serve,clips/shot_001.mp4
2,1,752,far,net_lift,clips/shot_002.mp4
3,1,781,near,clear_attacking,clips/shot_003.mp4
```

---

### 3.4 V-JEPA 2 Training (Primary Classifier)

Reuses the existing training pipeline from serve classification work,
extended to 14 shot classes.

```
┌─────────────────────────────────────────────────────────┐
│  V-JEPA 2 SHOT CLASSIFIER                               │
│                                                           │
│  Input: 32-frame clip (224×224, 30fps)                   │
│           │                                               │
│           ▼                                               │
│  ┌─────────────────────┐                                 │
│  │  V-JEPA 2 Encoder    │  ← FROZEN (pretrained weights) │
│  │  (ViT-L or ViT-H)    │                                │
│  │                       │                                │
│  │  Output: feature      │                                │
│  │  vector per frame     │                                │
│  └──────────┬────────────┘                                │
│             │                                             │
│             ▼                                             │
│  ┌─────────────────────┐                                 │
│  │  Attentive Probe     │  ← TRAINABLE                   │
│  │  (attention pool     │                                 │
│  │   + MLP head)        │                                 │
│  │                      │                                 │
│  │  14 output classes   │                                 │
│  └──────────┬───────────┘                                │
│             │                                             │
│             ▼                                             │
│  Classification: "smash" (conf: 0.87)                    │
│                                                           │
│  Training:                                                │
│    Dataset: labels.csv + clips/                           │
│    Hardware: EC2 g6.xlarge (L40S 48GB)                   │
│    Epochs: ~50                                            │
│    Min data: ~50 clips per class × 14 = ~700 clips       │
│    Ideal data: ~200 clips per class × 14 = ~2800 clips   │
└─────────────────────────────────────────────────────────┘
```

**Key architecture decisions (from serve classification work):**
- V-JEPA 2 as frozen feature extractor (not fine-tuned)
- Attentive probe with learned attention pooling over temporal dimension
- 32 frames per clip (found optimal in serve experiments)
- bf16 mixed precision on L40S GPU

---

### 3.5 Rule-Based Classifier (Fallback)

Provides immediate shot classification using pose + shuttle trajectory
heuristics. No training data needed. Used as:
- Fallback when V-JEPA 2 model doesn't exist yet
- Confidence cross-check against V-JEPA 2 predictions
- Bootstrapping: pre-label clips for faster manual labeling

```
┌──────────────────────────────────────────────────────────────┐
│  RULE-BASED SHOT CLASSIFIER                                   │
│                                                                │
│  Inputs per shot:                                              │
│    player_court_position  (court meters: net/mid/back)        │
│    arm_height_at_contact  (below_hip / hip_to_shoulder /      │
│                            above_shoulder / overhead)          │
│    body_angle             (upright / moderate / deep_lean)     │
│    shuttle_trajectory     (upward / flat / downward / steep)   │
│    shuttle_speed          (slow < 5 / medium 5-15 / fast >15) │
│    shuttle_landing_zone   (net / mid / back / out)             │
│                                                                │
│  Decision Tree:                                                │
│                                                                │
│  Is it a serve? (first shot of rally)                          │
│  ├── YES:                                                      │
│  │   ├── short trajectory + low speed → short_serve            │
│  │   ├── long trajectory + high arc   → long_serve             │
│  │   └── quick wrist + deceptive      → flick_serve            │
│  │                                                              │
│  └── NO (rally shot):                                          │
│      │                                                          │
│      ├── Player at BACK COURT:                                 │
│      │   ├── arm overhead + steep down + fast    → smash       │
│      │   ├── arm overhead + gentle down + slow   → drop_shot   │
│      │   ├── arm overhead + flat/upward + deep   → clear_def   │
│      │   ├── arm overhead + flat + fast + deep   → clear_att   │
│      │   └── low position + upward               → lift_def    │
│      │                                                          │
│      ├── Player at MID COURT:                                  │
│      │   ├── flat + fast + forehand side         → drive_fh    │
│      │   ├── flat + fast + backhand side         → drive_bh    │
│      │   └── angled + slow + cross               → cross_drop  │
│      │                                                          │
│      └── Player at NET:                                        │
│          ├── downward + slow                     → net_drop    │
│          ├── downward + fast                     → net_kill    │
│          └── upward + to backcourt               → net_lift    │
└──────────────────────────────────────────────────────────────┘
```

**Court zone classification:**
```
┌─────────────────────────────────────┐
│           FAR BACKCOURT             │  y > 10.0m
│         (back third)                │
├─────────────────────────────────────┤
│           FAR MIDCOURT              │  y = 8.0-10.0m
│         (middle third)              │
├─────────────────────────────────────┤
│           FAR FRONTCOURT            │  y = 6.7-8.0m
│         (net zone)                  │
├═══════════════ NET ═════════════════┤  y = 6.7m
│           NEAR FRONTCOURT           │  y = 5.4-6.7m
│         (net zone)                  │
├─────────────────────────────────────┤
│           NEAR MIDCOURT             │  y = 3.4-5.4m
│         (middle third)              │
├─────────────────────────────────────┤
│           NEAR BACKCOURT            │  y < 3.4m
│         (back third)                │
└─────────────────────────────────────┘
```

---

## 4. Shot Types (14 Classes)

### Serves (3)

| # | Type | Description | Key Indicators |
|---|------|-------------|----------------|
| 1 | `short_serve` | Low trajectory, lands in front service box | low arm, short trajectory, slow |
| 2 | `long_serve` | High arc, lands deep in backcourt | high arm, long upward trajectory |
| 3 | `flick_serve` | Deceptive, quick wrist to backcourt | looks like short, sudden wrist flick |

### Overhead Shots (4)

| # | Type | Description | Key Indicators |
|---|------|-------------|----------------|
| 4 | `clear_defensive` | High arc to opponent's backcourt, buying time | overhead, high upward arc, deep landing |
| 5 | `clear_attacking` | Flat, fast to opponent's backcourt, pressing | overhead, flat trajectory, fast, deep |
| 6 | `smash` | Steep downward, maximum power | overhead, steep down, very fast, high body angle |
| 7 | `drop_shot` | Gentle, lands just over net from backcourt | overhead, gentle downward, slow, net landing |

### Net Play (3)

| # | Type | Description | Key Indicators |
|---|------|-------------|----------------|
| 8 | `net_drop` | Soft touch, tumbles over net | at net, downward, very slow |
| 9 | `net_kill` | Fast downward push at net | at net, steep downward, fast |
| 10 | `net_lift` | From net, high to opponent's backcourt | at net, upward trajectory, deep landing |

### Mid-Court (3)

| # | Type | Description | Key Indicators |
|---|------|-------------|----------------|
| 11 | `drive_forehand` | Flat, fast, horizontal, forehand side | mid-court, flat, fast, forehand wrist angle |
| 12 | `drive_backhand` | Flat, fast, horizontal, backhand side | mid-court, flat, fast, backhand wrist angle |
| 13 | `cross_drop` | Angled drop, cross-court trajectory | mid-court, angled, slow, cross-court landing |

### Defense (1)

| # | Type | Description | Key Indicators |
|---|------|-------------|----------------|
| 14 | `lift_defensive` | From low position, high to backcourt | deep body lean, low arm, upward, deep landing |

---

## 5. Data Flow Between Phases

```
Phase 0 ──► court_config.json
               │
               ├──────────────────────────────────────────┐
               │                                           │
Phase 1 ──► tracks_players.json                           │
               │                                           │
               ├──────────────────────────┐               │
               │                          │               │
Phase 2 ──► rallies.json                 │               │
            shuttle_filtered.csv          │               │
               │                          │               │
               ▼                          ▼               ▼
Phase 3:  shot_detector.py          clip_extractor.py   rule_classifier.py
               │                          │
               ▼                          ▼
          shots.json              clips/ + metadata
               │                          │
               ▼                          ▼
          ShotLabeler UI ──► labels.csv
                                   │
                                   ▼
                            train_shot_probe.py
                                   │
                                   ▼
                            shot_model.pt
                                   │
                                   ▼
                            inference.py
                                   │
                                   ▼
                            match_analysis.json
```

---

## 6. Output Schemas

### shots.json (shot detection output)

```json
{
  "metadata": {
    "video": "IMG_3525.mp4",
    "total_rallies": 4,
    "total_shots_detected": 42
  },
  "shots": [
    {
      "shot_idx": 1,
      "rally_idx": 1,
      "contact_frame": 725,
      "contact_time_sec": 24.17,
      "player": "near",
      "is_serve": true,
      "confidence": 0.95,
      "detection_signals": {
        "shuttle_reversal": true,
        "wrist_spike": true,
        "shuttle_proximity": true
      },
      "clip_range": [709, 741],
      "context": {
        "court_zone": "backcourt",
        "body_angle_at_contact": 12.5,
        "leg_stretch_at_contact": 0.15,
        "arm_height": "above_shoulder",
        "shuttle_speed_px": 14.9,
        "shuttle_direction": [-0.8, -0.6],
        "inter_player_dist": 9.2
      }
    }
  ]
}
```

### labels.csv (from labeling tool)

```csv
shot_idx,rally_idx,contact_frame,player,shot_type,confidence_note,clip_path
1,1,125,near,short_serve,,clips/shot_001.mp4
2,1,152,far,net_lift,,clips/shot_002.mp4
3,1,181,near,clear_attacking,,clips/shot_003.mp4
4,1,210,far,smash,,clips/shot_004.mp4
5,2,320,near,long_serve,,clips/shot_005.mp4
```

### match_analysis.json (final output)

```json
{
  "metadata": {
    "video": "IMG_3525.mp4",
    "classifier": "vjepa2",
    "model_path": "shot_model.pt",
    "fallback": "rule_based"
  },
  "shots": [
    {
      "shot_idx": 1,
      "rally_idx": 1,
      "contact_frame": 725,
      "contact_time_sec": 24.17,
      "player": "near",
      "is_serve": true,
      "classification": {
        "vjepa2_prediction": "short_serve",
        "vjepa2_confidence": 0.87,
        "rule_prediction": "short_serve",
        "rule_confidence": 0.72,
        "final_prediction": "short_serve",
        "final_confidence": 0.87,
        "agreement": true
      },
      "context": {
        "court_zone": "backcourt",
        "body_angle": 12.5,
        "shuttle_speed": 14.9,
        "landing_zone": "frontcourt"
      }
    }
  ],
  "summary": {
    "total_shots": 42,
    "by_player": {
      "near": {
        "total": 21,
        "smash": 3,
        "clear_attacking": 5,
        "drop_shot": 4,
        "net_drop": 3,
        "drive_forehand": 2,
        "short_serve": 2,
        "long_serve": 1,
        "net_lift": 1
      },
      "far": {
        "total": 21,
        "clear_defensive": 6,
        "lift_defensive": 4,
        "net_lift": 3,
        "drive_backhand": 3,
        "net_drop": 2,
        "smash": 2,
        "short_serve": 1
      }
    },
    "by_rally": [
      {
        "rally_idx": 1,
        "shots": 8,
        "winner": "near",
        "winning_shot": "smash",
        "sequence": ["short_serve", "net_lift", "clear_attacking",
                     "drop_shot", "net_lift", "smash"]
      }
    ]
  }
}
```

---

## 7. Files to Build

```
phase3/
├── shot_detector.py             ← find shot moments within rallies
├── clip_extractor.py            ← extract 32-frame clips per shot
├── rule_classifier.py           ← rule-based fallback classifier
├── train_shot_probe.py          ← V-JEPA 2 probe training (14 classes)
├── inference.py                 ← hybrid classifier (V-JEPA 2 + rule)
├── run_shot_classification.py   ← main pipeline orchestrator
├── ShotLabeler.jsx              ← React UI for labeling detected shots
├── output/
│   ├── shots.json               ← detected shot moments
│   ├── clips/                   ← extracted 32-frame video clips
│   │   ├── shot_001.mp4
│   │   ├── shot_001.json        ← metadata sidecar
│   │   └── ...
│   ├── labels.csv               ← manual labels from ShotLabeler
│   ├── shot_model.pt            ← trained V-JEPA 2 probe
│   └── match_analysis.json      ← final classified shots
└── README.md                    ← this file
```

---

## 8. Build Order

```
┌─────┬──────────────────────────┬────────────────────────────────────┐
│ #   │ File                     │ Depends on                         │
├─────┼──────────────────────────┼────────────────────────────────────┤
│ 1   │ shot_detector.py         │ Phase 2 outputs (rallies, shuttle) │
│ 2   │ clip_extractor.py        │ shot_detector output (shots.json)  │
│ 3   │ rule_classifier.py       │ shots.json + tracks + shuttle      │
│ 4   │ ShotLabeler.jsx          │ clips/ + shots.json                │
│ 5   │ train_shot_probe.py      │ labels.csv + clips/                │
│ 6   │ inference.py             │ shot_model.pt + rule_classifier    │
│ 7   │ run_shot_classification  │ all above                          │
└─────┴──────────────────────────┴────────────────────────────────────┘

Immediate value path (no training data needed):
  1 → 2 → 3 → run pipeline → get rule-based classification

Full path (with training):
  1 → 2 → 4 (label) → 5 (train) → 6 (hybrid inference)
```

---

## 9. Run Instructions (Planned)

```bash
cd ~/vjepa2/prolens/phase3

# ═══ STEP 1: Detect shots within rallies ═══
python shot_detector.py \
    --rallies ../phase2/output/IMG_3525_rallies.json \
    --tracks ../phase1/output/IMG_3525_tracks_players.json \
    --shuttle ../phase2/output/IMG_3525_shuttle_filtered.csv \
    --court ../phase0/court_config.json

# ═══ STEP 2: Extract clips ═══
python clip_extractor.py \
    --video ../IMG_3525.mp4 \
    --shots output/shots.json \
    --tracks ../phase1/output/IMG_3525_tracks_players.json

# ═══ STEP 3a: Rule-based classification (immediate, no training) ═══
python rule_classifier.py \
    --shots output/shots.json \
    --tracks ../phase1/output/IMG_3525_tracks_players.json \
    --shuttle ../phase2/output/IMG_3525_shuttle_filtered.csv \
    --court ../phase0/court_config.json

# ═══ STEP 3b: Label clips (for V-JEPA 2 training) ═══
# → Use ShotLabeler.jsx artifact in Claude chat
# → Upload clips/ + shots.json
# → Export labels.csv

# ═══ STEP 4: Train V-JEPA 2 probe ═══
python train_shot_probe.py \
    --labels output/labels.csv \
    --clips output/clips/ \
    --num-classes 14 \
    --epochs 50 \
    --frames-per-clip 32

# ═══ STEP 5: Hybrid inference ═══
python inference.py \
    --shots output/shots.json \
    --clips output/clips/ \
    --model output/shot_model.pt \
    --rule-fallback \
    --tracks ../phase1/output/IMG_3525_tracks_players.json \
    --shuttle ../phase2/output/IMG_3525_shuttle_filtered.csv \
    --court ../phase0/court_config.json

# ═══ OR: Full pipeline (all steps) ═══
python run_shot_classification.py \
    --video ../IMG_3525.mp4 \
    --rallies ../phase2/output/IMG_3525_rallies.json \
    --tracks ../phase1/output/IMG_3525_tracks_players.json \
    --shuttle ../phase2/output/IMG_3525_shuttle_filtered.csv \
    --court ../phase0/court_config.json \
    --model output/shot_model.pt  # optional, uses rule-based if missing
```

---

## 10. Dataset Strategy

### Minimum Viable Dataset

```
14 classes × 50 clips each = 700 labeled clips minimum

Sources:
  1. Your own match videos (highest quality, most relevant)
  2. YouTube coaching/drill videos (specific shot types repeated)
  3. Tournament footage (diverse players/angles)

Labeling effort estimate:
  ~5 seconds per clip to watch + click label
  700 clips × 5 sec = ~1 hour of labeling
```

### Bootstrapping with Rule-Based Pre-Labels

```
1. Run shot detection → shots.json (42 shots from one match)
2. Run rule classifier → pre-labels each shot
3. Open ShotLabeler → pre-labels shown, just confirm or correct
4. Reduces labeling to ~2 seconds per clip (just verify)
```

### Scaling

```
Phase 1: 1 match video → ~40 shots → labeled
Phase 2: 5 match videos → ~200 shots → labeled (can train basic model)
Phase 3: 20 match videos → ~800 shots → labeled (solid 14-class model)
Phase 4: 50+ match videos → ~2000+ shots → robust production model
```

---

## 11. Confidence & Agreement

The hybrid system produces two independent predictions per shot:

```
V-JEPA 2:    "smash" (conf: 0.87)
Rule-based:  "smash" (conf: 0.72)
                 ↓
Agreement:   YES → final = "smash" (conf: max(0.87, 0.72) = 0.87)

V-JEPA 2:    "smash" (conf: 0.45)
Rule-based:  "clear_attacking" (conf: 0.68)
                 ↓
Disagreement: → flag for review
              → use higher confidence: "clear_attacking" (0.68)
              → or: use V-JEPA 2 if conf > threshold, else rule-based
```

---

## 12. Known Challenges

| Challenge | Mitigation |
|-----------|-----------|
| Small dataset (< 50 per class initially) | Rule-based fallback, bootstrap with pre-labels |
| Ambiguous shots (drop vs slow clear) | V-JEPA 2 learns subtle temporal patterns |
| Camera angle affects appearance | V-JEPA 2 learns view-invariant features |
| Forehand vs backhand hard from end-view | Wrist angle + shoulder rotation from pose |
| Shuttle occluded at contact moment | Wrist spike + trajectory extrapolation |
| Fast shots span only 3-5 frames | 32-frame window captures approach + follow-through |
| Class imbalance (more clears than smashes) | Weighted loss, oversampling rare classes |
