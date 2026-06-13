# Phase 2: Rally Segmentation

Detects rally boundaries from Phase 1 player tracking + pose data.

## Architecture

```
Phase 1 Output (*_tracks_players.json)
    │
    ▼
┌──────────────────────┐
│  Motion Energy       │  4 signals per player per frame:
│  Computation         │  foot displacement, joint angular velocity,
│                      │  bbox area change, torso dynamics
└──────────┬───────────┘
           │  per-frame energy (0-1) for near, far, match
           ▼
┌──────────────────────┐
│  Rally Detector      │  State machine: BREAK → SERVE → RALLY → BREAK
│  (state machine)     │  + serve detection (who moved first)
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│  Output              │  rallies JSON, energy plot, video overlay
└──────────────────────┘
```

## State Machine

```
                    energy > serve_thresh
                    (after min_break)
         ┌─────────────────────────────────┐
         │                                 ▼
      ╔══════╗                        ╔═════════╗
      ║BREAK ║◄───── timeout ─────────║ SERVE   ║
      ╚══════╝   (false start)        ╚════╤════╝
         ▲                                 │
         │                    energy sustained
         │                    > rally_thresh
         │                                 │
         │    energy < break_thresh        ▼
         │    for min_still_duration  ╔═════════╗
         └────────────────────────────║ RALLY   ║
                                      ╚═════════╝
```

## Setup

```bash
# matplotlib for energy plots (optional but recommended)
pip install matplotlib --break-system-packages
```

## Usage

```bash
# Basic — from Phase 1 filtered tracks
python run_rally_segmentation.py \
    --tracks output/IMG_3525_tracks_players.json

# With video overlay
python run_rally_segmentation.py \
    --tracks output/IMG_3525_tracks_players.json \
    --video IMG_3525.mp4

# Tune thresholds (if default detection is too sensitive/insensitive)
python run_rally_segmentation.py \
    --tracks output/IMG_3525_tracks_players.json \
    --serve-thresh 0.10 \
    --break-thresh 0.04 \
    --min-rally 1.5
```

## Outputs

| File | Description |
|------|-------------|
| `*_rallies.json` | Rally segments with timestamps, server, energy stats |
| `*_energy.json` | Per-frame motion energy time series |
| `*_energy_plot.png` | 3-panel timeline: match energy, player energy, foot displacement |
| `*_rallies_overlay.mp4` | Original video with rally state banner + energy bar + timeline |

## Output JSON: `*_rallies.json`

```json
{
  "metadata": {
    "source_tracks": "IMG_3525_tracks_players.json",
    "fps": 30,
    "total_frames": 1529,
    "total_duration_sec": 50.97,
    "detection_params": { ... }
  },
  "summary": {
    "total_rallies": 8,
    "total_rally_time_sec": 32.5,
    "avg_rally_duration_sec": 4.06,
    "near_serves": 4,
    "far_serves": 4
  },
  "rallies": [
    {
      "rally_idx": 1,
      "start_frame": 360,
      "end_frame": 510,
      "start_sec": 12.0,
      "end_sec": 17.0,
      "duration_sec": 5.0,
      "server": "near",
      "server_confidence": 0.72,
      "avg_near_energy": 0.18,
      "avg_far_energy": 0.15,
      "peak_match_energy": 0.45
    }
  ]
}
```

## Motion Energy Signals

| Signal | Weight | What It Captures |
|--------|--------|-----------------|
| Foot displacement | 0.45 | Actual court movement (strongest signal) |
| Joint angular velocity | 0.25 | Arm/leg motion even when feet are still (e.g., serve motion) |
| Bbox area change | 0.15 | Lunges, crouches, stance changes |
| Torso dynamics | 0.15 | Upper body rotation, lean changes during shots |

## Threshold Tuning Guide

If too many false rallies: raise `--serve-thresh` and `--break-thresh`
If rallies are split into fragments: lower `--min-still` or `--break-thresh`
If short rallies are missed: lower `--min-rally`
If breaks between rallies merge: raise `--min-break`

## Files

| File | Description |
|------|-------------|
| `motion_energy.py` | Computes 4-signal motion energy from tracks JSON |
| `rally_detector.py` | State machine: BREAK→SERVE→RALLY, serve detection |
| `rally_plot.py` | matplotlib timeline plot with rally overlays |
| `rally_video_overlay.py` | Video overlay: rally banner, energy bar, timeline |
| `run_rally_segmentation.py` | Main pipeline script |
