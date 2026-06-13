# Phase 2: Rally Segmentation

Detects rally boundaries from Phase 1 player tracking + pose + video.

## Signals Used (6 total)

| # | Signal | Source | Weight | What It Captures |
|---|--------|--------|--------|-----------------|
| 1 | Court-space displacement | tracks JSON + homography | 0.35 | Real movement in meters (perspective-corrected) |
| 2 | Ready-position detection | tracks JSON + homography | 0.10 | Both players near base → strong break signal |
| 3 | Joint angular velocity | tracks JSON (pose) | 0.20 | Arm/leg motion even when feet are still |
| 4 | Bbox area change | tracks JSON | 0.10 | Lunges, crouches, stance changes |
| 5 | Torso dynamics | tracks JSON (pose) | 0.10 | Upper body rotation during shots |
| 6 | Frame differencing | video (court-masked) | 0.15 | Global scene motion (shuttle, net vibration) |

## Setup

```bash
pip install matplotlib --break-system-packages
```

## Usage

```bash
cd ~/vjepa2/prolens/phase2

# Full pipeline (all 6 signals + video overlay)
python run_rally_segmentation.py \
    --tracks ../phase1/output/IMG_3525_tracks_players.json \
    --court ../phase0/court_config.json \
    --video ../IMG_3525.mp4

# Without video (5 signals, no frame differencing, no overlay)
python run_rally_segmentation.py \
    --tracks ../phase1/output/IMG_3525_tracks_players.json \
    --court ../phase0/court_config.json

# Tune thresholds
python run_rally_segmentation.py \
    --tracks ../phase1/output/IMG_3525_tracks_players.json \
    --court ../phase0/court_config.json \
    --video ../IMG_3525.mp4 \
    --serve-thresh 0.10 --break-thresh 0.04 --min-rally 1.5

# With Phase 0 court mask for better frame differencing
python run_rally_segmentation.py \
    --tracks ../phase1/output/IMG_3525_tracks_players.json \
    --court ../phase0/court_config.json \
    --video ../IMG_3525.mp4 \
    --court-mask ../phase0/court_mask.png
```

## Outputs

| File | Description |
|------|-------------|
| `*_rallies.json` | Rally segments: timestamps, server, duration, energy stats |
| `*_energy.json` | Per-frame motion energy time series |
| `*_energy_plot.png` | 4-panel timeline (match energy, player energy, court displacement, frame diff) |
| `*_rallies_overlay.mp4` | Video with RALLY/BREAK banner, energy bar, timeline |

## State Machine

```
                    energy > serve_thresh
                    + not both at base
         ┌─────────────────────────────────┐
         │                                 ▼
      ╔══════╗                        ╔═════════╗
      ║BREAK ║◄── timeout/at_base ────║ SERVE   ║
      ╚══════╝                        ╚════╤════╝
         ▲                                 │ sustained energy
         │                                 ▼
         │   energy < break_thresh    ╔═════════╗
         │   for min_still_duration   ║ RALLY   ║
         │   OR both return to base   ╚═════════╝
         └─────────────────────────────────┘
```

## Threshold Tuning

| Problem | Fix |
|---------|-----|
| Too many false rallies | Raise `--serve-thresh` and `--rally-thresh` |
| Rallies split into fragments | Lower `--min-still` or `--break-thresh` |
| Short rallies missed | Lower `--min-rally` |
| Breaks between rallies merge | Raise `--min-break` |
