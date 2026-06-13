# Phase 2: Rally Segmentation (Dual-Channel)

Detects breaks/rallies using two independent signal channels that cross-validate.

## Dual-Channel Architecture

```
Phase 1 tracks JSON + court_config.json + video
    │
    ├──► CHANNEL A: Break Score ──────────────────┐
    │    (things that ONLY happen during breaks)   │
    │    6 break-specific signals                  │
    │                                              ▼
    │                                    ┌──────────────────┐
    │                                    │ COMBINE:         │
    │                                    │ rally_conf =     │
    │                                    │   B × (1 - A)    │
    │                                    │ break_conf =     │
    │                                    │   A × (1 - B)    │
    │                                    │ state_score =    │
    │                                    │   rally - break  │
    ├──► CHANNEL B: Rally Energy ────────┘──────────────────┘
         (things that ONLY happen during rallies)       │
         6 rally-specific signals                       ▼
                                              Rally Detector
                                              (state_score < -0.05
                                               AND break_conf > 0.15
                                               → BREAK)
```

## Why Two Channels?

Single-channel approach fails when:
- Player stands still mid-rally (waiting for serve return) → false break
- Player walks briskly to position → false rally
- Both channels near zero → ambiguous, single channel can't tell

Dual-channel solution:
- **Both agree** (high break + low rally) → definite break, high confidence
- **Both agree** (low break + high rally) → definite rally, high confidence
- **Disagree or both low** → transition zone, detector requires BOTH conditions

## Channel A: Break Signals (6)

| Signal | Weight | What It Detects |
|--------|--------|-----------------|
| Both at ready position | 0.22 | Players returned to base after point |
| Net approach | 0.18 | Walking to net to pick shuttle |
| Both walking/still | 0.18 | Smooth ≤1.8 m/s movement |
| Service box diagonal | 0.15 | Pre-serve positioning pattern |
| Players close together | 0.14 | Near net area together |
| Arm raised (pre-serve) | 0.13 | Server holding shuttle up |

## Channel B: Rally Signals (6)

| Signal | Weight | What It Detects |
|--------|--------|-----------------|
| Explosive movement | 0.22 | Speed >2.5 m/s or accel >4 m/s² |
| High angular velocity | 0.18 | Fast joint swings (shots) |
| Deep body deviation | 0.16 | Lunges, reaches, crouches |
| High frame differencing | 0.16 | Court-masked scene motion |
| High torso dynamics | 0.12 | Rapid rotation/lean changes |
| Far apart and moving | 0.16 | Both players distant + in motion |

## Usage

```bash
cd ~/vjepa2/prolens/phase2

# Full pipeline
python run_rally_segmentation.py \
    --tracks ../phase1/output/IMG_3525_tracks_players.json \
    --court ../phase0/court_config.json \
    --video ../IMG_3525.mp4

# With court mask for better frame differencing
python run_rally_segmentation.py \
    --tracks ../phase1/output/IMG_3525_tracks_players.json \
    --court ../phase0/court_config.json \
    --video ../IMG_3525.mp4 \
    --court-mask ../phase0/court_mask.png
```

## Outputs

| File | Description |
|------|-------------|
| `*_rallies.json` | Rally segments with timestamps, server, confidence |
| `*_energy.json` | Per-frame dual-channel scores |
| `*_energy_plot.png` | 5-panel: channels+state, displacement, distance, speed, body |
| `*_rallies_overlay.mp4` | Video with RALLY/BREAK banner + energy bar + timeline |

## Threshold Tuning

| Problem | Fix |
|---------|-----|
| Too many false breaks | Lower `--break-thresh` (more negative) |
| Breaks not detected | Raise `--break-thresh` (less negative) |
| Short rallies missed | Lower `--min-rally` |
| Breaks merging together | Raise `--min-break` or lower `--merge-gap` |
