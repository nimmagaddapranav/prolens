# EXP-001: WASB + TrackNetV3 Ensemble for Shuttle Detection

## Goal

Compare TrackNetV3, WASB-SBDT, and three ensemble strategies on `IMG_3525.mp4` to determine whether combining both models improves shuttle detection coverage and trajectory smoothness.

## Hypothesis

WASB (HRNet backbone, trained on SBDT dataset) and TrackNetV3 (lightweight sequence-based model) have complementary failure modes:

- **TrackNetV3** can miss the shuttle during fast smashes and motion blur, but performs well on slow rallies and clear trajectories.
- **WASB** uses a larger backbone and appearance-based detection, so it may detect frames where TrackNetV3 loses the shuttle, but may be slower and have more false positives on backgrounds.
- An ensemble should yield a higher detection rate with fewer gaps than either model alone.

## Models

| Model | Backbone | Input | Key Strength |
|-------|----------|-------|--------------|
| TrackNetV3 | Lightweight CNN (3-frame stacked) | 3× consecutive frames | Fast, sequence-aware |
| WASB-SBDT | HRNet-W32 | Single frame | Appearance-rich, larger model |

- TrackNetV3 weights: `phase2/weights/` (already in Phase 2 setup)
- WASB weights: `WASB-SBDT/checkpoints/wasb_badminton_best.pth.tar` (downloaded by `setup_wasb.sh`)

## Ensemble Strategies

### Strategy A — Union
Accept detection if **either** model detects the shuttle. When both detect, use the one with higher confidence. No weighting — pure coverage maximization.

```
frame_det = tracknet_det OR wasb_det
if both: pick argmax(confidence)
```

### Strategy B — Weighted Average
When both models detect the shuttle in the same frame, compute a **weighted average of positions** using confidence scores as weights. When only one detects, use that detection directly.

```
if both:
    x = (conf_t * x_t + conf_w * x_w) / (conf_t + conf_w)
    y = (conf_t * y_t + conf_w * y_w) / (conf_t + conf_w)
else:
    use whichever detects
```

Weights can be tuned after per-model accuracy analysis.

### Strategy C — TrackNetV3-Primary, WASB-Fallback
Use TrackNetV3 as the primary source. Only consult WASB when TrackNetV3 produces no detection **or** confidence falls below a threshold. This keeps TrackNetV3's sequence coherence while plugging its gaps.

```
if tracknet_conf >= THRESH:
    use TrackNetV3
elif wasb_conf >= THRESH:
    use WASB (fallback)
else:
    no detection
```

Default `THRESH = 0.5` (tunable).

## Metrics

| Metric | Description |
|--------|-------------|
| **Detection rate** | Fraction of total frames where shuttle is detected |
| **Gap length** | Distribution of consecutive-miss-frame run lengths |
| **Agreement rate** | Fraction of frames where both models agree (within 10px) |
| **Trajectory smoothness** | Mean frame-to-frame position delta on detected frames (lower = smoother) |
| **False positive proxy** | Detections outside court bounding box (heuristic) |

## File Structure

```
exp001_wasb_tracknet_ensemble/
├── README.md                    # This file
├── setup_wasb.sh                # Clone WASB, download weights, check conda env
├── run_wasb_inference.py        # Run WASB on our video → CSV
├── compare_detections.py        # Side-by-side stats of TrackNetV3 vs WASB
├── ensemble_tracker.py          # Three ensemble strategies → CSV
├── visualize_comparison.py      # Annotated video overlay
├── WASB-SBDT/                   # Cloned by setup_wasb.sh
└── output/
    ├── wasb_detections.csv
    ├── tracknet_detections.csv  # symlink or copy from phase2/output/
    ├── comparison_stats.json
    ├── ensemble_union.csv
    ├── ensemble_weighted.csv
    ├── ensemble_fallback.csv
    └── comparison_overlay.mp4
```

## Running the Experiment (in order)

```bash
cd ~/vjepa2/prolens/experiments/exp001_wasb_tracknet_ensemble

# 1. Setup (first time only)
bash setup_wasb.sh

# 2. Run WASB inference
conda run -n vjepa2 python run_wasb_inference.py \
    --video ~/vjepa2/prolens/IMG_3525.mp4 \
    --output output/wasb_detections.csv

# 3. Compare TrackNetV3 vs WASB
conda run -n vjepa2 python compare_detections.py \
    --tracknet ~/vjepa2/prolens/phase2/output/IMG_3525_shuttle_filtered.csv \
    --wasb output/wasb_detections.csv \
    --output output/comparison_stats.json

# 4. Build ensemble
conda run -n vjepa2 python ensemble_tracker.py \
    --tracknet ~/vjepa2/prolens/phase2/output/IMG_3525_shuttle_filtered.csv \
    --wasb output/wasb_detections.csv \
    --output-dir output/

# 5. Visualize
conda run -n vjepa2 python visualize_comparison.py \
    --video ~/vjepa2/prolens/IMG_3525.mp4 \
    --tracknet ~/vjepa2/prolens/phase2/output/IMG_3525_shuttle_filtered.csv \
    --wasb output/wasb_detections.csv \
    --ensemble output/ensemble_fallback.csv \
    --output output/comparison_overlay.mp4
```

## Compatibility Notes

WASB-SBDT was originally tested on Python 3.8 + CUDA 11.3. Our `vjepa2` env uses Python 3.12. `setup_wasb.sh` checks for conflicts and creates a separate `wasb` conda env if needed. If a separate env is required, `run_wasb_inference.py` will be invoked via `conda run -n wasb`.
