# exp004 — Phase 4A Rally Detection: V-JEPA 2 vs V-JEPA 2.1

**Status:** CLOSED — March 22, 2026
**Verdict:** Keep V-JEPA 2 (ΔF1=0.002, within noise). See `RESULTS.md`.
**Goal:** Compare V-JEPA 2 and V-JEPA 2.1 encoders for binary rally/break detection.
Winner gets promoted to `phase4/phase4a_rally_detection/` (main pipeline).

---

## Dataset

485 sliding windows (16 frames, stride 8) from 2 match videos:

| Video    | Rally windows | Break windows | Total |
|----------|--------------|---------------|-------|
| IMG_3525 | 110          | 70            | 180   |
| match2   | 171          | 134           | 305   |
| **Merged** | **281**    | **204**       | **485** |

Labels auto-generated from `ground_truth.json` — no manual labeling needed.
Windows with <75% label agreement (rally↔break boundary) are discarded as "transition".

---

## Architecture

```
3 views (raw 224px / 384px + near + far)
    → V-JEPA 2 or 2.1 ViT-L (FROZEN)
    → MultiViewFusion (concat tokens)
    → AttentiveProbe (binary: rally=1, break=0)
```

| Feature          | V-JEPA 2         | V-JEPA 2.1            |
|------------------|------------------|-----------------------|
| Checkpoint       | vitl.pt          | vjepa2_1_vitl_dist_vitG_384.pt |
| Input resolution | 224×224          | 384×384               |
| Tokens per view  | 1568             | 4608                  |
| Conda env        | vjepa2           | vjepa2.1              |

---

## Run Order

### Step 1 — Data already prepared
```bash
# Done — rally_windows.json generated for both videos + merged
ls phase4/phase4a_rally_detection/datasets/
#   IMG_3525/rally_windows.json  (180 windows)
#   match2/rally_windows.json    (305 windows)
#   merged/rally_windows.json    (485 windows)
```

### Step 2 — Train V-JEPA 2 (main pipeline script)
```bash
cd ~/vjepa2/prolens

conda run -n vjepa2 python phase4/phase4a_rally_detection/train_rally_probe.py \
    --data phase4/phase4a_rally_detection/datasets/merged/rally_windows.json \
    --output-dir phase4/phase4a_rally_detection/runs/rally_v2_merged/ \
    --epochs 30 --batch-size 8
```
Output: `phase4/phase4a_rally_detection/runs/rally_v2_merged/best.pt` + `training_log.json`

### Step 3 — Train V-JEPA 2.1 (this experiment)
```bash
cd ~/vjepa2/prolens

conda run -n vjepa2.1 python experiments/exp004_phase4a_rally/train_rally_probe_v21.py \
    --data phase4/phase4a_rally_detection/datasets/merged/rally_windows.json \
    --output-dir experiments/exp004_phase4a_rally/runs/rally_v21/ \
    --epochs 30 --batch-size 4
```
Note: batch-size 4 because 384px frames use more VRAM than 224px.

Output: `experiments/exp004_phase4a_rally/runs/rally_v21/best.pt` + `training_log.json`

### Step 4 — Compare
```bash
cd ~/vjepa2/prolens

conda run -n vjepa2 python experiments/exp004_phase4a_rally/compare_results.py
```
Prints side-by-side F1/Precision/Recall table + saves `comparison_curves.png`.

---

## Decision Criteria

| Result                        | Action                                              |
|-------------------------------|-----------------------------------------------------|
| V-JEPA 2.1 F1 > V-JEPA 2 by ≥0.02 | Promote V-JEPA 2.1 encoder to phase4a main pipeline |
| Difference < 0.02             | Keep V-JEPA 2 (224px = faster inference)            |
| V-JEPA 2 wins                 | Keep V-JEPA 2, park V-JEPA 2.1 for this task        |

Target F1 for production use: **≥ 0.80**

---

## Files

```
exp004_phase4a_rally/
├── README.md                     ← this file
├── train_rally_probe_v21.py      ← V-JEPA 2.1 training script
├── compare_results.py            ← comparison table + plots
└── runs/
    └── rally_v21/                ← V-JEPA 2.1 training output
        ├── best.pt
        ├── final.pt
        └── training_log.json
```

V-JEPA 2 outputs go to: `phase4/phase4a_rally_detection/runs/rally_v2_merged/`
