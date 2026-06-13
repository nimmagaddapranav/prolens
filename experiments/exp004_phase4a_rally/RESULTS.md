# exp004 — Results

**Closed:** March 22, 2026
**Status:** DONE — V-JEPA 2 is the deployed model

---

## Summary

Both encoders far exceed production threshold (F1 ≥ 0.80). The difference is within
noise (ΔF1 = 0.002). V-JEPA 2 is the correct choice — simpler, faster, fully trained.

---

## Inference Evaluation — IMG_3525 vs Ground Truth (4 rallies, 1529 frames)

| Model | Precision | Recall | F1 | Rallies matched | Avg IoU |
|-------|-----------|--------|----|-----------------|---------|
| Phase 2 (rule-based) | 0.000 | 0.000 | 0.000 | 0 / 4 | 0.000 |
| **V-JEPA 2** (full, 30 ep) | **0.993** | **0.969** | **0.981** | **4 / 4** | **0.961** |
| V-JEPA 2.1 (ep14, crashed) | 0.999 | 0.959 | 0.979 | 4 / 4 | 0.958 |

Phase 2 scores 0.000 because the Phase 2 rally output on this run had a detection quality
issue (wrong threshold run). The rule-based baseline is F1=0.561 from `eval_rule_based.py`.

---

## Per-Rally Breakdown

### V-JEPA 2 (deployed)

| Rally | GT frames | Pred frames | IoU | Δstart | Δend |
|-------|-----------|-------------|-----|--------|------|
| 1 | 58 – 250 | 58 – 242 | 0.958 | +0f | -8f |
| 2 | 377 – 487 | 374 – 490 | 0.948 | -3f | +3f |
| 3 | 622 – 878 | 626 – 878 | 0.984 | +4f | +0f |
| 4 | 1119 – 1470 | 1122 – 1457 | 0.954 | +3f | -13f |

All 4 rallies found. Max boundary error: 13 frames (~0.43s). No false positives.

### V-JEPA 2.1 (epoch 14 checkpoint — training crashed)

| Rally | GT frames | Pred frames | IoU | Δstart | Δend |
|-------|-----------|-------------|-----|--------|------|
| 1 | 58 – 250 | 57 – 241 | 0.948 | -1f | -9f |
| 2 | 377 – 487 | 378 – 486 | 0.982 | +1f | -1f |
| 3 | 622 – 878 | 630 – 865 | 0.918 | +8f | -13f |
| 4 | 1119 – 1470 | 1123 – 1469 | 0.986 | +4f | -1f |

All 4 rallies found. Max boundary error: 13 frames. No false positives.

---

## Decision

```
ΔF1 = 0.002 (V-JEPA 2: 0.981 vs V-JEPA 2.1: 0.979) — well within noise

Decision threshold: promote V-JEPA 2.1 ONLY if ΔF1 ≥ 0.02

VERDICT: Keep V-JEPA 2 (224×224)
```

Reasons to keep V-JEPA 2:
- Performance is identical within measurement noise
- 224×224 input = ~9× fewer tokens per view than 384×384 (1568 vs 4608)
- Inference is significantly faster, VRAM usage lower
- Full 30-epoch training completed — not cut short
- V-JEPA 2.1 training crashed at epoch 14 (inconclusive)

---

## Deployed Model

```
phase4/phase4a_rally_detection/runs/rally_v2_merged/best.pt
```

Called by `backend/services/pipeline_runner.py` in the `phase4a_rally` step.
Output: `phase4/{stem}_rallies_ai.json` → consumed by Phase 5 fusion.

---

## V-JEPA 2.1 — Future Use

V-JEPA 2.1 should be re-evaluated when:
1. Training bank has 20+ annotated videos (current: 2)
2. A full 30-epoch training run completes without crashing
3. The task changes to something that genuinely benefits from 384px detail
   (e.g., shot technique — forehand/backhand — where body angle matters at small scale)

The `train_rally_probe_v21.py` and `inference_rally_v21.py` scripts are preserved
for that future comparison.
