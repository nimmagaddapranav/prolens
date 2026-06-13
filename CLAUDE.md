# CLAUDE.md

## Environment
- **Machine:** AWS EC2 g6.xlarge (NVIDIA L40S GPU, 48GB VRAM)
- **Conda env:** `vjepa2` — **always prefix Python with `conda run -n vjepa2`**
- **Python:** 3.12 | **Project root:** `/home/ubuntu/vjepa2/prolens/`
- **V-JEPA 2 encoder:** `/home/ubuntu/vjepa2/checkpoints/vitl.pt` (ViT-L, never fine-tuned)

## Project
**ProLens** — iPhone badminton video → per-shot classification. Two branches (rule-based + V-JEPA 2) fuse in Phase 5. Full pipeline, JSON chain, and webapp architecture: see `ARCHITECTURE.md`.

## Shot Taxonomy (v3_final — 12 types)
```
SERVES:   low_serve  high_serve  flick_serve  drive_serve
OVERHEAD: clear  smash  drop
NET:      net_shot  net_kill
OTHERS:   lift  drive  block
```
Court: y=0 near baseline, y=6.7 net, y=13.4 far baseline.

## Experiments

| Exp | Status | Key result |
|-----|--------|------------|
| exp001 | Done | Union ensemble 78.4% — used in Phase 2 shuttle overlay |
| exp002 | Parked | Fails on multi-court end-view |
| exp004 | Closed | Keep V-JEPA 2 (ΔF1=0.002 vs 2.1, within noise) |
| exp005 | In progress | Rule-based shot F1=0.666, target 0.70 |
| exp006 | Parked | Needs 5+ annotated videos |
| exp007 | Done, promoted | RTMPose 6.3× faster than MediaPipe; `phase1/pose_estimator.py` replaced, `phase2/motion_energy.py` wrist indices updated; MS-TCN retrained April 2026: S3 F1=0.574 (was 0.469) with 279-ch features + sequential context + noise corruption |

## Known Pending Fixes
- `phase5/generate_video.py` lines 329–418 — replace double encode (mp4v + ffmpeg) with single ffmpeg pipe.
- `build_training_bank.py` not yet written (needed for exp002 retrain).

## Do Not Touch
`backupRev/` — superseded implementations, kept for reference only.

## Update: April 5, 2026

### exp007 MS-TCN Final State
- S1 break/active: F1=0.786 (254ch, original features only)
- S2 rally/shot: F1=0.907 (267ch + shuttle)
- S3 shot type: F1=0.551 (284ch with shuttle+receiver+sequence)
- Features: 289 total channels (254 base + 12 biomech + 4 inter-player + 7 receiver + 12 sequence + 5 shuttle + 3 contact)
- TrackNetV3 runs parallel with Phase 1 via async subprocess
- Viterbi enforces player alternation (0 violations)
- S3 double-triggering from label flickering still present
- Group A break/rally composites FAILED (features not discriminative)
- Sequence features (prev_shot + shot_number) help S3 via cascade

### exp008 ActionFormer
- Repo cloned, NMS compiled, config tuned for badminton
- input_dim=277 (289 minus 12 sequence context channels)
- feat_stride=1, center_sample_radius=30, embd_dim=128
- 0.56% val mAP on 2 training videos — needs 5+ videos
- Data format ready: just add videos to annotations JSON

### Key Decisions
- Phase 3 rule-based still most reliable for shot DETECTION
- MS-TCN S3 best for shot CLASSIFICATION
- ActionFormer waiting for more annotated data
- LLM fusion planned after 5+ videos with multiple lanes
- Biggest lever: annotate 433s video (d5a59a67)
