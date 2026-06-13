# ProLens — Full System Architecture

**Last updated:** April 4, 2026 (shuttle trail + continuous progress update)

This document is the single-source-of-truth for how the entire ProLens system fits together:
the webapp, the Phase 0–5 pipeline, the experiment branches, and the training data loop.

---

## 1. System Overview

```
                     ┌─────────────────────────────────────────┐
                     │          prolens.ai  (Browser)          │
                     │  Upload → Setup → Progress → Results    │
                     └──────────────┬──────────────────────────┘
                                    │  HTTP / WebSocket
                     ┌──────────────▼──────────────────────────┐
                     │    FastAPI Backend  (port 8000)          │
                     │  backend/main.py   backend/routers/      │
                     │  backend/services/pipeline_runner.py     │
                     └──────────────┬──────────────────────────┘
                                    │  subprocess (conda run)
                     ┌──────────────▼──────────────────────────┐
                     │        Phase 0 → Phase 5 Pipeline        │
                     │     (Python scripts, never Django)       │
                     └──────────────┬──────────────────────────┘
                                    │  side-effect
                     ┌──────────────▼──────────────────────────┐
                     │          Training Banks                   │
                     │  (grow automatically on every upload)    │
                     └─────────────────────────────────────────┘
```

---

## 2. Webapp Architecture

### API flow (user journey → pipeline trigger)

```
USER ACTION                    HTTP CALL                          STATE
──────────────────────────────────────────────────────────────────────────
1. Upload video                POST /api/upload/video             → UPLOADED
                               ├─ transcode → source.mp4 (H.264, GPU)
                               ├─ ffprobe → VideoMeta
                               ├─ extract thumbnail.jpg
                               └─ JobState created in JobManager

2. Court detection             POST /api/court/{job_id}/detect    → COURT_DETECTED
                               ├─ YOLOv8 keypoints on median frame
                               ├─ compute homography
                               └─ median.jpg → YOLO training bank

3a. Confirm court as-is        POST /api/court/{job_id}/confirm   → COURT_CONFIRMED
    OR
3b. User drags keypoints       POST /api/court/{job_id}/correct   → COURT_CONFIRMED
                               ├─ recompute homography
                               └─ annotation JSON → YOLO training bank

4. Detect players              GET  /api/court/{job_id}/players
                               └─ RT-DETR on first frames → near/far bbox

5. User names players          POST /api/players/{job_id}/name    → PLAYERS_NAMED
                               └─ PlayerInfo[near, far] on JobState

6. ★ START PIPELINE ★          POST /api/pipeline/{job_id}/start  → PROCESSING
                               ├─ guard: status ∈ {PLAYERS_NAMED, COURT_CONFIRMED}
                               ├─ guard: near player assigned ✓
                               ├─ guard: far player assigned ✓
                               └─ asyncio.create_task(run_pipeline(job_id, app))

7. Frontend polls progress     GET  /api/pipeline/{job_id}/stream (SSE, 500ms)
                               └─ { status, current_phase,
                                    phase_progress{0.0→1.0 per phase},
                                    phase_summaries{rally_count, shot_count…},
                                    error }
```

### Inside `run_pipeline()` — linear, Lane 3 only

```
run_pipeline()
│
├─ write court_config.json        from JobState.court homography + keypoints
│
├─ Phase 1: Player Tracking       phase_progress[player_tracking] → 0→1 (real checkpoints)
│   ├─ TrackNetV3 shuttle detect  launched as background subprocess (parallel with Phase 1)
│   │   phase2/run_shuttle.py     → phase2/{stem}_shuttle_filtered.csv
│   │   filtered by court X-bounds + player proximity
│   │   non-fatal: pipeline continues without shuttle if TrackNetV3 fails
│   │
│   ├─ phase1/run_tracking.py     RT-DETR + BoT-SORT + RTMPose         → progress 0.6
│   ├─ phase1/player_filter.py    assign near/far track IDs by name     → progress 0.75
│   ├─ await TrackNetV3 finish                                           → progress 0.85
│   ├─ ffmpeg web-compress _tracked.mp4 → _tracked_web.mp4             → progress 1.0
│   └─ phase1/add_shuttle_trail.py  draws shuttle trail on _tracked.mp4
│       runs as fire-and-forget background task (does NOT block MS-TCN)
│       _tracked_web.mp4 is already written; only raw _tracked.mp4 gets the trail
│
├─ Lane 3: MS-TCN (ACTIVE)        phase_progress[rally_segmentation] → smooth ticker 0→1
│   └─ mstcn_inference.py         phase_progress[shot_analysis]      → 1.0
│       S1 → break vs active      phase_progress[vjepa2_classification]→ 1.0
│       S2 → rally + shot bounds
│       S3 → 12-class shot type
│       optional --shuttle flag: adds 5 shuttle channels to all 3 stages
│       output → results/{job_id}/mstcn_track/{stem}_mstcn_shots.json
│
│       ⚠ Hard fail if Stage 1 model missing — clear error to frontend
│       Progress ticker advances bar 0.1→0.85 over ~3 min while MS-TCN runs
│       (no stdout progress from MS-TCN; ticker is cancelled on completion)
│
│   Lane 1 (rule-based)  DISABLED — re-enable once training data grows
│   Lane 2 (V-JEPA)      DISABLED — re-enable once training data grows
│
└─ Phase 5: Fusion + Video        phase_progress[tactical_fusion] → smooth ticker 0→1
    ├─ fuse_results.py                                                   → progress 0.4
    │   --mstcn-shots only
    │   ├─ rally fusion:  single_source(mstcn_track)
    │   ├─ shot fusion:   single_source(mstcn_track)
    │   ├─ classification: lane3 MS-TCN S3 only
    │   └─ output → results/{job_id}/match_analysis_final.json
    │
    ├─ generate_video.py → results/{job_id}/{stem}_annotated_h264.mp4
    │   Progress ticker advances bar 0.45→0.95 while video renders        → progress 1.0
    │
    └─ status → COMPLETED  (or FAILED with traceback in state.error)
```

### SSE keepalive

The SSE stream (`GET /api/pipeline/{job_id}/stream`, 500 ms poll) sends a
`: keepalive` comment every ~15 s when no state change occurs. This prevents
proxy/browser timeout during long silent phases (TrackNetV3 wait, MS-TCN
inference, video rendering).

### Backend code layout

```
FastAPI Backend
│
├── backend/routers/
│   ├── upload.py          ← saves to uploads/{job_id}/; transcodes to H.264
│   ├── court.py           ← court detection + correction + training bank save
│   ├── players.py         ← player naming (near/far assignment)
│   ├── pipeline.py        ← pipeline start + SSE progress stream
│   └── results.py         ← results retrieval
│
├── backend/services/
│   ├── pipeline_runner.py ← orchestrates all phases via async subprocess
│   ├── court_detection.py ← YOLOv8 keypoint inference (22 keypoints)
│   └── job_manager.py     ← in-memory job state (results persist on disk)
│
└── backend/models/
    └── schemas.py         ← JobState, JobStatus, PipelinePhase, VideoMeta
```

### Disk layout per upload job

```
results/{job_id}/
├── court_config.json             ← written by pipeline_runner at start
│
├── phase1/
│   ├── {stem}_tracks.json            ← all detected persons (RT-DETR + BoT-SORT)
│   ├── {stem}_tracks_players.json    ← filtered to near + far player
│   ├── {stem}_tracked.mp4            ← tracking overlay video (may have shuttle trail)
│   └── {stem}_tracked_web.mp4        ← 960px web-optimised version (no shuttle trail)
│
├── phase2/
│   └── {stem}_shuttle_filtered.csv   ← TrackNetV3 output, court+proximity filtered
│       (always written; empty/absent if TrackNetV3 failed)
│
├── mstcn_track/                  ← Lane 3 (ACTIVE)
│   └── {stem}_mstcn_shots.json   ← rallies + shots + shot_type (S1→S2→S3)
│
├── match_analysis_final.json     ← Phase 5 fused output (served to frontend)
└── {stem}_annotated_h264.mp4    ← annotated video (served to frontend)

─── DISABLED lanes (not written while lanes 1/2 are off) ───────────────
  phase3/    ← lane1: {stem}_shots.json, {stem}_classified_shots.json
  phase4/    ← lane2: {stem}_near.mp4, {stem}_far.mp4,
                       rallies_ai.json, shots_ai.json, classified_shots.json
```

---

## 3. Main Pipeline — Phase 0 to Phase 5

```
RAW VIDEO (iPhone .mp4 / HEVC)
         │
         ▼
┌──────────────────────────────────────────────────────────────────────┐
│  PHASE 0 — Court Calibration                                         │
│                                                                       │
│  Two paths, same output:                                              │
│  A) Auto:   court_detection.py (YOLO11m-pose, 22 keypoints)          │
│             → median frame detection → homography                     │
│  B) Manual: court_annotator_v5.jsx + court_calibration.py            │
│             → user clicks 32 points → homography                     │
│                                                                       │
│  Output: phase0/output/court_config.json                              │
│    • homography_pixel_to_court  (3×3 matrix)                          │
│    • homography_court_to_pixel  (3×3 matrix)                          │
│    • court_dimensions (net=6.7m, court_length=13.4m)                 │
│    • frame_size: {width, height}                                      │
└──────────────────────────┬───────────────────────────────────────────┘
                           │ court_config.json
                           ▼
┌──────────────────────────────────────────────────────────────────────┐
│  PHASE 1 — Player Tracking                                           │
│                                                                       │
│  run_tracking.py:                                                     │
│    RT-DETR-X (object detection, every frame)                          │
│    + BoT-SORT (multi-object tracking, re-ID across occlusions)        │
│    + shirt-color HSV re-ID (recover identity after total occlusion)  │
│    + RTMPose (17 COCO keypoints per tracked player, per frame)       │
│      [promoted from exp007 — 6.3× faster than MediaPipe]             │
│                                                                       │
│  player_filter.py:                                                    │
│    Per-frame role selection: for each frame keep the highest-        │
│    confidence "near" and "far" classified player regardless of       │
│    track_id. Eliminates BoT-SORT track-fragmentation loss (fixed     │
│    April 2026 — far player was previously under-covered because      │
│    BoT-SORT IDs start at 1 while Phase 0 assigned placeholder 0).   │
│    Court position (foot_point → homography) determines near/far      │
│                                                                       │
│  Output: phase1/output/{stem}_tracks_players.json                    │
│    Per frame: bbox, foot_point, court_pos,                           │
│               pose.landmarks_xy [[x,y]×17] (COCO),                   │
│               pose.landmarks_vis [conf×17],                           │
│               joint_angles (knees, elbows, hips, shoulders, wrists),  │
│               body_angles (arm_elevation, torso_lean, ...)            │
└──────┬───────────────────────────────────────────────────────────────┘
       │ tracks_players.json
       │
       ▼
═══════════════════════════════════════════════════════════════════════
 LANE 3: MS-TCN  (ACTIVE — sole source for rally, shot, classification)
═══════════════════════════════════════════════════════════════════════
       │
       ▼
┌─────────────────────────────────────────────────────────────────────┐
│ MS-TCN TRACK  (lane3_mstcn)                                         │
│                                                                     │
│ mstcn_inference.py  (exp007, promoted)                              │
│                                                                     │
│ Input: tracks_players.json + court_config.json                      │
│        optional: phase2/{stem}_shuttle_filtered.csv                 │
│                                                                     │
│ 284-channel feature vector per frame (April 2026 update):          │
│  • 113 near player  (joint positions, velocities, angles …)        │
│  • 113 far player                                                   │
│  • 4   inter-player (relative distance, court positions)            │
│  • 24  biomechanical (body lean, knee flexion, swing phase …)      │
│  • 13  composite break/rally + receiver-reaction features           │
│  • 11  prev_shot one-hot [267:278] — last completed shot in rally  │
│         (alphabetical: block/clear/drive/drop/flick_serve/          │
│          high_serve/lift/low_serve/net_kill/net_shot/smash)         │
│  • 1   shot_number_norm [278] — shot index in rally / 10           │
│  • 5   shuttle channels [279:284] — from TrackNetV3 CSV            │
│         [279] shuttle_detected (0/1)                                │
│         [280] shuttle_x  (normalised by frame width)               │
│         [281] shuttle_y  (normalised by frame height)               │
│         [282] shuttle_vx (raw pixel delta x)                        │
│         [283] shuttle_vy (raw pixel delta y)                        │
│         All zeros if shuttle CSV missing or TrackNetV3 failed.      │
│                                                                     │
│  Channels [267:284] appended AFTER z-score normalisation of        │
│  [0:267] — context + shuttle channels are not normalised.           │
│                                                                     │
│ 3-stage cascade:                                                    │
│  S1: break / active segmentation  → rally candidates  (266-ch)    │
│  S2: rally / shot boundary detect → shot contact frames (272-ch)   │
│  S3: 11-class shot type           → shot_type per shot  (284-ch)  │
│                                                                     │
│  Sequential S3 inference: shots processed in temporal order        │
│  within each S1-detected rally. Shot N gets prev_shot = majority-  │
│  vote S3 prediction of shot N-1 (zeros for first shot in rally).   │
│                                                                     │
│  Training: 30% noise corruption on prev_shot channels [267:278]    │
│  per epoch — prevents over-reliance; treats context as soft hint.  │
│                                                                     │
│ Test metrics (28 train / 7 held-out rallies, April 2026):          │
│  S1 F1=0.704  S2 F1=0.894  S3 F1=0.574  end-to-end macro-F1=0.497 │
│  Strong: lift=0.742, net_shot=0.724, flick_serve=0.762            │
│  Zero:   net_kill=0.000  (only 45 test frames, needs more data)    │
│                                                                     │
│ Hard fail if Stage 1 model missing (clear error to frontend)        │
│                                                                     │
│ Output: mstcn_track/{stem}_mstcn_shots.json                         │
│  • rallies[]   (from S1)                                            │
│  • shots[]     (from S2, with contact_frame + clip_range)          │
│  • shot_type   (from S3, with confidence)                           │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
 ── DISABLED ────────────────────────────────────────────────────────
  Lane 1 (rule-based):  Phase 2 rally seg → Phase 3 shot seg
                        → MS-TCN S3 --stage3-only classification
                        Re-enable in pipeline_runner.py when ready.

  Lane 2 (V-JEPA 2):   videoPreprocessor crops → Phase 4A rally
                        → Phase 4B shot detection → Phase 4C classify
                        Re-enable in pipeline_runner.py when ready.
 ─────────────────────────────────────────────────────────────────────
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│  PHASE 5 — Fusion + Final Output                                    │
│                                                                     │
│  fuse_results.py  (lane3-only mode):                                │
│                                                                     │
│  Rally fusion:                                                      │
│    Single source → mstcn_track rallies used as-is                  │
│    (multi-source IoU fusion will activate when lanes 1/2 enabled)  │
│                                                                     │
│  Shot fusion:                                                       │
│    Single source → mstcn_track shots used as-is                    │
│                                                                     │
│  Classification (lane3 only):                                       │
│    shot_type: MS-TCN S3 prediction + confidence                    │
│    technique / direction / width / court_side: null (until         │
│    V-JEPA lane2 re-enabled)                                         │
│                                                                     │
│  Scoring: BWF rally-point, winner = next rally's server             │
│                                                                     │
│  generate_video.py:                                                 │
│  • Draws rally/shot overlays, scores, player names on every frame  │
│  • Output: {stem}_annotated_h264.mp4                                │
│                                                                     │
│  Output: results/{job_id}/match_analysis_final.json                 │
│          results/{job_id}/{stem}_annotated_h264.mp4                 │
└─────────────────────────────────────────────────────────────────────┘
```

### JSON Chain (active path — lane3-only mode)

| Output file | Written by | Consumed by | Status |
|-------------|-----------|-------------|--------|
| `results/{job_id}/court_config.json` | pipeline_runner (Phase 0) | Phase 1, MS-TCN | ✅ Active |
| `results/{job_id}/phase1/*_tracks.json` | Phase 1 run_tracking | player_filter.py | ✅ Active |
| `results/{job_id}/phase1/*_tracks_players.json` | Phase 1 player_filter | MS-TCN lane3 | ✅ Active |
| `results/{job_id}/phase1/*_tracked.mp4` | Phase 1 run_tracking | add_shuttle_trail (bg) | ✅ Active |
| `results/{job_id}/phase1/*_tracked_web.mp4` | ffmpeg web-compress | Frontend video player | ✅ Active |
| `results/{job_id}/phase2/*_shuttle_filtered.csv` | TrackNetV3 (parallel with Phase 1) | MS-TCN --shuttle | ✅ Active |
| `results/{job_id}/mstcn_track/*_mstcn_shots.json` | MS-TCN lane3 (exp007) | Phase 5 | ✅ Active |
| `results/{job_id}/match_analysis_final.json` | Phase 5 fuse_results.py | Frontend results page | ✅ Active |
| `results/{job_id}/*_annotated_h264.mp4` | Phase 5 generate_video.py | Frontend video player | ✅ Active |
| `results/{job_id}/phase2/*_rallies.json` | Lane 1: Phase 2 | Phase 3, Phase 5 | ⏸ Disabled |
| `results/{job_id}/phase3/*_shots.json` | Lane 1: Phase 3 rule-based | Phase 5 | ⏸ Disabled |
| `results/{job_id}/phase3/*_classified_shots.json` | Lane 1: MS-TCN --stage3-only | Phase 5 | ⏸ Disabled |
| `results/{job_id}/phase4/*_near.mp4` | Lane 2: videoPreprocessor | Phase 4A, 4B, 4C, training bank | ⏸ Disabled |
| `results/{job_id}/phase4/*_far.mp4` | Lane 2: videoPreprocessor | Phase 4A, 4B, 4C, training bank | ⏸ Disabled |
| `results/{job_id}/phase4/rallies_ai.json` | Lane 2: Phase 4A | Phase 5 | ⏸ Disabled |
| `results/{job_id}/phase4/shots_ai.json` | Lane 2: Phase 4B | Phase 5 | ⏸ Disabled |
| `results/{job_id}/phase4/classified_shots.json` | Lane 2: Phase 4C | Phase 5 | ⏸ Disabled |

---

## 4. Experiment Branches

Experiments live entirely inside `experiments/` — the main pipeline (phase0–phase5 and backend) is **never modified** during experimentation. Results are validated in isolation, then promoted to the main pipeline when they meet the promotion threshold.

```
prolens/
│
├── phase0/ ← STABLE (never modified during experiments)
├── phase1/ ← STABLE
├── phase2/ ← STABLE
├── phase3/ ← STABLE
├── phase4/ ← STABLE
├── phase5/ ← STABLE
├── backend/ ← STABLE
│
└── experiments/                     ← all experimental work lives here
    │
    ├── exp001_wasb_tracknet_ensemble/
    │   ├── README.md
    │   ├── run_wasb_inference.py    ← WASB shuttle detection
    │   ├── ensemble_tracker.py      ← TrackNetV3 + WASB union
    │   ├── render_shuttle_overlay.py ← cyan blob + trail onto raw video
    │   └── output/
    │       └── IMG_3525_shuttle_overlay.mp4
    │   STATUS: ✅ DONE — used in webapp pipeline (TrackNetV3 overlay)
    │   PROMOTION: render_shuttle_overlay.py called by pipeline_runner.py
    │              to produce raw_shuttle.mp4 for V-JEPA 2 training bank
    │
    ├── exp002_auto_court_detection/
    │   ├── README.md
    │   ├── train_court_keypoints.py  ← YOLO11m-pose training
    │   ├── auto_court_detect.py      ← inference → court_config.json
    │   ├── merged_dataset_v6/        ← 51 end-view + 1120 Roboflow images
    │   ├── runs/court_kp_v6_merged/  ← best model (22 keypoints)
    │   └── training_bank/            ← YOLO annotation bank (auto-fill from webapp)
    │   STATUS: ✅ DONE — deployed to backend/services/court_detection.py
    │   CAVEAT: fails on multi-court end-view. Manual Phase 0 = fallback.
    │           Revisit after 100+ end-view annotations in training_bank.
    │
    ├── exp003_vjepa21/
    │   ├── README.md
    │   ├── RESULTS.md
    │   └── vjepa21_encoder.py        ← V-JEPA 2.1 (384×384) encoder wrapper
    │   STATUS: ✅ DONE — VJEPAEncoder21 imported by exp004
    │
    ├── exp004_phase4a_rally/
    │   ├── README.md
    │   ├── train_rally_probe.py      ← V-JEPA 2 AttentiveProbe training
    │   ├── inference_rally.py        ← V-JEPA 2 (224×224) inference
    │   ├── inference_rally_v21.py    ← V-JEPA 2.1 (384×384) inference
    │   └── output/
    │       ├── IMG_3525_rallies_v2.json    ← V-JEPA 2 result   (F1=0.981)
    │       ├── IMG_3525_rallies_v21.json   ← V-JEPA 2.1 result (F1=0.938)
    │       ├── match2_rallies_v2.json
    │       └── match2_rallies_v21.json
    │   STATUS: ✅ DONE — V-JEPA 2 (224×224) rally probe is the deployed model
    │   PENDING: compare_results.py (V-JEPA 2 vs 2.1 side-by-side table)
    │
    ├── exp005_rule_based_signals/
    │   ├── README.md                 ← root cause analysis + proposed fixes
    │   ├── motion_energy_v2.py       ← improved signal computation (6 changes)
    │   ├── run_exp005.py             ← runs v2 on a video
    │   ├── eval_exp005.py            ← baseline vs v2 side-by-side comparison
    │   └── output/
    │       ├── IMG_3525_energy_v2.json
    │       └── IMG_3525_rallies_v2.json
    │   STATUS: ⚠️  PARTIAL — F1 0.561→0.666 (target ≥ 0.70)
    │   NEXT:   Tune high_wrist_speed threshold (25px→~12px), fix both_at_base
    │   PROMOTES TO: phase2/motion_energy.py (if ≥ 0.70 F1)
    │
    ├── exp006_tcn_shot_detection/
    │   ├── README.md                 ← architecture + flow spec
    │   ├── feature_extractor.py     ← tracks_players.json → [T,15] tensor
    │   ├── label_generator.py       ← ground_truth.json → soft Gaussian labels
    │   ├── tcn_model.py             ← ShotTCN (29K params, 91-frame receptive field)
    │   ├── train_shot_tcn.py        ← LOO-CV training (fold1: match2→IMG_3525, fold2: vice versa)
    │   ├── inference_shot_tcn.py    ← runs TCN → shots_tcn.json (Phase 3 compatible format)
    │   ├── eval_shot_tcn.py         ← TCN vs Phase 3 vs ground truth comparison
    │   ├── runs/
    │   │   ├── fold1_train_match2/best.pt    (IMG_3525 F1=0.458)
    │   │   └── fold2_train_IMG3525/best.pt   (match2 F1=0.596)
    │   └── output/
    │       ├── IMG_3525_shots_tcn.json
    │       ├── match2_shots_tcn.json
    │       └── eval_comparison.json
    │   STATUS: 🔴 PARKED — data bottleneck (2 videos, 42 shots, LOO-CV)
    │   UNBLOCK: needs 5+ annotated videos from training bank
    │   PROMOTES TO: phase3/ shot detector (replaces wrist spike heuristic)
    │
    └── exp007_rtmpose/
        ├── README.md                 ← results + inference guide
        ├── mstcn_inference.py        ← full-cascade + stage3-only inference
        ├── scripts/
        │   ├── ms_tcn.py            ← MS-TCN model definition
        │   ├── compute_features.py  ← 279-channel feature extraction
        │   │     --gt flag generates per-frame labels from ground_truth.json
        │   │     compute_sequence_features() builds channels [267:279]
        │   └── ms_tcn_hierarchical_merged.py ← training (28/7 train/test split)
        │         --s3-only flag: load existing S1/S2, retrain S3 only
        │         IN_CHANNELS_S3=279; noise corruption on prev_shot channels
        ├── models/
        │   ├── ms_tcn_final_stage1.pt  ← S1: break/active, 261-ch input
        │   ├── ms_tcn_final_stage2.pt  ← S2: rally/shot,   267-ch input
        │   ├── ms_tcn_final_stage3.pt  ← S3: 11 shot types, 279-ch input
        │   └── training_stats.npz      ← mean/std for channels [0:267] only
        └── output/
            ├── ms_tcn_merged_results.txt  ← CV + held-out test metrics
            ├── ms_tcn_test_predictions.json
            ├── *_features.npy             ← (1529,279), (2680,279), (15930,279)
            └── *_frame_labels.json        ← per-frame labels from ground_truth.json
        STATUS: ✅ DONE — promoted to lane3_mstcn (sole active lane)
        KEY RESULTS (April 2026 retrain, V1+V2+V3, 28/7 split):
          S1 F1=0.704  S2 F1=0.894  S3 F1=0.574  end-to-end macro-F1=0.497
          lift=0.742  net_shot=0.724  flick_serve=0.762  smash=0.532
          net_kill=0.000 (45 test frames — needs more annotated data)
        HISTORY:
          single-video (match1 only)  S3 F1=0.062  (March 2026)
          three-video 267-ch          S3 F1=0.469  (March 2026)
          three-video 279-ch +noise   S3 F1=0.574  (April 2026)  ← current
          three-video 284-ch +shuttle retrain pending
        WHAT CHANGED (April 2026 — 279-ch):
          1. player_filter.py rewritten — per-frame role selection fixes
             BoT-SORT track fragmentation; far player coverage 1.3k→13.5k frames
          2. compute_features.py +12 sequence context channels [267:279]:
             prev_shot one-hot (11 classes) + shot_number_norm
          3. ms_tcn_hierarchical_merged.py: IN_CHANNELS_S3=279; normalisation
             applied to [0:267] only; 30% noise corruption on [267:278] during
             S3 training; --s3-only flag for fast S3-only iteration
          4. mstcn_inference.py: sequential per-shot S3 (shot N gets prev_shot
             from majority-vote prediction of shot N-1); same in stage3-only mode
          5. mstcn_inference.py: Viterbi player assignment — strict near/far
             alternation per rally; replaces per-shot wrist speed heuristic
        WHAT CHANGED (April 2026 — shuttle channels):
          6. compute_features.py: +5 shuttle channels [279:284] from TrackNetV3
             CSV (shuttle_detected, x, y, vx, vy); zeros if CSV missing
          7. ms_tcn_hierarchical_merged.py: IN_CHANNELS updated to
             S1=266, S2=272, S3=284; shuttle appended after normalisation
          8. pipeline_runner.py: TrackNetV3 runs in parallel with Phase 1;
             shuttle CSV passed to MS-TCN via --shuttle flag
          9. phase1/add_shuttle_trail.py: draws fading shuttle trail on
             _tracked.mp4 as background task (does not block MS-TCN)
         10. pipeline_runner.py: continuous progress via real checkpoints +
             background tickers for MS-TCN and generate_video phases
         11. SSE keepalive comment every ~15 s to prevent proxy timeout
        PROMOTION:
          phase1/pose_estimator.py  ← RTMPose replaces MediaPipe (6.3× faster)
          phase2/motion_energy.py   ← wrist COCO indices updated (9,10 vs 15,16)
          phase2/run_shuttle.py     ← TrackNetV3 CLI wrapper (new)
          phase1/add_shuttle_trail.py ← shuttle trail overlay (new)
          mstcn_inference.py        ← sole rally+shot+classification source; Viterbi player assign
          pipeline_runner.py        ← lane3_mstcn only; TrackNetV3 parallel; continuous progress
          phase5/fuse_results.py    ← single-source mode, lane3 classification only
```

### Promotion Path (experiment → main pipeline)

```
Experiment validates against: F1, IoU, precision/recall targets in README
              │
              ├── PASS (≥ promote threshold)
              │     → Code reviewed → copied to the relevant phase/
              │     → Main pipeline re-run on all videos → results verified
              │     → Default behaviour switched over (old code as fallback)
              │
              └── FAIL (below threshold)
                    → Tuning continues in experiments/
                    → Main pipeline untouched
```

---

## 5. Training Banks — Collected Automatically by the Webapp

Every video uploaded through the webapp contributes to two training banks. No extra work is needed during normal usage.

### Bank 1 — YOLO Court Detection

```
Trigger: User manually corrects the auto-detected court keypoints

Collection point: POST /api/court/{job_id}/correct
                  → backend/routers/court.py
                  → saves to:

experiments/exp002_auto_court_detection/training_bank/
├── images/
│   └── {job_id}_median.jpg          ← temporal median frame (players removed)
└── annotations/
    └── {job_id}_court.json           ← pixel_points + court_points_meters + image_size

Retrain trigger: ~50–100 new annotations, or when auto-detect fails on new facility
Retrain script:  experiments/exp002_auto_court_detection/train_court_keypoints.py
Deploy to:       backend/services/court_detection.py  (model path updated)
```

### Bank 2 — V-JEPA 2 (Shot + Rally)

```
Trigger: Every upload — CURRENTLY DISABLED (lane2_vjepa is off)
         Will re-activate automatically when lane2 is re-enabled.

Collection point: pipeline_runner.py (post lane2 completion)
                  → saves to:

videoPreprocessor/training_bank/{job_id}/
├── raw.mp4              ← hardlink to original upload (zero extra disk)
├── raw_shuttle.mp4      ← same video + cyan shuttle blob + 8-frame fading trail
│                           (rendered from Phase 2 TrackNetV3 CSV, ~27% coverage)
├── near.mp4             ← 384×384 near player crop
├── far.mp4              ← 384×384 far player crop
└── meta.json            ← player names, timestamp, pre-filled annotation commands

ground_truth.json        ← NOT auto-generated — must be added manually offline
                            (see Section 6 below for exact placement + format)
```

### What the training bank enables

| Bank entry state | Enables |
|-----------------|---------|
| raw.mp4 + near.mp4 + far.mp4 only | Passive collection — waiting for annotation |
| + ground_truth.json (rally segments) | Phase 4A rally probe retrain |
| + ground_truth.json (shots + types) | Phase 4B shot detection retrain |
| + ground_truth.json (all attributes) | Phase 4C shot classification retrain |
| + ground_truth.json (all) | exp006 TCN shot detection retrain |

---

## 6. Ground Truth JSON — Where to Put It

`ground_truth.json` is the **only manual input** required to unlock model training from the bank. Everything else is collected automatically.

### How to create it

1. Open `videoPreprocessor/VideoAnnotator.html` in Chrome (drag the .html file — no server needed)
2. Click "Load Video" → select `videoPreprocessor/training_bank/{job_id}/raw.mp4`
   - If iPhone HEVC won't play in Chrome, convert first:
     ```bash
     ffmpeg -i training_bank/{job_id}/raw.mp4 \
            -c:v libx264 -preset fast -crf 23 -c:a aac \
            training_bank/{job_id}/raw_h264.mp4
     ```
     Annotate from `raw_h264.mp4` — frame numbers are identical.
3. Label using keyboard shortcuts:
   ```
   Space         play / pause
   R             toggle rally / break boundary
   S             mark shot contact frame
   1–9, 0, a, b  shot type (see taxonomy below)
   F / K         forehand / backhand
   ← →           straight / cross
   N / W         normal / wide width
   E / O         even / odd court side
   ```
4. Click "Export Ground Truth" → save as `ground_truth.json`
5. **Place the file here:**

```
videoPreprocessor/training_bank/{job_id}/ground_truth.json   ← EXACT location
```

That's it. Training scripts scan this path automatically.

### Expected JSON structure

```json
{
  "metadata": {
    "fps": 29.97,
    "total_frames": 1529,
    "video_file": "raw.mp4"
  },
  "segments": [
    {
      "type": "break",
      "start_frame": 0,
      "end_frame": 108
    },
    {
      "type": "rally",
      "start_frame": 109,
      "end_frame": 410,
      "shots": [
        {
          "clip_start_frame": 109,
          "clip_end_frame":   168,
          "shot_type":        "flick_serve",
          "technique":        "forehand",
          "direction":        "straight",
          "width":            "normal",
          "court_side":       "even",
          "player":           "near"
        }
      ]
    }
  ]
}
```

### Shot taxonomy (v3_final — 12 types)

```
SERVES:   1=low_serve   2=high_serve  3=flick_serve  4=drive_serve
OVERHEAD: 5=clear       6=smash       7=drop
NET:      8=net_shot    9=net_kill
OTHERS:   0=lift        a=drive       b=block
```

### What happens after you drop ground_truth.json in

```
videoPreprocessor/training_bank/{job_id}/ground_truth.json added
                   │
    ┌──────────────┼────────────────────────────────────┐
    │              │                                     │
    ▼              ▼                                     ▼
Phase 4A       Phase 4B / 4C                        exp006 TCN
Rally probe    Shot detection + classification      Shot detection
               probe retrain

Run: experiments/exp004_phase4a_rally/train_rally_probe.py
     (reads ground_truth.json rally segments → sliding window labels)

Run: videoPreprocessor/clip_extractor_gt.py
     (reads ground_truth.json shots → extracts fixed-length clips)
     then: videoPreprocessor/train_shot_probe.py

Run: experiments/exp006_tcn_shot_detection/feature_extractor.py
     + label_generator.py + train_shot_tcn.py
     (reads ground_truth.json → soft Gaussian labels → LOO-CV training)
```

Full step-by-step retrain instructions: `HowToTrainFromBank.md`

---

## 7. Training Data Loop — End to End

```
User uploads video via prolens.ai
          │
          ▼
Pipeline runs (Phase 0–5)
  ├── Phase 0: auto court_config.json
  ├── Phase 1: tracks_players.json + MediaPipe pose
  ├── Phase 2: rallies.json + shuttle_filtered.csv
  ├── Phase 3A: shots.json (rule-based)
  ├── Phase 3B: mstcn_shots.json (MS-TCN AI, exp007)
  ├── Phase 4A: rallies_ai.json (V-JEPA 2 rally probe)
  │   + renders raw_shuttle.mp4 (cyan blob overlay)
  ├── Phase 4B/4C: match_analysis.json (shot classification)
  └── Phase 5: match_analysis_final.json + annotated video
          │
          ▼
Training bank auto-filled:
  videoPreprocessor/training_bank/{job_id}/
    raw.mp4, raw_shuttle.mp4, near.mp4, far.mp4, meta.json
          │
          ▼
You annotate offline (VideoAnnotator.html):
  → ground_truth.json  dropped into training_bank/{job_id}/
          │
          ▼
Retrain (offline, when bank has enough videos):
  ┌───────────────────────────────────────────┐
  │  Phase 4A rally probe    ≥ 20 annotated   │
  │  Phase 4B shot detect    ≥ 20 annotated   │
  │  Phase 4C shot classify  ≥ 10 annotated   │
  │  Phase 3B MS-TCN retrain ≥ 35 rallies     │
  │  exp006 TCN shot detect  ≥  5 annotated   │
  │  YOLO court detect       ≥ 50 corrections │
  └───────────────────────────────────────────┘
          │
          ▼
Deploy new models → better pipeline on next upload
          │
          ▼
More uploads → more bank data → repeat
```

### Accuracy growth curve (Phase 4C — most data-hungry)

```
1  video  (~20 shots)   → proof of concept, ~60% accuracy
5  videos (~100 shots)  → meaningful, ~70% accuracy
10 videos (~200 shots)  → usable, ~75% accuracy
20 videos (~400 shots)  → solid, ~85% accuracy
50 videos (~1000 shots) → production quality
```

---

## 8. Key File Locations (Quick Reference)

```
prolens/
│
├── ARCHITECTURE.md              ← this file
├── CLAUDE.md                    ← instructions for Claude Code
├── HowToTrainFromBank.md        ← step-by-step retrain guide
│
├── phase0/
│   ├── court_calibration.py     ← manual court → homography
│   └── output/court_config.json ← shared by all phases
│
├── phase1/
│   ├── run_tracking.py          ← RT-DETR + BoT-SORT + MediaPipe
│   ├── player_filter.py         ← near/far assignment
│   └── output/*_tracks_players.json
│
├── phase2/
│   ├── run_rally_segmentation.py
│   ├── motion_energy.py         ← dual-channel signal computation
│   ├── eval_rule_based.py       ← signal health evaluation
│   └── output/*_rallies.json, *_shuttle_filtered.csv
│
├── phase3/
│   ├── run_shot_classification.py   ← Phase 3A rule-based
│   └── output/*_shots.json
│
├── phase3b/
│   └── output/*_mstcn_shots.json    ← Phase 3B MS-TCN output
│
├── phase4/
│   ├── phase4a_rally_detection/
│   │   ├── train_rally_probe.py
│   │   ├── inference_rally.py
│   │   └── runs/rally_v1/best.pt
│   └── phase4b_shot_detection/
│       └── (not yet deployed)
│
├── phase5/
│   ├── fuse_results.py
│   ├── generate_video.py
│   └── output/match_analysis_final.json, *_annotated_h264.mp4
│
├── videoPreprocessor/
│   ├── video_preprocessor.py    ← near/far crop generation
│   ├── VideoAnnotator.html      ← offline annotation tool (open in Chrome)
│   ├── clip_extractor_gt.py     ← ground_truth → training clips (Phase 4C)
│   ├── train_shot_probe.py      ← Phase 4C V-JEPA 2 training
│   ├── inference.py             ← Phase 4C inference
│   ├── merge_datasets.py        ← multi-video dataset merge
│   ├── training_bank/           ← auto-filled on every upload
│   │   └── {job_id}/
│   │       ├── raw.mp4
│   │       ├── raw_shuttle.mp4
│   │       ├── near.mp4
│   │       ├── far.mp4
│   │       ├── meta.json
│   │       └── ground_truth.json  ← YOU ADD THIS (Section 6)
│   └── datasets/
│       ├── {job_id}/clips/
│       └── merged/clips/
│
├── backend/
│   ├── main.py
│   ├── routers/           ← upload, court, players, pipeline, results
│   └── services/
│       ├── pipeline_runner.py
│       ├── court_detection.py
│       └── job_manager.py
│
├── experiments/
│   ├── exp001_wasb_tracknet_ensemble/ ← shuttle detection ensemble (✅ deployed)
│   ├── exp002_auto_court_detection/   ← YOLO court keypoints     (✅ deployed)
│   │   └── training_bank/             ← YOLO annotation bank
│   ├── exp003_vjepa21/                ← V-JEPA 2.1 encoder       (✅ used by exp004)
│   ├── exp004_phase4a_rally/          ← rally probe training      (✅ deployed)
│   ├── exp005_rule_based_signals/     ← signal improvement        (⚠️ partial)
│   ├── exp006_tcn_shot_detection/     ← TCN shot detector         (🔴 parked)
│   └── exp007_rtmpose/                ← RTMPose + MS-TCN Phase 3B (✅ promoted)
│
└── models/
    └── court_kp_v6_merged/weights/best.pt  ← deployed YOLO court model
```

---

## 9. V-JEPA 2 Encoder — Critical Constraints

```
Model:   /home/ubuntu/vjepa2/checkpoints/vitl.pt
Type:    ViT-L, 1024-dimensional embeddings
Input:   224×224 (V-JEPA 2) or 384×384 (V-JEPA 2.1)
Status:  ALWAYS FROZEN — never fine-tuned, never modified

The encoder is shared across:
  Phase 4A — rally detection probe
  Phase 4B — shot detection probe
  Phase 4C — shot classification probe (5 heads)
  exp004   — rally detection comparison (V-JEPA 2 vs 2.1)

Only the lightweight AttentiveProbe heads are trained.
Training the encoder would require orders-of-magnitude more data.
```

---

## 10. Running the Backend

```bash
# Start backend (from prolens/ directory)
PYTHONUNBUFFERED=1 /home/ubuntu/miniconda3/envs/vjepa2/bin/uvicorn main:app \
    --host 0.0.0.0 --port 8000 --reload \
    --app-dir /home/ubuntu/vjepa2/prolens/backend &>> /tmp/uvicorn.log &

# Check logs
tail -f /tmp/uvicorn.log

# Check if running
pgrep -f uvicorn && echo "running" || echo "stopped"
```

All Python commands in the pipeline use:
```bash
conda run -n vjepa2 python <script>
```
Never bare `python` — always the `vjepa2` conda environment.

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
