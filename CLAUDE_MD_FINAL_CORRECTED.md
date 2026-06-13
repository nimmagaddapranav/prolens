## Session Update — March 20, 2026 (Final Corrected)

### exp002 Auto Court Detection — SOLVED ✅
- bbox fix worked: homography-projected court corners → correct bbox → correct court detection
- Auto: 0.053m reproj error vs Manual: 0.038m — both produce correct overlays
- Model: runs/court_kp_v6_merged/weights/best.pt (22 keypoints, merged dataset)
- auto_court_detect.py has mirror post-processing for left-side points
- Annotator v6 (jsx+html) computes bbox from homography, has live yellow trapezoid preview

### V-JEPA 2 Input — THREE VIEWS (corrected)
V-JEPA 2 uses clip_extractor_gt.py with three video inputs:
```
--raw-video  = exp001 shuttle overlay (full frame + cyan shuttle blobs + trail)
--near-video = _near.mp4 (384×384 near player crop from videoPreprocessor)
--far-video  = _far.mp4 (384×384 far player crop from videoPreprocessor)
```
All three views are fed to V-JEPA 2. NOT just crops. The shuttle overlay is the full-frame view with TrackNetV3 + WASB ensemble detections rendered as cyan blobs.

### Pipeline Architecture (VERIFIED, CORRECTED)
```
Phase 0: Auto court detect (exp002) + manual fallback
  │       → court_config.json
  │
Phase 1: RT-DETR + BoT-SORT player tracking
  │       → tracks_players.json
  │
  ├──── BRANCHES AFTER PHASE 1 ──────────────────────────────────────┐
  │                                                                   │
  │ RULE-BASED PATH                    V-JEPA 2 PATH                 │
  │ (runs on RAW video)                                               │
  │                                    videoPreprocessor              │
  │ Phase 2: Rally segmentation          → _near.mp4 (384×384)       │
  │   → motion energy + TrackNetV3       → _far.mp4  (384×384)       │
  │   → serve_pos_score                                               │
  │   → rallies.json                   exp001: TrackNetV3 + WASB     │
  │                                      → shuttle_overlay.mp4       │
  │ Phase 3: Shot detection              (full frame + cyan blobs)   │
  │   → wrist accel + shuttle                                        │
  │   → shots.json                     clip_extractor_gt.py          │
  │                                      --raw-video = shuttle_overlay│
  │                                      --near-video = _near.mp4    │
  │                                      --far-video = _far.mp4      │
  │                                      → clips for V-JEPA 2       │
  │                                                                   │
  │                                    Phase 4A: Rally detect probe   │
  │                                    Phase 4B: Shot detect probe    │
  │                                    Phase 4C: Shot classify        │
  │                                      (videoPreprocessor/          │
  │                                       inference.py)               │
  │                                      → match_analysis.json       │
  │                                                                   │
  └──────────────────┬────────────────────────────────────────────────┘
                     │
               Phase 5: FUSION
                 Rally: temporal IoU ≥ 0.3 → confirmed (union bounds)
                 Shots: ±15 frame match → confirmed (avg contact, AI player preferred)
                 Classification: ±20 frame match → attach type/technique/direction
                 Scoring: BWF rally-point, winner = next rally's server
                 → match_analysis_final.json
                 → annotated video
```

### prolens.ai Webapp — Next Build
- Domain: prolens.ai (owned by user)
- Stack: FastAPI + React PWA on this EC2
- Location: ~/vjepa2/prolens/webapp/

**User Flow:**
1. Upload video
2. Auto court detect (exp002) → user confirms or manually corrects (live trapezoid at 4+ pts)
3. Player naming (RT-DETR crops shown, user enters names, can swap)
4. Pipeline processes (WebSocket progress)
5. Results dashboard (annotated video, rally timeline, shot stats, AI coach)

**Data Collection (automatic from every upload):**
```
exp002 training bank:
  → Every court correction saved as v6 JSON (bbox + keypoints)
  → Retrain monthly → auto-detect improves

V-JEPA 2 training bank:
  → shuttle_overlay.mp4 + _near.mp4 + _far.mp4 saved per video
  → Auto-generated clips from rally/shot boundaries
  → User can label shots via VideoAnnotator (jsx/html already built)
  → Labeled clips accumulate for V-JEPA 2 quarterly retrain
```

**Build Phases:**
- Phase A (Week 1): FastAPI + React, upload → process → results
- Phase B (Week 2): Court setup UI + player naming + WebSocket progress
- Phase C (Week 3): Annotated video playback, AI coach, PWA, share reports
