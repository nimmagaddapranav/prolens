## Session Update — March 20, 2026 (Final)

### exp002 Auto Court Detection — PARKED

**Final status:** Model achieves 0.995 mAP on broadcast views but FAILS on multi-court end-view footage. On IMG_3525, the detected keypoints landed on the ADJACENT court, not the target court. The overlay was completely off — green lines on the wrong court.

**What's preserved (all in experiments/exp002_auto_court_detection/):**
- Trained model: runs/court_kp_v2_merged/weights/best.pt (22 keypoints, 1171 images)
- auto_court_detect.py with mirror post-processing
- Court keypoint annotator HTML tool (32 points, Phase 0 style)
- 51 annotated end-view screenshots + Roboflow dataset (1120 broadcast)
- setup_dataset.py, train_court_keypoints.py

**Revisit after:** Collecting 100+ end-view manual annotations from natural user usage. Every manual Phase 0 annotation = free training data for future auto-detect.

**Manual Phase 0 remains the default.** Unchanged, reliable, 2 minutes per video.

### Next Steps (for next chat session)
1. **Batch pipeline** — process 10+ videos: manual court annotation (2min each) + automatic Phase 1→5
2. **prolens.ai webapp** — FastAPI + React PWA prototype on EC2, domain owned by user
3. **Player identity system** — naming, visual signature, court switch handling
