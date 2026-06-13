python video_preprocessor.py \
    --video ../IMG_3525.mp4 \
    --court ../phase0/court_config.json \
    --tracks ../phase1/output/IMG_3525_tracks_players.json \
    --output-dir preprocessed/




WHO USES WHAT:

Raw video (IMG_3525.mp4):
  Phase 0 ✓  (court detection — needs full frame)
  Phase 1 ✓  (tracking — homography calibrated to raw frame)
  Phase 2 ✓  (rallies — coordinates match Phase 1)
  Phase 3 ✓  (shots — coordinates match Phase 1 + 2)

Court crop (IMG_3525_court.mp4):
  VideoAnnotator ✓  (humans see clean video)
  V-JEPA 2       ✓  (placement + court_side learning)

Player crops (IMG_3525_near.mp4, IMG_3525_far.mp4):
  V-JEPA 2       ✓  (shot_type + technique learning)
