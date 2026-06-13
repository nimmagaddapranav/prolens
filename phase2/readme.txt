Phase 2 rally segmentation
    → runs TrackNetV3
    → saves output/IMG_3525_shuttle.csv     ← NEW
    → uses shuttle data for rally detection
    → generates shuttle trail video

Court skeleton video
    → reads the saved CSV (no re-run needed)




# ═══ FULL PIPELINE (with shuttle) ═══
python run_rally_segmentation.py \
    --tracks ../phase1/output/IMG_3525_tracks_players.json \
    --court ../phase0/court_config.json \
    --video ../IMG_3525.mp4 \
    --break-thresh 0.20 \
    --min-break-conf 0.05 \
    --min-break 1.0 \
    --min-rally 1.0

# ═══ COURT SKELETON VIDEO (uses shuttle CSV from above) ═══
python court_skeleton_video.py --video ../IMG_3525.mp4 \
    --tracks ../phase1/output/IMG_3525_tracks_players.json \
    --court ../phase0/court_config.json \
    --shuttle output/IMG_3525_shuttle.csv



Without shuttle (faster, skip TrackNetV3):
python run_rally_segmentation.py \
    --tracks ../phase1/output/IMG_3525_tracks_players.json \
    --court ../phase0/court_config.json \
    --video ../IMG_3525.mp4 \
    --no-shuttle \
    --break-thresh 0.20 \
    --min-break-conf 0.05 \
    --min-break 1.0 \
    --min-rally 1.0


Phase 2 outputs (all in output/):
FileContentIMG_3525_rallies.jsonRally/break segments with timestamps, server, durationIMG_3525_energy.jsonPer-frame dual-channel scoresIMG_3525_energy_plot.png5-panel timeline visualizationIMG_3525_rallies_overlay.mp4Video with RALLY/BREAK banner + energy barIMG_3525_shuttle_trail.mp4Original video + shuttle trail overlayIMG_3525_shuttle.csvRaw TrackNetV3 CSV (reusable)IMG_3525_court_skeleton.mp4Black bg + court lines + skeletons + shuttle trail



Final set of Instructions to run are below:
cd ~/vjepa2/prolens/phase2

# ═══ ONE-TIME SETUP (skip if already done) ═══
pip install pycocotools parse --break-system-packages
bash setup_tracknet.sh

# ═══ STEP 1: Full rally segmentation pipeline (with shuttle) ═══
python run_rally_segmentation.py \
    --tracks ../phase1/output/IMG_3525_tracks_players.json \
    --court ../phase0/court_config.json \
    --video ../IMG_3525.mp4 \
    --break-thresh 0.20 \
    --min-break-conf 0.05 \
    --min-break 1.0 \
    --min-rally 1.0

# ═══ STEP 2: Court skeleton video (with filtered shuttle) ═══
python court_skeleton_video.py --video ../IMG_3525.mp4 \
    --tracks ../phase1/output/IMG_3525_tracks_players.json \
    --court ../phase0/court_config.json \
    --shuttle output/IMG_3525_shuttle_filtered.csv

# ═══ OUTPUTS (all in output/) ═══
# Rally detection:
#   IMG_3525_rallies.json           — rally/break segments
#   IMG_3525_energy.json            — per-frame dual-channel scores
#   IMG_3525_energy_plot.png        — 5-panel timeline
#   IMG_3525_rallies_overlay.mp4    — video with RALLY/BREAK banner
#
# Shuttle:
#   IMG_3525_shuttle.csv            — raw TrackNetV3 CSV (all courts)
#   IMG_3525_shuttle_filtered.csv   — filtered (our court only)
#   IMG_3525_shuttle_trail.mp4      — original video + shuttle trail
#
# Court skeleton:
#   IMG_3525_court_skeleton.mp4     — black bg + court + skeletons + shuttle



Without shuttle (faster, skips TrackNetV3):
bashpython run_rally_segmentation.py \
    --tracks ../phase1/output/IMG_3525_tracks_players.json \
    --court ../phase0/court_config.json \
    --video ../IMG_3525.mp4 \
    --no-shuttle \
    --break-thresh 0.20 \
    --min-break-conf 0.05 \
    --min-break 1.0 \
    --min-rally 1.0






------------------------------------------------------------------------------------------
Leg stretch, exactly. It's the angle between the two legs measured at the hips:
Standing upright (legs together):     Deep lunge:

        O                                O
        |                               /|
        |         leg_spread ≈ 15°     / |    leg_spread ≈ 100°
        |                             /  |
       / \                           /   |
      /   \                         /    |
     |     |                       /      \
The raw value is leg_spread in degrees (angle between left hip→knee line and right hip→knee line). The display normalizes it to 0–1:
pythonleg_norm = (leg_spread - 20) / 100

leg_spread = 20° or less  → Leg Stretch: 0.00  (standing, legs together)
leg_spread = 70°          → Leg Stretch: 0.50  (moderate lunge)
leg_spread = 120°+        → Leg Stretch: 1.00  (full split/deep lunge)
So yes, 0 = standing upright with legs together, 1 = maximum stretch like a deep lunge or split.


