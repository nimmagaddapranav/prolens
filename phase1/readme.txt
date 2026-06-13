cd ~/vjepa2/prolens/phase1

# Step 1: Validate
python validate.py --video ../IMG_3525.mp4 --court ../phase0/court_config.json --n 5

# Step 2: Full run (players + pose + shuttle)
python run_tracking.py --video ../IMG_3525.mp4 --court ../phase0/court_config.json --compact

# Step 3: PlayerSelector UI → export player_config.json
# Step 4: Filter
python player_filter.py --config player_config.json --tracks output/IMG_3525_tracks.json

# Step 5: Dashboard
#python run_dashboard.py --video ../IMG_3525.mp4 --court ../phase0/court_config.json --player-config player_config.json
python run_dashboard.py --video ../IMG_3525.mp4 \
    --tracks output/IMG_3525_tracks_players.json \
    --court ../phase0/court_config.json



#####
python court_skeleton_video.py --video ../IMG_3525.mp4 --tracks output/IMG_3525_tracks_players.json --court ../phase0/court_config.json
Outputs: output/IMG_3525_court_skeleton.mp4



