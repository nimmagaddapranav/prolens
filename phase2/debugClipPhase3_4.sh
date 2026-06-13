cd ~/vjepa2/prolens/phase2

# Re-run Phase 2 with fixed signals
python run_rally_segmentation.py \
    --tracks ../phase1/output/IMG_3525_tracks_players.json \
    --court ../phase0/court_config.json \
    --video ../IMG_3525.mp4 \
    --break-thresh 0.20 \
    --min-break-conf 0.05 \
    --min-break 1.0 \
    --min-rally 1.0

# Quick check: are the signals firing now?
python3 -c "
import json
d = json.load(open('output/IMG_3525_energy.json'))
frames = d['frames']
osm = sum(1 for f in frames if f['one_still_one_moving'])
lav = sum(1 for f in frames if f['low_angular_vel'])
bu = sum(1 for f in frames if f['both_upright'])
print(f'one_still_one_moving: {osm}/{len(frames)} ({100*osm/len(frames):.1f}%)')
print(f'low_angular_vel:      {lav}/{len(frames)} ({100*lav/len(frames):.1f}%)')
print(f'both_upright:         {bu}/{len(frames)} ({100*bu/len(frames):.1f}%)')
"
