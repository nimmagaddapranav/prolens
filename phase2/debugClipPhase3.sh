cd ~/vjepa2/prolens/phase2

python3 -c "
import json
d = json.load(open('output/IMG_3525_energy.json'))
frames = d['frames']

# Check if new signals exist in the JSON
sample = frames[0]
print('Available keys:', list(sample.keys()))
print()

# Check new signal stats
if 'one_still_one_moving' in sample:
    osm = sum(1 for f in frames if f['one_still_one_moving'])
    lav = sum(1 for f in frames if f['low_angular_vel'])
    bu = sum(1 for f in frames if f['both_upright'])
    print(f'one_still_one_moving: {osm}/{len(frames)} ({100*osm/len(frames):.1f}%)')
    print(f'low_angular_vel:      {lav}/{len(frames)} ({100*lav/len(frames):.1f}%)')
    print(f'both_upright:         {bu}/{len(frames)} ({100*bu/len(frames):.1f}%)')
else:
    print('NEW SIGNALS NOT PRESENT — motion_energy.py was not updated!')
    print('Need to re-run Phase 2 with updated motion_energy.py')
"
