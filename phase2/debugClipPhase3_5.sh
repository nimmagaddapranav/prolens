python3 -c "
import json
import numpy as np

d = json.load(open('output/IMG_3525_energy.json'))
frames = d['frames']

# Check what actual values are stored for body angle dev
# We need to see the raw near/far body deviation values
# Check if they're in the energy JSON
sample = frames[100]
print('Keys:', list(sample.keys()))

# Load tracks directly to compute body deviation
tracks = json.load(open('../phase1/output/IMG_3525_tracks_players.json'))

UPRIGHT = {'torso_lean': 0.0, 'trunk_flexion': 170.0, 'shoulder_tilt': 90.0}

near_devs = []
far_devs = []
for f in tracks['frames']:
    nd, fd = None, None
    for p in f.get('players', []):
        role = p.get('role', '')
        ba = p.get('pose', {}).get('body_angles', {})
        if not ba: continue
        dev = sum(abs(ba.get(k, v) - v) for k, v in UPRIGHT.items())
        if role == 'near': nd = dev
        elif role == 'far': fd = dev
    if nd is not None: near_devs.append(nd)
    if fd is not None: far_devs.append(fd)

print(f'Body deviation (sum of 3 angle diffs from upright):')
print(f'  Near: min={min(near_devs):.1f}, mean={np.mean(near_devs):.1f}, median={np.median(near_devs):.1f}, p75={np.percentile(near_devs,75):.1f}, p90={np.percentile(near_devs,90):.1f}')
print(f'  Far:  min={min(far_devs):.1f}, mean={np.mean(far_devs):.1f}, median={np.median(far_devs):.1f}, p75={np.percentile(far_devs,75):.1f}, p90={np.percentile(far_devs,90):.1f}')

print()
for thresh in [20, 30, 40, 50, 60, 80]:
    both = sum(1 for n,f in zip(near_devs, far_devs) if n < thresh and f < thresh)
    print(f'  Both < {thresh}: {both} frames ({100*both/len(near_devs):.1f}%)')
"
