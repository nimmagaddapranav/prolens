python3 -c "
import json
import numpy as np

d = json.load(open('output/IMG_3525_energy.json'))
frames = d['frames']

# We need the raw values — check what's in the full energy data
# Load from motion_energy directly
tracks = json.load(open('../phase1/output/IMG_3525_tracks_players.json'))

near_ang_vels = []
far_ang_vels = []
near_body_angles = []
far_body_angles = []

for f in tracks['frames']:
    for p in f.get('players', []):
        role = p.get('role', '')
        pose = p.get('pose', {})
        if not pose.get('valid'):
            continue
        ba = pose.get('body_angles', {})
        ja = pose.get('joint_angles', {})
        
        torso = abs(ba.get('torso_lean', 0))
        
        if role == 'near':
            near_body_angles.append(torso)
        elif role == 'far':
            far_body_angles.append(torso)

print('Body angle (torso_lean) stats:')
print(f'  Near: min={min(near_body_angles):.1f}, max={max(near_body_angles):.1f}, mean={np.mean(near_body_angles):.1f}, median={np.median(near_body_angles):.1f}')
print(f'  Far:  min={min(far_body_angles):.1f}, max={max(far_body_angles):.1f}, mean={np.mean(far_body_angles):.1f}, median={np.median(far_body_angles):.1f}')
print()

# Percentiles
for pct in [25, 50, 75, 90]:
    n = np.percentile(near_body_angles, pct)
    f = np.percentile(far_body_angles, pct)
    print(f'  {pct}th percentile: near={n:.1f}°, far={f:.1f}°')

print()
print(f'  Both < 10°: {sum(1 for n,f in zip(near_body_angles, far_body_angles) if n < 10 and f < 10)} frames')
print(f'  Both < 15°: {sum(1 for n,f in zip(near_body_angles, far_body_angles) if n < 15 and f < 15)} frames')
print(f'  Both < 20°: {sum(1 for n,f in zip(near_body_angles, far_body_angles) if n < 20 and f < 20)} frames')
print(f'  Both < 25°: {sum(1 for n,f in zip(near_body_angles, far_body_angles) if n < 25 and f < 25)} frames')
print(f'  Both < 30°: {sum(1 for n,f in zip(near_body_angles, far_body_angles) if n < 30 and f < 30)} frames')
"
