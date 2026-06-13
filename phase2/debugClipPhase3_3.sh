python3 -c "
import json
import numpy as np

tracks = json.load(open('../phase1/output/IMG_3525_tracks_players.json'))

# Check angular velocity between frames
ang_vels = []
for i in range(1, len(tracks['frames'])):
    curr = tracks['frames'][i]
    prev = tracks['frames'][i-1]
    
    for p in curr.get('players', []):
        role = p.get('role', '')
        if role == 'unknown': continue
        ja_curr = p.get('pose', {}).get('joint_angles', {})
        
        # Find same player in prev frame
        ja_prev = None
        for pp in prev.get('players', []):
            if pp.get('role') == role:
                ja_prev = pp.get('pose', {}).get('joint_angles', {})
                break
        
        if not ja_curr or not ja_prev: continue
        
        max_vel = 0
        for joint in ['left_wrist', 'right_wrist', 'left_elbow', 'right_elbow']:
            c = ja_curr.get(joint, 0)
            p2 = ja_prev.get(joint, 0)
            if c > 0 and p2 > 0:
                max_vel = max(max_vel, abs(c - p2))
        
        if max_vel > 0:
            ang_vels.append((role, max_vel))

near_vels = [v for r,v in ang_vels if r == 'near']
far_vels = [v for r,v in ang_vels if r == 'far']

print('Angular velocity (max across joints, deg/frame):')
print(f'  Near: min={min(near_vels):.1f}, max={max(near_vels):.1f}, mean={np.mean(near_vels):.1f}, median={np.median(near_vels):.1f}')
print(f'  Far:  min={min(far_vels):.1f}, max={max(far_vels):.1f}, mean={np.mean(far_vels):.1f}, median={np.median(far_vels):.1f}')
print()
for pct in [25, 50, 75, 90, 95]:
    n = np.percentile(near_vels, pct)
    f = np.percentile(far_vels, pct)
    print(f'  {pct}th pct: near={n:.1f}, far={f:.1f}')

print()
print(f'  Both < 5:  {sum(1 for n,f in zip(near_vels, far_vels) if n < 5 and f < 5)}')
print(f'  Both < 10: {sum(1 for n,f in zip(near_vels, far_vels) if n < 10 and f < 10)}')
print(f'  Both < 15: {sum(1 for n,f in zip(near_vels, far_vels) if n < 15 and f < 15)}')
print(f'  Both < 20: {sum(1 for n,f in zip(near_vels, far_vels) if n < 20 and f < 20)}')
"
