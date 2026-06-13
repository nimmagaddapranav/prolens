python3 -c "
import json
import numpy as np

d = json.load(open('output/IMG_3525_energy.json'))
frames = d['frames']

print(f'Total frames: {len(frames)}')

# Distribution of state_score
scores = [f['state_score'] for f in frames]
break_conf = [f['break_conf'] for f in frames]
rally_conf = [f['rally_conf'] for f in frames]

print(f'state_score: min={min(scores):.3f}, max={max(scores):.3f}, mean={np.mean(scores):.3f}')
print(f'break_conf:  min={min(break_conf):.3f}, max={max(break_conf):.3f}, mean={np.mean(break_conf):.3f}')
print(f'rally_conf:  min={min(rally_conf):.3f}, max={max(rally_conf):.3f}, mean={np.mean(rally_conf):.3f}')

# How many frames are below break threshold
for thresh in [-0.2, -0.1, -0.05, 0.0, 0.05]:
    below = sum(1 for s in scores if s < thresh)
    print(f'  state_score < {thresh:+.2f}: {below} frames ({100*below/len(frames):.1f}%)')

print()
# Show state_score over time (sample every 50 frames)
print('Timeline (every 50 frames):')
for i in range(0, len(frames), 50):
    f = frames[i]
    print(f'  t={f[\"t\"]:6.1f}s  state={f[\"state_score\"]:+.3f}  break={f[\"break_conf\"]:.3f}  rally={f[\"rally_conf\"]:.3f}  base={f[\"both_at_base\"]}')
"
