python3 -c "
import json
import numpy as np

d = json.load(open('output/IMG_3525_energy.json'))
frames = d['frames']

# Show detailed timeline around the missed breaks
print('Detailed timeline (every 10 frames):')
print(f'{\"t\":>6s} {\"state\":>7s} {\"break\":>7s} {\"rally\":>7s} {\"base\":>5s} {\"fdiff\":>6s}')
for f in frames:
    if f['t'] % 0.33 < 0.04:  # ~every 10 frames
        print(f'{f[\"t\"]:6.1f} {f[\"state_score\"]:+7.3f} {f[\"break_conf\"]:7.3f} {f[\"rally_conf\"]:7.3f} {str(f[\"both_at_base\"]):>5s} {f[\"frame_diff\"]:6.3f}')
"
