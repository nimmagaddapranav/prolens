python3 -c "
import json
d = json.load(open('output/IMG_3525_shots.json'))
shots = d['shots']

print(f'Total: {len(shots)}')
print()

# By signal combination
from collections import Counter
sig_combos = Counter()
for s in shots:
    combo = '+'.join(k[:3] for k,v in s['detection_signals'].items() if v)
    sig_combos[combo] += 1
print('Signal combinations:')
for combo, count in sig_combos.most_common():
    print(f'  {combo}: {count}')

print()

# Shot gap analysis
print('Shot gaps (frames between consecutive shots):')
for ri in sorted(set(s['rally_idx'] for s in shots)):
    rally_shots = sorted([s for s in shots if s['rally_idx'] == ri], key=lambda x: x['contact_frame'])
    gaps = []
    for i in range(1, len(rally_shots)):
        gap = rally_shots[i]['contact_frame'] - rally_shots[i-1]['contact_frame']
        gaps.append(gap)
    if gaps:
        print(f'  Rally {ri}: {len(rally_shots)} shots, gaps: min={min(gaps)}, max={max(gaps)}, median={sorted(gaps)[len(gaps)//2]}')

print()

# Serves
serves = [s for s in shots if s['is_serve']]
print(f'Serves: {len(serves)}')
for s in serves:
    print(f'  Rally {s[\"rally_idx\"]}: frame {s[\"contact_frame\"]} ({s[\"contact_time_sec\"]}s) by {s[\"player\"]}')
"
