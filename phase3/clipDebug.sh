# How many shots per rally?
python3 -c "
import json
d = json.load(open('output/IMG_3525_shots.json'))
shots = d['shots']
print(f'Total shots: {len(shots)}')

# By rally
from collections import Counter
rally_counts = Counter(s['rally_idx'] for s in shots)
for ri, count in sorted(rally_counts.items()):
    print(f'  Rally {ri}: {count} shots')

# By confidence
high = sum(1 for s in shots if s['confidence'] >= 0.9)
med = sum(1 for s in shots if 0.6 <= s['confidence'] < 0.9)
low = sum(1 for s in shots if s['confidence'] < 0.6)
print(f'\nConfidence: {high} high, {med} medium, {low} low')

# By signal count
for n_sig in [3, 2, 1]:
    count = sum(1 for s in shots if sum(s['detection_signals'].values()) == n_sig)
    print(f'  {n_sig} signals: {count} shots')
"
