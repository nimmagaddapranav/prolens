python3 -c "
import json
d = json.load(open('output/IMG_3525_shots.json'))

# Only 2+ signal shots
good = [s for s in d['shots'] if sum(s['detection_signals'].values()) >= 2]
print(f'Shots with 2+ signals: {len(good)}')
print()
print(f'{\"Frame\":>6s} {\"Time\":>6s} {\"Player\":>6s} {\"Conf\":>5s} {\"Signals\":>12s} {\"Serve\":>5s}')
for s in good:
    sigs = '+'.join(k[:3] for k,v in s['detection_signals'].items() if v)
    print(f'{s[\"contact_frame\"]:6d} {s[\"contact_time_sec\"]:6.2f}s {s[\"player\"]:>6s} {s[\"confidence\"]:5.2f} {sigs:>12s} {str(s[\"is_serve\"]):>5s}')
"
