python3 -c "
import json
d = json.load(open('../phase2/output/IMG_3525_rallies.json'))
print('Top-level keys:', list(d.keys()))
print()
for r in d['rallies']:
    print(f'Rally {r[\"rally_idx\"]}: {r[\"start_sec\"]:.1f}s - {r[\"end_sec\"]:.1f}s ({r[\"duration_sec\"]:.1f}s)')
"

grep "start_time\|end_time\|start_frame\|end_frame" ~/vjepa2/prolens/phase3/shot_detector.py | head -10
