# How many players in the filtered JSON?
python3 -c "
import json
d = json.load(open('output/IMG_3525_tracks_players.json'))
roles = {}
for f in d['frames']:
    for p in f['players']:
        r = p['role']
        roles[r] = roles.get(r, 0) + 1
print('Frames per role:', roles)
print('Total frames:', len(d['frames']))
print('Filter metadata:', d['metadata'].get('player_filter', 'none'))
"
