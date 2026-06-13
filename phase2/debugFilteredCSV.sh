python3 -c "
import csv, json, numpy as np
from pathlib import Path

# Load court config for X-bounds
cc = json.load(open('../phase0/court_config.json'))
H = np.array(cc['homography_court_to_pixel'], dtype=np.float64)
w, l = cc['court_dimensions']['width_doubles'], cc['court_dimensions']['length']

# Court polygon
corners = np.array([[0,0],[w,0],[w,l],[0,l]], dtype=np.float64)
pts_h = np.column_stack([corners, np.ones(4)])
proj = (H @ pts_h.T).T
poly = (proj[:,:2] / proj[:,2:3]).astype(np.float32)

# Sidelines: near-left→far-left, near-right→far-right
left = (poly[0], poly[3])
right = (poly[1], poly[2])

def interp_x(line, y):
    y1, y2 = line[0][1], line[1][1]
    x1, x2 = line[0][0], line[1][0]
    if abs(y2-y1) < 1e-6: return (x1+x2)/2
    t = max(0, min(1, (y-y1)/(y2-y1)))
    return x1 + t*(x2-x1)

# Filter
with open('output/IMG_3525_shuttle.csv') as f_in, \
     open('output/IMG_3525_shuttle_filtered.csv', 'w') as f_out:
    f_out.write('Frame,Visibility,X,Y\n')
    reader = csv.DictReader(f_in)
    kept, rejected = 0, 0
    for row in reader:
        fi = int(row['Frame'])
        vis = int(row['Visibility'])
        x, y = float(row['X']), float(row['Y'])
        if vis == 1:
            xl = interp_x(left, y)
            xr = interp_x(right, y)
            if xl > xr: xl, xr = xr, xl
            margin = (xr - xl) * 0.15
            if (xl - margin) <= x <= (xr + margin):
                f_out.write(f'{fi},1,{x:.1f},{y:.1f}\n')
                kept += 1
            else:
                f_out.write(f'{fi},0,0,0\n')
                rejected += 1
        else:
            f_out.write(f'{fi},0,0,0\n')

print(f'Filtered: {kept} kept, {rejected} rejected (adjacent court)')
"
