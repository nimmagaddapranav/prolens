python3 -c "
import json, numpy as np

cc = json.load(open('../phase0/court_config.json'))
H_c2p = np.array(cc['homography_court_to_pixel'], dtype=np.float64)
dims = cc['court_dimensions']
w, l = dims['width_doubles'], dims['length']

# Court corners in pixels
for name, cx, cy in [('near-left',0,0), ('near-right',w,0), 
                       ('far-left',0,l), ('far-right',w,l)]:
    pt = H_c2p @ np.array([cx, cy, 1.0])
    px = pt[:2] / pt[2]
    print(f'{name}: court=({cx},{cy}) → pixel=({px[0]:.0f}, {px[1]:.0f})')

# Expanded polygon
corners = np.array([[0,0],[w,0],[w,l],[0,l]], dtype=np.float64)
pts_h = np.column_stack([corners, np.ones(4)])
proj = (H_c2p @ pts_h.T).T
court_poly = (proj[:,:2] / proj[:,2:3]).astype(np.float32)
centroid = court_poly.mean(axis=0)
expanded = centroid + 1.15 * (court_poly - centroid)
print()
print('Court polygon (px):', court_poly.astype(int).tolist())
print('Expanded polygon (px):', expanded.astype(int).tolist())
print()
print('Far edge y range: court=', court_poly[2:4,1].tolist(), '→ expanded=', expanded[2:4,1].tolist())
"
