python3 -c "
import json, cv2, numpy as np

cc = json.load(open('../phase0/court_config.json'))
H = np.array(cc['homography_pixel_to_court'], dtype=np.float64)
court_l = cc['court_dimensions']['length']  # 13.4m

cap = cv2.VideoCapture('../IMG_3525.mp4')
ret, frame = cap.read()
cap.release()

# Manually check: what court_y does the bystander's feet project to?
# Look at your screenshot — estimate the bystander's foot pixel position
# Try a few points near the far baseline area

test_points = [
    (400, 520, 'far baseline area left'),
    (500, 510, 'far baseline area center'),
    (600, 505, 'far baseline area right'),
    (400, 490, 'behind baseline left'),
    (500, 480, 'behind baseline center'),
]

print(f'Court length: {court_l}m')
print(f'Far baseline at: {court_l}m')
print(f'Filter threshold: {court_l + 0.3}m')
print()
for px, py, label in test_points:
    pt = H @ np.array([px, py, 1.0])
    court = pt[:2] / pt[2]
    status = 'PASS' if court[1] <= court_l + 0.3 else 'REJECT'
    print(f'  px=({px},{py}) → court=({court[0]:.1f}, {court[1]:.1f})m → {status}  [{label}]')
"
