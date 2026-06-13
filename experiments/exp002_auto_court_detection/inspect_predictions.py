import os, cv2, numpy as np
os.environ["WANDB_MODE"] = "disabled"
from ultralytics import YOLO

POINT_ORDER = [
    "near_left", "near_right", "near_center",
    "far_left", "far_right", "far_center",
    "net_pole_left", "net_pole_right",
    "long_near_left", "long_near_right", "long_near_center",
    "long_near_singles_l", "long_near_singles_r",
    "short_near_left", "short_near_right", "short_near_center",
    "short_near_singles_l", "short_near_singles_r",
    "short_far_left", "short_far_right", "short_far_center",
    "short_far_singles_l", "short_far_singles_r",
    "long_far_left", "long_far_right", "long_far_center",
    "long_far_singles_l", "long_far_singles_r",
    "near_singles_l", "near_singles_r",
    "far_singles_l", "far_singles_r",
]

cap = cv2.VideoCapture('/home/ubuntu/vjepa2/prolens/IMG_3525.mp4')
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS)
indices = np.linspace(int(2*fps), total-1, 30, dtype=int)
frames = []
for idx in indices:
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ret, f = cap.read()
    if ret: frames.append(f)
cap.release()
frame = np.median(np.stack(frames), axis=0).astype(np.uint8)
cv2.imwrite('output/median_frame.jpg', frame)
print(f"Frame: {frame.shape[1]}x{frame.shape[0]}, saved to output/median_frame.jpg")

model = YOLO('runs/court_kp_continue/weights/last.pt')
r = model(frame, verbose=False)[0]
print(f"Detections: {len(r.boxes)}  Box conf: {r.boxes.conf[0]:.3f}")

kp_data = r.keypoints.data.cpu().numpy()[0]
print("\nAll 32 keypoints (x, y, conf):")
for i, name in enumerate(POINT_ORDER):
    x, y, c = kp_data[i]
    marker = " ✓" if c > 0.3 else ("  ~" if c > 0.1 else "   ")
    print(f"  {i:2d} {name:<25} ({x:6.0f}, {y:5.0f})  conf={c:.3f}{marker}")

# Visualize all predictions (regardless of conf) on frame
vis = frame.copy()
for i, name in enumerate(POINT_ORDER):
    x, y, c = kp_data[i]
    if x > 0 and y > 0:
        color = (0,255,0) if c > 0.3 else ((0,165,255) if c > 0.1 else (0,0,255))
        cv2.circle(vis, (int(x), int(y)), 8, color, -1)
        cv2.putText(vis, f"{i}:{c:.2f}", (int(x)+5, int(y)-5), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255,255,255), 1)
cv2.imwrite('output/predictions_all.jpg', vis)
print("\nSaved visualization to output/predictions_all.jpg")
print("Green=conf>0.3  Orange=conf>0.1  Red=conf<0.1")
