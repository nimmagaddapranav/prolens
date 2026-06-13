"""Compare reprojection error across multiple checkpoints."""
import os
os.environ["WANDB_MODE"] = "disabled"

from ultralytics import YOLO
import json, numpy as np

schema_order = ['near_left','near_right','near_center','far_left','far_right','far_center',
                'net_pole_left','net_pole_right','long_near_left','long_near_right','long_near_center',
                'long_near_singles_l','long_near_singles_r','short_near_left','short_near_right',
                'short_near_center','short_near_singles_l','short_near_singles_r',
                'short_far_left','short_far_right','short_far_center','short_far_singles_l',
                'short_far_singles_r','long_far_left','long_far_right','long_far_center',
                'long_far_singles_l','long_far_singles_r','near_singles_l','near_singles_r',
                'far_singles_l','far_singles_r']

with open('dataset/pixel_annotations.json') as f:
    pixel_annos = json.load(f)
val_imgs = sorted(os.listdir('dataset/images/val/'))

def eval_ckpt(ckpt):
    if not os.path.exists(ckpt):
        return None, None, None, 0
    model = YOLO(ckpt)
    all_errors, predicted = [], 0
    for img_name in val_imgs:
        img_path = f'dataset/images/val/{img_name}'
        if img_name not in pixel_annos: continue
        gt_points = pixel_annos[img_name]['pixel_points']
        results = model(img_path, verbose=False)
        r = results[0]
        if len(r.boxes) == 0: continue
        areas = (r.boxes.xyxy[:,2]-r.boxes.xyxy[:,0])*(r.boxes.xyxy[:,3]-r.boxes.xyxy[:,1])
        best = int(areas.argmax())
        kps = r.keypoints.xy[best].cpu().numpy()
        for idx, pt_id in enumerate(schema_order):
            if pt_id not in gt_points: continue
            gx, gy = gt_points[pt_id]
            px, py = kps[idx]
            if px == 0 and py == 0: continue
            predicted += 1
            all_errors.append(np.sqrt((gx-px)**2+(gy-py)**2))
    if all_errors:
        return np.mean(all_errors), np.median(all_errors), sum(e<15 for e in all_errors)/len(all_errors)*100, predicted
    return None, None, None, 0

checkpoints = [
    'runs/court_kp_v13/weights/best.pt',
    'runs/court_kp_continue/weights/best.pt',
    'runs/court_kp_continue/epoch100.pt',
    'runs/court_kp_continue/epoch110.pt',
    'runs/court_kp_continue/epoch120.pt',
]

print(f"{'Checkpoint':<40} {'Mean(px)':>10} {'Median':>8} {'<15px%':>8} {'#kps':>6}")
print("-" * 75)
for ckpt in checkpoints:
    mn, md, pct, n = eval_ckpt(ckpt)
    name = '/'.join(ckpt.split('/')[-2:])
    if mn:
        print(f"{name:<40} {mn:>10.1f} {md:>8.1f} {pct:>7.0f}% {n:>6}")
    else:
        print(f"{name:<40} {'N/A':>10}")
