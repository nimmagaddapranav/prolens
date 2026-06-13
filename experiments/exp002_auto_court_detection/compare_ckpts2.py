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
        return None, None, None
    model = YOLO(ckpt)
    errs = []
    for img_name in val_imgs:
        if img_name not in pixel_annos: continue
        gt_points = pixel_annos[img_name]['pixel_points']
        r = model(f'dataset/images/val/{img_name}', verbose=False)[0]
        if not len(r.boxes): continue
        areas = (r.boxes.xyxy[:,2]-r.boxes.xyxy[:,0]) * (r.boxes.xyxy[:,3]-r.boxes.xyxy[:,1])
        kps = r.keypoints.xy[int(areas.argmax())].cpu().numpy()
        for i, pt in enumerate(schema_order):
            if pt not in gt_points: continue
            gx, gy = gt_points[pt]
            px, py = kps[i]
            if px == 0 and py == 0: continue
            errs.append(np.sqrt((gx-px)**2 + (gy-py)**2))
    if errs:
        return np.mean(errs), np.median(errs), sum(e < 15 for e in errs) / len(errs) * 100
    return None, None, None

ckpts = [
    ('v13/best',   'runs/court_kp_v13/weights/best.pt'),
    ('v13/ep80',   'runs/court_kp_v13/weights/epoch80.pt'),
    ('cont/best',  'runs/court_kp_continue/weights/best.pt'),
    ('cont/ep100', 'runs/court_kp_continue/weights/epoch100.pt'),
    ('cont/ep110', 'runs/court_kp_continue/weights/epoch110.pt'),
    ('cont/ep120', 'runs/court_kp_continue/weights/epoch120.pt'),
    ('cont/last',  'runs/court_kp_continue/weights/last.pt'),
]

print(f"{'Name':<15} {'Mean(px)':>10} {'Median':>8} {'<15px%':>8}")
print("-" * 45)
for name, ckpt in ckpts:
    mn, md, pct = eval_ckpt(ckpt)
    if mn:
        print(f"{name:<15} {mn:>10.1f} {md:>8.1f} {pct:>7.0f}%")
    else:
        print(f"{name:<15} {'N/A (missing)':>18}")
