import os, json, numpy as np, cv2
os.environ["WANDB_MODE"] = "disabled"
from ultralytics import YOLO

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

model = YOLO('runs/court_kp_continue/weights/last.pt')

all_errs = []
for img_name in sorted(os.listdir('dataset/images/val/')):
    if img_name not in pixel_annos: continue
    gt_points = pixel_annos[img_name]['pixel_points']
    r = model(f'dataset/images/val/{img_name}', verbose=False)[0]
    if not len(r.boxes): continue
    areas = (r.boxes.xyxy[:,2]-r.boxes.xyxy[:,0])*(r.boxes.xyxy[:,3]-r.boxes.xyxy[:,1])
    kps = r.keypoints.xy[int(areas.argmax())].cpu().numpy()
    for i, pt in enumerate(schema_order):
        if pt not in gt_points: continue
        gx, gy = gt_points[pt]
        px, py = kps[i]
        if px == 0 and py == 0: continue
        err = np.sqrt((gx-px)**2 + (gy-py)**2)
        all_errs.append((err, pt, img_name, (gx,gy), (px,py)))

all_errs.sort()
errs = [e[0] for e in all_errs]

print("Error percentiles:")
for p in [10, 25, 50, 75, 90, 95, 99]:
    print(f"  p{p:3d}: {np.percentile(errs, p):.1f}px")
print(f"  mean: {np.mean(errs):.1f}px  n={len(errs)}")
print()
print("Best 10 predictions (err, point, image, GT, pred):")
for e, pt, img, gt, pred in all_errs[:10]:
    print(f"  {e:6.1f}px  {pt:<22}  {img}  GT={gt}  pred=({pred[0]:.0f},{pred[1]:.0f})")
print()
print("Worst 10 predictions:")
for e, pt, img, gt, pred in all_errs[-10:]:
    print(f"  {e:6.1f}px  {pt:<22}  {img}  GT={gt}  pred=({pred[0]:.0f},{pred[1]:.0f})")

# Per-keypoint average error
from collections import defaultdict
pt_errs = defaultdict(list)
for e, pt, img, gt, pred in all_errs:
    pt_errs[pt].append(e)
print("\nPer-keypoint mean errors (best to worst):")
pt_summary = [(np.mean(v), k, len(v)) for k, v in pt_errs.items()]
pt_summary.sort()
for mn, pt, cnt in pt_summary:
    print(f"  {mn:6.1f}px  {pt:<25}  ({cnt} samples)")
