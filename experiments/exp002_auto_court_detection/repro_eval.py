"""Compute per-keypoint reprojection error on val set vs GT pixel annotations."""
from ultralytics import YOLO
import json, numpy as np, os, cv2

model = YOLO('runs/court_kp_v13/weights/best.pt')

with open('dataset/pixel_annotations.json') as f:
    pixel_annos = json.load(f)

schema_order = ['near_left','near_right','near_center','far_left','far_right','far_center',
                'net_pole_left','net_pole_right','long_near_left','long_near_right','long_near_center',
                'long_near_singles_l','long_near_singles_r','short_near_left','short_near_right',
                'short_near_center','short_near_singles_l','short_near_singles_r',
                'short_far_left','short_far_right','short_far_center','short_far_singles_l',
                'short_far_singles_r','long_far_left','long_far_right','long_far_center',
                'long_far_singles_l','long_far_singles_r','near_singles_l','near_singles_r',
                'far_singles_l','far_singles_r']

val_imgs = sorted(os.listdir('dataset/images/val/'))
print(f'Evaluating {len(val_imgs)} val images')

all_errors = []
for img_name in val_imgs:
    img_path = f'dataset/images/val/{img_name}'
    if img_name not in pixel_annos:
        print(f'  {img_name}: no GT')
        continue
    anno = pixel_annos[img_name]
    gt_points = anno['pixel_points']
    orig_w, orig_h = anno['image_size']

    img = cv2.imread(img_path)
    pred_h, pred_w = img.shape[:2]
    scale_x = pred_w / orig_w
    scale_y = pred_h / orig_h

    results = model(img_path, verbose=False)
    r = results[0]
    if len(r.boxes) == 0:
        print(f'  {img_name}: NO DETECTION')
        continue

    areas = (r.boxes.xyxy[:, 2]-r.boxes.xyxy[:, 0]) * (r.boxes.xyxy[:, 3]-r.boxes.xyxy[:, 1])
    best = int(areas.argmax())
    kps = r.keypoints.xy[best].cpu().numpy()

    img_errors = []
    for idx, pt_id in enumerate(schema_order):
        if pt_id not in gt_points:
            continue
        gx, gy = gt_points[pt_id]
        gx_s, gy_s = gx * scale_x, gy * scale_y
        px, py = kps[idx]
        if px == 0 and py == 0:
            continue
        err = np.sqrt((gx_s - px)**2 + (gy_s - py)**2)
        img_errors.append(err)
        all_errors.append(err)

    m = np.mean(img_errors) if img_errors else float('nan')
    print(f'  {img_name}: mean={m:.1f}px  ({len(img_errors)} visible kps predicted)')

print()
if all_errors:
    print(f'Overall: mean={np.mean(all_errors):.1f}px  median={np.median(all_errors):.1f}px  n={len(all_errors)}')
    pct = sum(e < 15 for e in all_errors) / len(all_errors) * 100
    print(f'< 15px: {pct:.0f}%  |  PASS (mean < 15px): {np.mean(all_errors) < 15}')
else:
    print('No errors computed — check GT/prediction alignment.')
