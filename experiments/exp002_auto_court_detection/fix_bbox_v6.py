#!/usr/bin/env python3
"""
fix_bbox_v6.py — Recompute YOLO bounding boxes using homography-projected court corners.

For each image:
1. Take pixel_points + court_points_meters
2. Compute homography (court_meters → pixel)
3. Project 4 court corners: (0,0), (6.1,0), (6.1,13.4), (0,13.4)
4. Clip to image dimensions
5. Compute new YOLO bbox from clipped corners
6. Rewrite yolo_labels with corrected bbox (keypoints unchanged)

Saves: court_keypoint_dataset_v6.json
"""

import json
import numpy as np
import cv2
from pathlib import Path

INPUT_JSON  = Path(__file__).parent / "raw_data/court_keypoint_dataset_32pt.json"
OUTPUT_JSON = Path(__file__).parent / "raw_data/court_keypoint_dataset_v6.json"

# Full court corners in meters (x, y)
COURT_CORNERS_M = np.array([
    [0.0,  0.0],
    [6.1,  0.0],
    [6.1, 13.4],
    [0.0, 13.4],
], dtype=np.float32)


def compute_homography_court_to_pixel(pixel_points: dict, court_points: dict):
    """Build src/dst arrays from matching dicts and compute homography."""
    keys = list(pixel_points.keys())
    src, dst = [], []
    for k in keys:
        if k in court_points:
            px = pixel_points[k]
            cm = court_points[k]
            src.append([float(cm[0]), float(cm[1])])   # court meters
            dst.append([float(px[0]), float(px[1])])   # pixel
    src = np.array(src, dtype=np.float32)
    dst = np.array(dst, dtype=np.float32)
    if len(src) < 4:
        return None, len(src)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    return H, len(src)


def project_corners(H, img_w, img_h):
    """Project court corners through H, clip to image, return pixel coords."""
    corners_h = np.concatenate([COURT_CORNERS_M, np.ones((4, 1), dtype=np.float32)], axis=1)  # (4,3)
    proj = (H @ corners_h.T).T          # (4,3)
    proj = proj[:, :2] / proj[:, 2:3]   # dehomogenize

    # Clip to image
    proj[:, 0] = np.clip(proj[:, 0], 0, img_w - 1)
    proj[:, 1] = np.clip(proj[:, 1], 0, img_h - 1)
    return proj  # (4,2) pixel coords


def corners_to_yolo_bbox(corners_px, img_w, img_h):
    """Convert pixel corner bbox to YOLO normalized (cx, cy, w, h)."""
    x1, y1 = corners_px[:, 0].min(), corners_px[:, 1].min()
    x2, y2 = corners_px[:, 0].max(), corners_px[:, 1].max()

    cx = (x1 + x2) / 2 / img_w
    cy = (y1 + y2) / 2 / img_h
    bw = (x2 - x1) / img_w
    bh = (y2 - y1) / img_h
    return cx, cy, bw, bh


def rewrite_label(old_label: str, new_cx, new_cy, new_bw, new_bh) -> str:
    """Replace bbox fields (positions 1-4) in YOLO label string, keep rest."""
    parts = old_label.strip().split()
    parts[1] = f"{new_cx:.6f}"
    parts[2] = f"{new_cy:.6f}"
    parts[3] = f"{new_bw:.6f}"
    parts[4] = f"{new_bh:.6f}"
    return " ".join(parts)


def main():
    with open(INPUT_JSON) as f:
        data = json.load(f)

    pixel_annos  = data["pixel_annotations"]
    yolo_labels  = data["yolo_labels"]
    new_labels   = {}

    skipped, updated, failed = [], [], []

    for img_name, pa in pixel_annos.items():
        if img_name not in yolo_labels:
            skipped.append((img_name, "no yolo_label"))
            continue

        img_w, img_h = pa["image_size"]
        pixel_pts    = pa["pixel_points"]
        court_pts    = pa["court_points_meters"]

        H, n_pts = compute_homography_court_to_pixel(pixel_pts, court_pts)
        if H is None:
            skipped.append((img_name, f"only {n_pts} pts, need ≥4"))
            new_labels[img_name] = yolo_labels[img_name]
            continue

        try:
            corners_px = project_corners(H, img_w, img_h)
            cx, cy, bw, bh = corners_to_yolo_bbox(corners_px, img_w, img_h)

            # Sanity check — bbox must be reasonable
            if bw < 0.05 or bh < 0.05 or bw > 1.01 or bh > 1.01:
                failed.append((img_name, f"degenerate bbox: {bw:.3f}×{bh:.3f}"))
                new_labels[img_name] = yolo_labels[img_name]
                continue

            new_labels[img_name] = rewrite_label(yolo_labels[img_name], cx, cy, bw, bh)

            # Log change
            old_parts = yolo_labels[img_name].split()
            old_cx, old_cy, old_bw, old_bh = [float(old_parts[i]) for i in range(1, 5)]
            updated.append((img_name, n_pts,
                            old_cx, old_cy, old_bw, old_bh,
                            cx, cy, bw, bh))
        except Exception as e:
            failed.append((img_name, str(e)))
            new_labels[img_name] = yolo_labels[img_name]

    # Images with yolo_labels but no pixel_annotations — keep unchanged
    for img_name in yolo_labels:
        if img_name not in new_labels:
            new_labels[img_name] = yolo_labels[img_name]
            skipped.append((img_name, "no pixel_annotation"))

    # Write output JSON
    out_data = dict(data)
    out_data["yolo_labels"] = new_labels
    out_data["version"] = 6
    out_data["bbox_fix"] = "homography-projected court corners"

    with open(OUTPUT_JSON, "w") as f:
        json.dump(out_data, f, indent=2)

    # Report
    print(f"✅  Updated : {len(updated)}/{len(pixel_annos)} images")
    print(f"⚠️  Skipped : {len(skipped)}")
    print(f"❌  Failed  : {len(failed)}")
    print()

    if skipped:
        print("Skipped:")
        for name, reason in skipped:
            print(f"  {name}: {reason}")
        print()

    if failed:
        print("Failed:")
        for name, reason in failed:
            print(f"  {name}: {reason}")
        print()

    print("Sample bbox changes (old → new):")
    for row in updated[:8]:
        img, n, ocx, ocy, obw, obh, ncx, ncy, nbw, nbh = row
        print(f"  {img}  [{n}pts]")
        print(f"    old bbox: cx={ocx:.4f} cy={ocy:.4f} w={obw:.4f} h={obh:.4f}")
        print(f"    new bbox: cx={ncx:.4f} cy={ncy:.4f} w={nbw:.4f} h={nbh:.4f}")

    print(f"\nSaved → {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
