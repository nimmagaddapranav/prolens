#!/usr/bin/env python3
"""
auto_court_detect.py — Automatic court detection using trained YOLO11-pose.
Falls back to manual Phase 0 annotation if auto-detection fails or is poor.

This REPLACES the manual clicking step in Phase 0.
The output is identical to court_calibration.py output → court_config.json

Usage:
    # Auto-detect from video
    python auto_court_detect.py \
        --video ~/vjepa2/prolens/IMG_3525.mp4 \
        --model runs/court_kp/weights/best.pt \
        --output court_config.json

    # Auto-detect from single frame
    python auto_court_detect.py \
        --frame frame.jpg \
        --model runs/court_kp/weights/best.pt \
        --output court_config.json

    # Force manual fallback
    python auto_court_detect.py \
        --video ~/vjepa2/prolens/IMG_3525.mp4 \
        --manual-json court_calibration.json \
        --output court_config.json
"""

import argparse
import json
import os
import sys
import cv2
import numpy as np
from pathlib import Path


# ═══ Standard Badminton Court (meters) — same as Phase 0 ═══
COURT = {
    "length": 13.40, "width_doubles": 6.10, "width_singles": 5.18,
    "singles_offset": 0.46, "net_y": 6.70,
    "short_svc_near_y": 4.72, "short_svc_far_y": 8.68,
    "long_svc_near_y": 0.76, "long_svc_far_y": 12.64,
    "cx": 3.05,
}

# Point ID to court coordinates (meters) — must match annotator exactly
COURT_POINTS = {
    "near_left": [0, 0], "near_right": [6.10, 0], "near_center": [3.05, 0],
    "far_left": [0, 13.40], "far_right": [6.10, 13.40], "far_center": [3.05, 13.40],
    "net_pole_left": [0, 6.70], "net_pole_right": [6.10, 6.70],
    "long_near_left": [0, 0.76], "long_near_right": [6.10, 0.76],
    "long_near_center": [3.05, 0.76], "long_near_singles_l": [0.46, 0.76],
    "long_near_singles_r": [5.64, 0.76],
    "short_near_left": [0, 4.72], "short_near_right": [6.10, 4.72],
    "short_near_center": [3.05, 4.72], "short_near_singles_l": [0.46, 4.72],
    "short_near_singles_r": [5.64, 4.72],
    "short_far_left": [0, 8.68], "short_far_right": [6.10, 8.68],
    "short_far_center": [3.05, 8.68], "short_far_singles_l": [0.46, 8.68],
    "short_far_singles_r": [5.64, 8.68],
    "long_far_left": [0, 12.64], "long_far_right": [6.10, 12.64],
    "long_far_center": [3.05, 12.64], "long_far_singles_l": [0.46, 12.64],
    "long_far_singles_r": [5.64, 12.64],
    "near_singles_l": [0.46, 0], "near_singles_r": [5.64, 0],
    "far_singles_l": [0.46, 13.40], "far_singles_r": [5.64, 13.40],
}

# Ordered list matching YOLO keypoint indices — 22-point schema (v2_merged)
# Index order matches Roboflow dataset: far baseline → long_far → short_far → net → short_near → long_near → near baseline
POINT_ORDER = [
    "far_left", "far_singles_l", "far_center", "far_singles_r", "far_right",  # [0-4]  far baseline y=13.4
    "long_far_left", "long_far_right",                                          # [5-6]  long svc far y=12.64
    "short_far_left", "short_far_center", "short_far_right",                   # [7-9]  short svc far y=8.68
    "net_pole_left", "net_pole_right",                                          # [10-11] net y=6.7
    "short_near_left", "short_near_center", "short_near_right",                # [12-14] short svc near y=4.72
    "long_near_left", "long_near_right",                                        # [15-16] long svc near y=0.76
    "near_left", "near_singles_l", "near_center", "near_singles_r", "near_right",  # [17-21] near baseline y=0
]


def get_frame(video_path=None, frame_path=None, frame_idx=100, n_avg=30):
    """Get a frame for detection — either from video (temporal median) or single image."""
    if frame_path:
        frame = cv2.imread(frame_path)
        if frame is None:
            raise RuntimeError(f"Cannot read image: {frame_path}")
        return frame

    if video_path:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        start = int(2.0 * fps)  # skip first 2 seconds

        # Temporal median to remove players
        indices = np.linspace(start, total - 1, n_avg, dtype=int)
        frames = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, f = cap.read()
            if ret:
                frames.append(f)
        cap.release()

        if not frames:
            raise RuntimeError("Could not read any frames from video")

        median = np.median(np.stack(frames), axis=0).astype(np.uint8)
        return median

    raise ValueError("Must provide --video or --frame")


def detect_court_yolo(frame, model_path, conf_thresh=0.3):
    """
    Run YOLO11-pose on frame to detect court keypoints.

    Returns:
        dict of {point_id: [pixel_x, pixel_y]} for visible points
        float confidence
        or (None, 0.0) on failure
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        print("ERROR: ultralytics not installed")
        return None, 0.0

    model = YOLO(model_path)
    results = model(frame, verbose=False, conf=0.01)  # low box conf; keypoints filtered separately below

    if not results or len(results[0].keypoints) == 0:
        return None, 0.0

    # Pick detection with largest bounding box (= near court)
    boxes = results[0].boxes
    if len(boxes) == 0:
        return None, 0.0

    areas = [(b.xyxy[0][2] - b.xyxy[0][0]) * (b.xyxy[0][3] - b.xyxy[0][1]) for b in boxes]
    best_idx = int(np.argmax([a.cpu().numpy() for a in areas]))
    best_conf = float(boxes[best_idx].conf.cpu().numpy())

    kps = results[0].keypoints[best_idx]
    kp_data = kps.data.cpu().numpy()[0]  # (N, 3) — x, y, conf

    # Extract visible points
    pixel_points = {}
    n_visible = 0
    for i, point_id in enumerate(POINT_ORDER):
        if i >= len(kp_data):
            break
        x, y, conf = kp_data[i]
        if conf > conf_thresh and x > 0 and y > 0:  # visible and confident
            pixel_points[point_id] = [round(float(x)), round(float(y))]
            n_visible += 1

    print(f"  YOLO detected {n_visible}/{len(POINT_ORDER)} keypoints (conf={best_conf:.3f})")
    return pixel_points, best_conf


# Mirror pairs: left ↔ right, keyed by the right-side name → left-side name
# court_x_mirrored = 6.10 - court_x_original
_MIRROR_PAIRS = {
    "far_right":        "far_left",
    "far_singles_r":    "far_singles_l",
    "long_far_right":   "long_far_left",
    "short_far_right":  "short_far_left",
    "net_pole_right":   "net_pole_left",
    "short_near_right": "short_near_left",
    "long_near_right":  "long_near_left",
    "near_right":       "near_left",
    "near_singles_r":   "near_singles_l",
}


def complete_with_mirrors(pixel_points):
    """
    For each missing left-side keypoint whose right-side mirror is detected:
      1. Compute an initial homography from the detected points alone.
      2. Project the mirrored court coordinate (6.10 - x, same y) through H_court→pixel.
      3. Add the result as a computed pixel position for the missing left-side point.
      4. Repeat for all missing mirrors in one pass.

    Returns augmented pixel_points dict (original + computed mirrors).
    """
    # Need at least 4 points for an initial homography
    if len(pixel_points) < 4:
        return pixel_points

    # Build initial homography from detected points
    src, dst, names = [], [], []
    for pid, px in pixel_points.items():
        if pid in COURT_POINTS:
            src.append(px)
            dst.append(COURT_POINTS[pid])
            names.append(pid)

    H_p2c, _ = cv2.findHomography(
        np.array(src, dtype=np.float64),
        np.array(dst, dtype=np.float64),
        cv2.RANSAC, 5.0,
    )
    if H_p2c is None:
        return pixel_points

    H_c2p = np.linalg.inv(H_p2c)

    augmented = dict(pixel_points)
    n_added = 0
    for right_name, left_name in _MIRROR_PAIRS.items():
        if right_name not in augmented:
            continue          # right side not detected — can't mirror
        if left_name in augmented:
            continue          # left side already detected — keep real value

        cx, cy = COURT_POINTS[left_name]   # mirrored court coords (x = 6.10 - right_x)
        pt_h = np.array([cx, cy, 1.0], dtype=np.float64)
        px_h = H_c2p @ pt_h
        px_h /= px_h[2]
        px_x, px_y = float(px_h[0]), float(px_h[1])

        # Only accept if the projected pixel is inside the frame (roughly)
        if px_x > 0 and px_y > 0:
            augmented[left_name] = [round(px_x), round(px_y)]
            n_added += 1

    if n_added:
        print(f"  Mirror-completed {n_added} left-side point(s): "
              f"{[l for r,l in _MIRROR_PAIRS.items() if r in pixel_points and l in augmented and l not in pixel_points]}")

    return augmented


def compute_homography(pixel_points):
    """
    Compute homography from detected pixel points to court coordinates.
    Same math as Phase 0 court_calibration.py.

    Returns:
        H_pixel_to_court, H_court_to_pixel, reprojection_error
    """
    src_pts = []  # pixel
    dst_pts = []  # court meters

    for point_id, px_coords in pixel_points.items():
        if point_id in COURT_POINTS:
            src_pts.append(px_coords)
            dst_pts.append(COURT_POINTS[point_id])

    if len(src_pts) < 4:
        return None, None, float("inf")

    src = np.array(src_pts, dtype=np.float64)
    dst = np.array(dst_pts, dtype=np.float64)

    # RANSAC threshold in court-meter space (0.3 m ≈ 1 court-line width, rejects >30 cm outliers)
    H_p2c, mask = cv2.findHomography(src, dst, cv2.RANSAC, 0.3)
    if H_p2c is None:
        return None, None, float("inf")

    try:
        H_c2p = np.linalg.inv(H_p2c)
    except np.linalg.LinAlgError:
        return None, None, float("inf")

    # Reprojection error: forward direction — H_p2c(pixel) → court meters,
    # computed only on RANSAC inliers (outliers rejected by RANSAC are excluded).
    # Units: meters.  Threshold in caller: 0.3 m ≈ 1 court-line width.
    projected = cv2.perspectiveTransform(src.reshape(-1, 1, 2), H_p2c).reshape(-1, 2)
    errors = np.linalg.norm(projected - dst, axis=1)
    inlier_mask = mask.ravel().astype(bool) if mask is not None else np.ones(len(src), bool)
    reproj_err = float(np.mean(errors[inlier_mask])) if inlier_mask.any() else float("inf")
    return H_p2c, H_c2p, reproj_err


def build_court_config(pixel_points, H_p2c, H_c2p, frame_shape, method="auto_yolo11"):
    """Build court_config.json — identical format to manual Phase 0 output."""
    config = {
        "detection_method": method,
        "image_width": frame_shape[1],
        "image_height": frame_shape[0],
        "pixel_points": pixel_points,
        "court_points_meters": {
            pid: COURT_POINTS[pid] for pid in pixel_points if pid in COURT_POINTS
        },
        "homography_pixel_to_court": H_p2c.tolist(),
        "homography_court_to_pixel": H_c2p.tolist(),
        "court_dimensions": COURT,
        "num_points": len(pixel_points),
    }

    # Court polygon (for Phase 1 player filtering)
    w, l = COURT["width_doubles"], COURT["length"]
    corners_court = [[0, 0], [w, 0], [w, l], [0, l]]
    polygon = []
    for pt in corners_court:
        pt_h = np.array([pt[0], pt[1], 1.0])
        projected = H_c2p @ pt_h
        px = projected[:2] / projected[2]
        polygon.append([int(round(px[0])), int(round(px[1]))])
    config["court_corners"] = polygon

    return config


def visualize_result(frame, config, output_path):
    """Draw detected court overlay on frame."""
    vis = frame.copy()
    H_c2p = np.array(config["homography_court_to_pixel"])

    # Draw court lines
    w, l = 6.10, 13.40
    court_lines = [
        ([0, 0], [w, 0]), ([0, l], [w, l]),  # baselines
        ([0, 0], [0, l]), ([w, 0], [w, l]),   # sidelines
        ([0, 6.70], [w, 6.70]),               # net
        ([0, 4.72], [w, 4.72]), ([0, 8.68], [w, 8.68]),  # short svc
        ([0, 0.76], [w, 0.76]), ([0, 12.64], [w, 12.64]),  # long svc
        ([3.05, 4.72], [3.05, 8.68]),         # center
    ]

    for pt1, pt2 in court_lines:
        p1 = H_c2p @ np.array([pt1[0], pt1[1], 1.0])
        p2 = H_c2p @ np.array([pt2[0], pt2[1], 1.0])
        p1 = (p1[:2] / p1[2]).astype(int)
        p2 = (p2[:2] / p2[2]).astype(int)
        cv2.line(vis, tuple(p1), tuple(p2), (0, 255, 0), 2)

    # Draw detected keypoints
    for name, coords in config["pixel_points"].items():
        cv2.circle(vis, (int(coords[0]), int(coords[1])), 5, (0, 0, 255), -1)
        cv2.putText(vis, name[:12], (int(coords[0]) + 8, int(coords[1]) - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)

    # Method and stats
    method = config.get("detection_method", "unknown")
    n_pts = config.get("num_points", 0)
    cv2.putText(vis, f"Method: {method} | {n_pts} pts", (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imwrite(output_path, vis)
    print(f"  Saved overlay: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Auto court detection with manual fallback")
    parser.add_argument("--video", default=None, help="Input video path")
    parser.add_argument("--frame", default=None, help="Input frame image path")
    parser.add_argument("--model", default=None, help="YOLO11-pose model path (.pt)")
    parser.add_argument("--manual-json", default=None,
                        help="Manual Phase 0 JSON (forces manual mode)")
    parser.add_argument("--output", default="court_config.json", help="Output path")
    parser.add_argument("--output-dir", default=None, help="Output directory")
    parser.add_argument("--conf", type=float, default=0.3, help="YOLO confidence threshold")
    parser.add_argument("--max-reproj-error", type=float, default=0.3,
                        help="Max forward reprojection error (meters) before flagging low confidence. "
                             "0.3 m ≈ 1 court-line width. Error is H_p2c(pixel)→court in court-meter space.")
    parser.add_argument("--visualize", action="store_true", help="Save overlay visualization")
    args = parser.parse_args()

    if not args.video and not args.frame and not args.manual_json:
        print("ERROR: Provide --video, --frame, or --manual-json")
        sys.exit(1)

    output_dir = args.output_dir or os.path.dirname(args.output) or "."
    os.makedirs(output_dir, exist_ok=True)

    # ── Mode 1: Manual fallback (Phase 0 JSON provided) ──
    if args.manual_json:
        print(f"\n📋 Manual mode: loading {args.manual_json}")
        with open(args.manual_json) as f:
            manual = json.load(f)
        pixel_points = manual.get("pixel_points", {})
        print(f"  Loaded {len(pixel_points)} manual points")

        if args.video or args.frame:
            frame = get_frame(args.video, args.frame)
        else:
            frame = np.zeros((1080, 1920, 3), dtype=np.uint8)  # dummy

        H_p2c, H_c2p, reproj_err = compute_homography(pixel_points)
        if H_p2c is None:
            print("  ❌ Homography failed — not enough points")
            sys.exit(1)

        config = build_court_config(pixel_points, H_p2c, H_c2p, frame.shape, method="manual_phase0")
        config["reprojection_error_m"] = round(reproj_err, 4)

        with open(args.output, "w") as f:
            json.dump(config, f, indent=2)
        print(f"  ✅ Saved: {args.output} (reproj error: {reproj_err:.3f}m)")

        if args.visualize and (args.video or args.frame):
            vis_path = os.path.join(output_dir, "court_overlay_manual.jpg")
            visualize_result(frame, config, vis_path)
        return

    # ── Mode 2: Auto detection ──
    print(f"\n🤖 Auto mode: YOLO11-pose detection")

    # Get frame
    frame = get_frame(args.video, args.frame)
    print(f"  Frame: {frame.shape[1]}×{frame.shape[0]}")

    # Run YOLO
    if not args.model:
        print("  ❌ No --model provided. Use --manual-json for manual mode.")
        sys.exit(1)

    if not os.path.exists(args.model):
        print(f"  ❌ Model not found: {args.model}")
        sys.exit(1)

    pixel_points, yolo_conf = detect_court_yolo(frame, args.model, args.conf)

    if pixel_points is None or len(pixel_points) < 4:
        print(f"  ❌ Auto-detection failed (got {len(pixel_points) if pixel_points else 0} points)")
        print(f"  ➡️  Use manual Phase 0: --manual-json court_calibration.json")
        sys.exit(1)

    # Mirror-complete missing left-side points from detected right-side points
    pixel_points = complete_with_mirrors(pixel_points)
    print(f"  Total points after mirror-completion: {len(pixel_points)}")

    # Compute final homography
    H_p2c, H_c2p, reproj_err = compute_homography(pixel_points)

    if H_p2c is None:
        print(f"  ❌ Homography computation failed")
        print(f"  ➡️  Use manual Phase 0: --manual-json court_calibration.json")
        sys.exit(1)

    print(f"  Reprojection error: {reproj_err:.3f}m fwd (threshold: {args.max_reproj_error}m)")

    if reproj_err > args.max_reproj_error:
        print(f"  ⚠️  Error too high ({reproj_err:.3f}m > {args.max_reproj_error}m fwd reproj)")
        print(f"  ➡️  Consider manual Phase 0: --manual-json court_calibration.json")
        # Still save but mark as low confidence
        method = "auto_yolo11_LOW_CONFIDENCE"
    else:
        method = "auto_yolo11"
        print(f"  ✅ Detection looks good!")

    config = build_court_config(pixel_points, H_p2c, H_c2p, frame.shape, method=method)
    config["reprojection_error_m"] = round(reproj_err, 4)
    config["yolo_confidence"] = round(yolo_conf, 3)

    with open(args.output, "w") as f:
        json.dump(config, f, indent=2)
    print(f"  Saved: {args.output}")

    if args.visualize:
        vis_path = os.path.join(output_dir, "court_overlay_auto.jpg")
        visualize_result(frame, config, vis_path)


if __name__ == "__main__":
    main()
