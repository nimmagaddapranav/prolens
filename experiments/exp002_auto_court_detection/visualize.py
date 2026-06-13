#!/usr/bin/env python3
"""
visualize.py — Overlay detected court on video frame.

Creates a clear visualization showing:
  - Projected court lines (from homography)
  - Detected keypoints (labeled)
  - Court polygon outline
  - Reprojection error annotation

Usage:
    python visualize.py \
        --video ~/vjepa2/prolens/IMG_3525.mp4 \
        --config output/IMG_3525_auto.json \
        --output output/IMG_3525_overlay.jpg
"""

import argparse
import json
import os
import sys
import cv2
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from utils.court_model import project_court_lines, get_court_reference_points


def draw_court_overlay(frame: np.ndarray, config: dict,
                       alpha: float = 0.7) -> np.ndarray:
    """Draw full court overlay on frame."""
    vis = frame.copy()
    overlay = frame.copy()
    
    H_c2p = np.array(config.get('homography_court_to_pixel', []))
    if H_c2p.size == 0:
        cv2.putText(vis, "No homography available", (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        return vis
    
    # ── Draw projected court lines ──
    for pt1, pt2, line_name, color in project_court_lines(H_c2p, frame.shape):
        thickness = 3 if 'baseline' in line_name or 'sideline' in line_name else 2
        if 'net' in line_name:
            color = (0, 0, 255)
            thickness = 3
        cv2.line(overlay, pt1, pt2, color, thickness)
    
    # ── Draw detected keypoints ──
    pixel_points = config.get('pixel_points', {})
    for name, coords in pixel_points.items():
        pt = (int(coords[0]), int(coords[1]))
        cv2.circle(overlay, pt, 6, (0, 0, 255), -1)
        cv2.circle(overlay, pt, 8, (255, 255, 255), 1)
        
        # Short label
        short = name.replace('short_svc_', 'ss_').replace('long_svc_', 'ls_')
        cv2.putText(overlay, short, (pt[0]+10, pt[1]-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
    
    # ── Draw court polygon fill ──
    court_corners = config.get('court_corners', [])
    if len(court_corners) >= 4:
        pts = np.array(court_corners, dtype=np.int32)
        court_fill = frame.copy()
        cv2.fillPoly(court_fill, [pts], (0, 255, 0))
        overlay = cv2.addWeighted(overlay, 1.0, court_fill, 0.1, 0)
    
    # Blend
    vis = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)
    
    # ── Annotations ──
    method = config.get('detection_method', 'unknown')
    cv2.putText(vis, f"Method: {method}", (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(vis, f"Points: {len(pixel_points)}", (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    return vis


def main():
    parser = argparse.ArgumentParser(description="Visualize court detection")
    parser.add_argument('--video', required=True, help='Input video')
    parser.add_argument('--config', required=True, help='Court config JSON')
    parser.add_argument('--output', required=True, help='Output image path')
    parser.add_argument('--frame-idx', type=int, default=100, help='Frame to use')
    args = parser.parse_args()
    
    # Read frame
    cap = cv2.VideoCapture(args.video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame_idx)
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        print(f"Cannot read frame {args.frame_idx} from {args.video}")
        sys.exit(1)
    
    # Load config
    with open(args.config) as f:
        config = json.load(f)
    
    # Draw and save
    vis = draw_court_overlay(frame, config)
    
    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    cv2.imwrite(args.output, vis)
    print(f"Saved: {args.output}")


if __name__ == '__main__':
    main()
