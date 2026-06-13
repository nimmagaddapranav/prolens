#!/usr/bin/env python3
"""
evaluate.py — Compare auto-detected court config with manual ground truth.

Metrics:
  1. Corner error: Euclidean distance per corner (pixels)
  2. Reprojection error: project ALL 20+ reference points, measure mean error
  3. Downstream check: can Phase 1 player filter work with auto config?

Usage:
    python evaluate.py \
        --auto output/IMG_3525_auto.json \
        --manual validation/IMG_3525_manual.json \
        --video ~/vjepa2/prolens/IMG_3525.mp4
"""

import argparse
import json
import os
import sys
import numpy as np
import cv2
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from utils.court_model import get_court_reference_points, project_court_lines


def load_config(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def compare_keypoints(auto_config: dict, manual_config: dict) -> dict:
    """Compare keypoint positions between auto and manual."""
    auto_pts = auto_config.get('pixel_points', {})
    manual_pts = manual_config.get('pixel_points', {})
    
    results = {
        'auto_count': len(auto_pts),
        'manual_count': len(manual_pts),
        'matched_count': 0,
        'per_point': {},
        'errors': [],
    }
    
    for name in manual_pts:
        if name in auto_pts:
            m = np.array(manual_pts[name])
            a = np.array(auto_pts[name])
            err = float(np.linalg.norm(m - a))
            results['per_point'][name] = {
                'manual': manual_pts[name],
                'auto': auto_pts[name],
                'error_px': round(err, 1),
            }
            results['errors'].append(err)
            results['matched_count'] += 1
    
    if results['errors']:
        results['mean_error'] = round(np.mean(results['errors']), 1)
        results['median_error'] = round(np.median(results['errors']), 1)
        results['max_error'] = round(np.max(results['errors']), 1)
        results['std_error'] = round(np.std(results['errors']), 1)
    
    return results


def compare_homography(auto_config: dict, manual_config: dict) -> dict:
    """Compare homography by projecting all reference points."""
    court_ref = get_court_reference_points()
    
    results = {'auto': {}, 'manual': {}}
    
    for label, config in [('auto', auto_config), ('manual', manual_config)]:
        H_c2p = np.array(config.get('homography_court_to_pixel', []))
        if H_c2p.size == 0:
            continue
        
        for name, court_pt in court_ref.items():
            pt_h = np.array([court_pt[0], court_pt[1], 1.0])
            projected = H_c2p @ pt_h
            if abs(projected[2]) > 1e-10:
                px = projected[:2] / projected[2]
                results[label][name] = [round(float(px[0]), 1), round(float(px[1]), 1)]
    
    # Compute per-point difference between auto and manual projections
    diffs = {}
    for name in results['auto']:
        if name in results['manual']:
            a = np.array(results['auto'][name])
            m = np.array(results['manual'][name])
            diffs[name] = round(float(np.linalg.norm(a - m)), 1)
    
    return {
        'per_point_projection_diff': diffs,
        'mean_projection_diff': round(np.mean(list(diffs.values())), 1) if diffs else None,
        'max_projection_diff': round(np.max(list(diffs.values())), 1) if diffs else None,
    }


def visualize_comparison(video_path: str, auto_config: dict,
                         manual_config: dict, output_path: str):
    """Create side-by-side visualization of auto vs manual court overlay."""
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 100)
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        print("Could not read frame from video")
        return
    
    # Draw manual (green) and auto (cyan) overlays
    vis = frame.copy()
    
    for label, config, color in [
        ('manual', manual_config, (0, 255, 0)),
        ('auto', auto_config, (255, 255, 0)),
    ]:
        H_c2p = np.array(config.get('homography_court_to_pixel', []))
        if H_c2p.size == 0:
            continue
        
        for pt1, pt2, line_name, _ in project_court_lines(H_c2p, frame.shape):
            cv2.line(vis, pt1, pt2, color, 2)
        
        # Draw detected keypoints
        for name, coords in config.get('pixel_points', {}).items():
            pt = (int(coords[0]), int(coords[1]))
            cv2.circle(vis, pt, 5, color, -1)
    
    # Legend
    cv2.putText(vis, "Green = Manual", (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(vis, "Cyan = Auto", (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
    
    cv2.imwrite(output_path, vis)
    print(f"Saved comparison visualization: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate auto court detection")
    parser.add_argument('--auto', required=True, help='Auto court_config.json')
    parser.add_argument('--manual', required=True, help='Manual court_config.json')
    parser.add_argument('--video', default=None, help='Video for visualization')
    parser.add_argument('--output', default='output/', help='Output directory')
    args = parser.parse_args()
    
    os.makedirs(args.output, exist_ok=True)
    
    auto = load_config(args.auto)
    manual = load_config(args.manual)
    
    # ── Keypoint comparison ──
    print("\n═══ Keypoint Comparison ═══")
    kp_results = compare_keypoints(auto, manual)
    print(f"  Auto points:    {kp_results['auto_count']}")
    print(f"  Manual points:  {kp_results['manual_count']}")
    print(f"  Matched:        {kp_results['matched_count']}")
    
    if kp_results.get('mean_error') is not None:
        print(f"\n  Mean error:   {kp_results['mean_error']}px")
        print(f"  Median error: {kp_results['median_error']}px")
        print(f"  Max error:    {kp_results['max_error']}px")
        
        for name, info in kp_results['per_point'].items():
            err = info['error_px']
            status = "✅" if err < 15 else "⚠️" if err < 30 else "❌"
            print(f"    {status} {name}: {err}px")
    
    # ── Homography comparison ──
    print("\n═══ Homography Projection Comparison ═══")
    h_results = compare_homography(auto, manual)
    
    if h_results['mean_projection_diff'] is not None:
        print(f"  Mean diff: {h_results['mean_projection_diff']}px")
        print(f"  Max diff:  {h_results['max_projection_diff']}px")
    
    # ── Pass/Fail ──
    print("\n═══ Pass/Fail Criteria ═══")
    corner_pass = kp_results.get('mean_error', 999) < 15
    reproj_pass = (h_results.get('mean_projection_diff') or 999) < 10
    
    print(f"  Corner error < 15px:      {'✅ PASS' if corner_pass else '❌ FAIL'}")
    print(f"  Reprojection diff < 10px: {'✅ PASS' if reproj_pass else '❌ FAIL'}")
    print(f"  Overall:                  {'✅ PASS' if corner_pass and reproj_pass else '❌ FAIL'}")
    
    # ── Visualization ──
    if args.video:
        vis_path = os.path.join(args.output, 'comparison_overlay.jpg')
        visualize_comparison(args.video, auto, manual, vis_path)
    
    # ── Save full report ──
    report = {
        'keypoints': kp_results,
        'homography': h_results,
        'pass_criteria': {
            'corner_error_pass': corner_pass,
            'reprojection_pass': reproj_pass,
            'overall_pass': corner_pass and reproj_pass,
        }
    }
    
    report_path = os.path.join(args.output, 'evaluation_report.json')
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\nSaved: {report_path}")


if __name__ == '__main__':
    main()
