#!/usr/bin/env python3
"""
run_experiment.py — Orchestrator for exp002 auto court detection.

Runs one or more detection methods on a video, scores each by
reprojection error, picks the best, and outputs court_config.json.

Usage:
    # Run classical CV only
    python run_experiment.py --video ~/vjepa2/prolens/IMG_3525.mp4 \
        --methods classical_cv --debug

    # Run all available methods
    python run_experiment.py --video ~/vjepa2/prolens/IMG_3525.mp4 \
        --methods all --debug

    # Compare with manual annotation
    python run_experiment.py --video ~/vjepa2/prolens/IMG_3525.mp4 \
        --methods classical_cv \
        --manual validation/IMG_3525_manual.json \
        --debug
"""

import argparse
import json
import os
import sys
import cv2
import numpy as np
from pathlib import Path

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from methods.base import CourtDetectionResult
from methods.classical_cv import ClassicalCVDetector
from utils.court_model import build_court_config, compute_homography
from utils.frame_extraction import temporal_average, temporal_median, get_video_info


# Registry of available methods
METHOD_REGISTRY = {
    'classical_cv': ClassicalCVDetector,
    # 'yolo_keypoint': YOLOKeypointDetector,      # future
    # 'segmentation': SegmentationDetector,         # future
    # 'edge_geometric': EdgeGeometricDetector,      # future
}


def load_config(config_path: str = None) -> dict:
    """Load experiment configuration."""
    default = {
        'classical_cv': {
            'white_sat_max': 60,
            'white_val_min': 180,
            'use_adaptive': True,
            'hough_threshold': 80,
            'hough_min_length': 50,
            'hough_max_gap': 15,
            'merge_angle_thresh': 5.0,
            'merge_dist_thresh': 20.0,
            'ransac_iterations': 2000,
        },
        'frame_averaging': {
            'n_frames': 50,
            'strategy': 'uniform',
            'use_median': True,   # median better at removing players
        }
    }
    
    if config_path and os.path.exists(config_path):
        import yaml
        with open(config_path) as f:
            user_config = yaml.safe_load(f)
        # Merge
        for key in user_config:
            if key in default:
                default[key].update(user_config[key])
            else:
                default[key] = user_config[key]
    
    return default


def run_single_method(method_name: str, frame: np.ndarray,
                      config: dict, debug: bool = False) -> CourtDetectionResult:
    """Run a single detection method."""
    if method_name not in METHOD_REGISTRY:
        raise ValueError(f"Unknown method: {method_name}. Available: {list(METHOD_REGISTRY.keys())}")
    
    method_config = config.get(method_name, {})
    detector = METHOD_REGISTRY[method_name](method_config)
    
    print(f"\n{'='*60}")
    print(f"  Running: {method_name}")
    print(f"{'='*60}")
    
    result = detector.detect(frame, debug=debug)
    
    if result.success:
        print(f"  ✅ Success — {result.keypoints.point_count()} keypoints, "
              f"confidence={result.confidence:.3f}, "
              f"reproj_error={result.reprojection_error:.1f}px")
    else:
        reason = result.metadata.get('failure_reason', 'unknown')
        print(f"  ❌ Failed — {reason}")
    
    if result.metadata:
        for k, v in result.metadata.items():
            if k != 'failure_reason':
                print(f"     {k}: {v}")
    
    return result


def save_debug_images(result: CourtDetectionResult, output_dir: str, video_name: str):
    """Save debug images from a detection result."""
    debug_dir = os.path.join(output_dir, f"{video_name}_debug")
    os.makedirs(debug_dir, exist_ok=True)
    
    for name, img in result.debug_images.items():
        path = os.path.join(debug_dir, f"{result.method_name}_{name}.jpg")
        cv2.imwrite(path, img)
        print(f"  Saved: {path}")


def compare_with_manual(auto_result: CourtDetectionResult,
                        manual_path: str) -> dict:
    """Compare automatic detection with manual annotation."""
    with open(manual_path) as f:
        manual = json.load(f)
    
    manual_pts = manual.get('pixel_points', {})
    auto_pts = auto_result.keypoints.all_points()
    
    comparison = {
        'manual_points': len(manual_pts),
        'auto_points': len(auto_pts),
        'corner_errors': {},
        'all_errors': {},
    }
    
    corner_names = ['near_left', 'near_right', 'far_left', 'far_right']
    
    for name in corner_names:
        if name in manual_pts and name in auto_pts:
            manual_pt = np.array(manual_pts[name])
            auto_pt = auto_pts[name]
            error = np.linalg.norm(manual_pt - auto_pt)
            comparison['corner_errors'][name] = round(error, 1)
    
    for name in auto_pts:
        if name in manual_pts:
            manual_pt = np.array(manual_pts[name])
            auto_pt = auto_pts[name]
            error = np.linalg.norm(manual_pt - auto_pt)
            comparison['all_errors'][name] = round(error, 1)
    
    if comparison['corner_errors']:
        errors = list(comparison['corner_errors'].values())
        comparison['mean_corner_error'] = round(np.mean(errors), 1)
        comparison['max_corner_error'] = round(np.max(errors), 1)
    
    if comparison['all_errors']:
        errors = list(comparison['all_errors'].values())
        comparison['mean_all_error'] = round(np.mean(errors), 1)
    
    return comparison


def main():
    parser = argparse.ArgumentParser(description="exp002: Auto Court Detection")
    parser.add_argument('--video', required=True, help='Input video path')
    parser.add_argument('--methods', default='classical_cv',
                        help='Comma-separated methods or "all"')
    parser.add_argument('--config', default=None, help='Config YAML path')
    parser.add_argument('--manual', default=None,
                        help='Manual court_config.json for comparison')
    parser.add_argument('--output', default='output/', help='Output directory')
    parser.add_argument('--debug', action='store_true', help='Save debug images')
    parser.add_argument('--frame-idx', type=int, default=None,
                        help='Use single frame instead of temporal average')
    parser.add_argument('--use-median', action='store_true', default=True,
                        help='Use median instead of mean for temporal averaging')
    parser.add_argument('--n-avg', type=int, default=50,
                        help='Number of frames for temporal averaging')
    args = parser.parse_args()
    
    os.makedirs(args.output, exist_ok=True)
    video_name = Path(args.video).stem
    
    # ── Load config ──
    config = load_config(args.config)
    
    # ── Video info ──
    info = get_video_info(args.video)
    print(f"\nVideo: {args.video}")
    print(f"  Resolution: {info['width']}x{info['height']}")
    print(f"  FPS: {info['fps']}, Duration: {info['duration_sec']:.1f}s")
    
    # ── Prepare input frame ──
    if args.frame_idx is not None:
        from utils.frame_extraction import extract_single_frame
        frame = extract_single_frame(args.video, args.frame_idx)
        print(f"\nUsing single frame #{args.frame_idx}")
    else:
        print(f"\nComputing temporal {'median' if args.use_median else 'average'} "
              f"of {args.n_avg} frames...")
        if args.use_median:
            frame = temporal_median(args.video, n_frames=args.n_avg)
        else:
            frame = temporal_average(args.video, n_frames=args.n_avg)
        
        # Save averaged frame for inspection
        avg_path = os.path.join(args.output, f"{video_name}_averaged.jpg")
        cv2.imwrite(avg_path, frame)
        print(f"  Saved: {avg_path}")
    
    # ── Determine methods to run ──
    if args.methods == 'all':
        method_names = list(METHOD_REGISTRY.keys())
    else:
        method_names = [m.strip() for m in args.methods.split(',')]
    
    # ── Run each method ──
    results = {}
    for method_name in method_names:
        try:
            result = run_single_method(method_name, frame, config, debug=args.debug)
            results[method_name] = result
            
            if args.debug:
                save_debug_images(result, args.output, video_name)
        except Exception as e:
            print(f"  ❌ {method_name} crashed: {e}")
            import traceback
            traceback.print_exc()
    
    # ── Pick best result ──
    successful = {k: v for k, v in results.items() if v.success}
    
    if not successful:
        print(f"\n{'='*60}")
        print("  ❌ ALL METHODS FAILED — no court detected")
        print(f"{'='*60}")
        print("\nCheck debug images in output/ for diagnostics.")
        print("Common issues:")
        print("  - Court lines not white enough → adjust white_val_min")
        print("  - Too few lines detected → lower hough_threshold")
        print("  - Wrong lines merged → adjust merge thresholds")
        sys.exit(1)
    
    # Best = lowest reprojection error
    best_name = min(successful, key=lambda k: successful[k].reprojection_error)
    best = successful[best_name]
    
    print(f"\n{'='*60}")
    print(f"  🏆 BEST: {best_name}")
    print(f"     Reprojection error: {best.reprojection_error:.1f}px")
    print(f"     Confidence: {best.confidence:.3f}")
    print(f"     Keypoints: {best.keypoints.point_count()}")
    print(f"{'='*60}")
    
    # ── Save court_config.json ──
    if best.homography_p2c is not None:
        court_config = build_court_config(
            keypoints_px=best.keypoints.all_points(),
            H_p2c=best.homography_p2c,
            H_c2p=best.homography_c2p,
            frame_shape=frame.shape,
            method=best_name
        )
        
        config_path = os.path.join(args.output, f"{video_name}_auto.json")
        with open(config_path, 'w') as f:
            json.dump(court_config, f, indent=2)
        print(f"\nSaved: {config_path}")
    
    # ── Compare with manual if provided ──
    if args.manual and os.path.exists(args.manual):
        print(f"\n── Comparison with manual annotation ──")
        comparison = compare_with_manual(best, args.manual)
        
        print(f"  Manual points: {comparison['manual_points']}")
        print(f"  Auto points:   {comparison['auto_points']}")
        
        if 'mean_corner_error' in comparison:
            print(f"  Mean corner error: {comparison['mean_corner_error']}px")
            print(f"  Max corner error:  {comparison['max_corner_error']}px")
            
            for name, err in comparison['corner_errors'].items():
                status = "✅" if err < 15 else "⚠️" if err < 30 else "❌"
                print(f"    {status} {name}: {err}px")
        
        # Save comparison
        comp_path = os.path.join(args.output, f"{video_name}_comparison.json")
        with open(comp_path, 'w') as f:
            json.dump(comparison, f, indent=2)
        print(f"\n  Saved: {comp_path}")
    
    # ── Summary ──
    summary = {
        'video': args.video,
        'best_method': best_name,
        'reprojection_error': round(best.reprojection_error, 2),
        'confidence': round(best.confidence, 3),
        'n_keypoints': best.keypoints.point_count(),
        'methods_tried': {
            name: {
                'success': r.success,
                'error': round(r.reprojection_error, 2) if r.success else None,
                'confidence': round(r.confidence, 3),
            }
            for name, r in results.items()
        }
    }
    
    summary_path = os.path.join(args.output, 'results_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"Saved: {summary_path}")


if __name__ == '__main__':
    main()
