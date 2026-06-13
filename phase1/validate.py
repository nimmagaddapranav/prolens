"""
validate.py — Quick diagnostic: run on first N frames, save annotated snapshots.

Generates diagnostic images showing:
  - Panel 1: Raw detections (all persons)
  - Panel 2: Court-filtered detections with court mask
  - Panel 3: Tracked + role-assigned + pose skeleton

Usage:
    python validate.py --video match.mp4 --court court_config.json --n 5
    python validate.py --video match.mp4 --court court_config.json --n 5 --no-pose
"""

import argparse
import cv2
import numpy as np
from pathlib import Path

from court_geometry import CourtGeometry
from detector import RTDETRDetector
from tracker import PlayerTracker
from pose_estimator import PoseEstimator
from visualizer import Visualizer


def run_validation(args):
    court = CourtGeometry(args.court)
    detector = RTDETRDetector(
        model_size="l",
        conf_threshold=args.det_conf,
        device=args.device,
    )
    tracker = PlayerTracker(frame_rate=30)

    enable_pose = not args.no_pose
    pose_estimator = None
    if enable_pose:
        pose_estimator = PoseEstimator(
            model_complexity=1,
            min_detection_confidence=0.5,
        )

    cap = cv2.VideoCapture(args.video)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Sample N evenly-spaced frames
    sample_indices = np.linspace(0, total - 1, args.n, dtype=int)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Validating on {args.n} sample frames from {args.video}")
    print(f"Pose estimation: {'ON' if enable_pose else 'OFF'}")
    print(f"Sampled frame indices: {sample_indices.tolist()}\n")

    vis = Visualizer(
        court_geometry=court,
        show_court=True,
        show_skeleton=enable_pose,
        show_angles=enable_pose,
    )
    frame_idx = 0
    sample_set = set(sample_indices)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Detect + filter + track every frame (tracker needs continuity)
        boxes, confs = detector.detect(frame)
        f_boxes, f_confs, foot_points = court.filter_detections(boxes, confs)
        players = tracker.update(
            f_boxes, f_confs, foot_points, court, frame.shape
        )

        # Pose
        pose_results = []
        if enable_pose and len(players) > 0:
            pose_results = pose_estimator.estimate(frame, players)

        if frame_idx in sample_set:
            h, w = frame.shape[:2]
            panel_w = w
            canvas = np.zeros((h, panel_w * 3, 3), dtype=np.uint8)

            # Panel 1: Raw detections (no filtering)
            p1 = frame.copy()
            for i, (box, conf) in enumerate(zip(boxes, confs)):
                x1, y1, x2, y2 = box.astype(int)
                cv2.rectangle(p1, (x1, y1), (x2, y2), (0, 255, 255), 2)
                cv2.putText(
                    p1, f"{conf:.2f}", (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1,
                )
            cv2.putText(
                p1, f"Raw: {len(boxes)} dets", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2,
            )
            canvas[:, :panel_w] = p1

            # Panel 2: Court-filtered
            p2 = frame.copy()
            court_mask = court.get_court_mask(frame.shape)
            overlay = p2.copy()
            overlay[court_mask > 0] = (
                overlay[court_mask > 0] * 0.7 + np.array([100, 50, 0]) * 0.3
            ).astype(np.uint8)
            p2 = overlay
            for box, conf in zip(f_boxes, f_confs):
                x1, y1, x2, y2 = box.astype(int)
                cv2.rectangle(p2, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                p2, f"Court filtered: {len(f_boxes)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2,
            )
            canvas[:, panel_w:panel_w * 2] = p2

            # Panel 3: Tracked with roles + pose
            p3 = vis.draw_frame(frame, players, frame_idx, pose_results)
            canvas[:, panel_w * 2:] = p3

            # Save
            out_path = out_dir / f"validate_frame_{frame_idx:06d}.jpg"
            if canvas.shape[1] > 3840:
                scale = 3840 / canvas.shape[1]
                canvas = cv2.resize(canvas, None, fx=scale, fy=scale)
            cv2.imwrite(str(out_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])

            t_sec = frame_idx / fps
            print(
                f"Frame {frame_idx} (t={t_sec:.1f}s): "
                f"raw={len(boxes)} → filtered={len(f_boxes)} → tracked={len(players)}  "
                f"→ {out_path.name}"
            )
            for p in players:
                pr = next(
                    (r for r in pose_results if r.track_id == p.track_id),
                    None,
                )
                pose_info = ""
                if pr and pr.valid:
                    n_angles = len(pr.joint_angles)
                    n_body = len(pr.body_angles)
                    pose_info = (
                        f"  pose: {n_angles} joint + {n_body} body angles"
                    )
                    # Show a few key angles
                    for key in ["right_elbow", "right_knee", "torso_lean"]:
                        val = pr.joint_angles.get(key) or pr.body_angles.get(key)
                        if val is not None:
                            pose_info += f"  {key}={val:.0f}°"
                elif enable_pose:
                    pose_info = "  pose: NOT DETECTED"

                print(
                    f"    Track {p.track_id} [{p.role}] "
                    f"conf={p.confidence:.2f} "
                    f"foot=({p.foot_point[0]:.0f}, {p.foot_point[1]:.0f})"
                    f"{pose_info}"
                )

        if frame_idx > max(sample_indices):
            break
        frame_idx += 1

    cap.release()
    if pose_estimator:
        pose_estimator.close()

    print(f"\nDiagnostic images saved to {out_dir}/")
    print("Check these to verify:")
    print("  1. Raw detections find all persons (no missed players)")
    print("  2. Court filter removes umpire/spectators correctly")
    print("  3. Track IDs are stable and roles (near/far) are correct")
    if enable_pose:
        print("  4. Skeletons are well-aligned to the players")
        print("  5. Joint angles are displayed at elbow/shoulder/knee")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--court", required=True)
    parser.add_argument("--output", default="output/validation/")
    parser.add_argument("--n", type=int, default=5, help="Number of sample frames")
    parser.add_argument("--det-conf", type=float, default=0.5)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--no-pose", action="store_true", help="Skip pose estimation")
    args = parser.parse_args()
    run_validation(args)
