"""
test_rtmpose.py — Run RTMPose-l on N frames from a video and save skeleton overlay video.

Usage:
    conda run -n vjepa2 python experiments/exp007_rtmpose/test_rtmpose.py \\
        --video IMG_3525.mp4 \\
        --tracks phase1/output/IMG_3525_tracks_players.json \\
        --n-frames 150 \\
        --output experiments/exp007_rtmpose/output/

Outputs:
    output/rtmpose_overlay.mp4       skeleton drawn on frames
    output/metrics.json              timing, detection rate, keypoint confidence
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

PROLENS = Path(__file__).resolve().parent.parent.parent
MODEL_PATH = Path(__file__).resolve().parent / "models" / "rtmpose-l_body8_256x192.onnx"


def load_tracks(path: str) -> dict:
    """Load tracks_players.json → {frame_idx: {role: {bbox, track_id}}}."""
    with open(path) as f:
        data = json.load(f)

    frame_map = {}
    frames = data.get("frames", data.get("tracking", []))
    for entry in frames:
        fi = entry.get("frame_idx", entry.get("frame"))
        players_raw = entry.get("players", [])
        # players is a list of {role, bbox, track_id, ...}
        players = {}
        for p in players_raw:
            role = p.get("role")
            if role in ("near", "far") and p.get("bbox"):
                players[role] = p
        if players:
            frame_map[fi] = players
    return frame_map


class _FakePlayer:
    """Adapter: give RTMPoseEstimator a simple object with .bbox and .track_id."""
    def __init__(self, bbox, track_id):
        self.bbox = bbox
        self.track_id = track_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video",    required=True)
    ap.add_argument("--tracks",   required=True)
    ap.add_argument("--n-frames", type=int, default=150,
                    help="Number of frames to process (default 150)")
    ap.add_argument("--output",   default="experiments/exp007_rtmpose/output/")
    ap.add_argument("--model",    default=str(MODEL_PATH))
    ap.add_argument("--device",   default="cuda")
    args = ap.parse_args()

    out_dir = Path(PROLENS / args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from rtmpose_estimator import RTMPoseEstimator

    estimator = RTMPoseEstimator(
        model_path=args.model,
        device=args.device,
        conf_thresh=0.3,
    )

    # Load tracks
    tracks = load_tracks(str(PROLENS / args.tracks))

    # Open video
    cap = cv2.VideoCapture(str(PROLENS / args.video))
    fps  = cap.get(cv2.CAP_PROP_FPS)
    W    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    n = min(args.n_frames, total)

    print(f"Video: {args.video}  |  {W}×{H}  {fps:.1f}fps  {total} frames")
    print(f"Processing: {n} frames  |  Model: {Path(args.model).name}")

    # Output video writer
    out_path = out_dir / "rtmpose_overlay.mp4"
    fourcc   = cv2.VideoWriter_fourcc(*"mp4v")
    writer   = cv2.VideoWriter(str(out_path), fourcc, fps, (W, H))

    # Colors per role
    COLORS = {"near": (0, 255, 100), "far": (255, 180, 0)}

    # Stats
    frame_times   = []
    kp_conf_all   = []
    detected_frames = 0
    angle_counts    = []
    missing_frames  = 0

    frame_idx = 0
    processed = 0

    while processed < n:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx not in tracks:
            writer.write(frame)
            frame_idx += 1
            missing_frames += 1
            continue

        players_data = tracks[frame_idx]
        players = []
        for role, p in players_data.items():
            bbox = p["bbox"]
            tid  = p.get("track_id", 0)
            players.append((role, _FakePlayer(bbox=bbox, track_id=tid)))

        t0 = time.perf_counter()
        results = estimator.estimate(frame, [fp for _, fp in players])
        elapsed = time.perf_counter() - t0
        frame_times.append(elapsed * 1000)

        # Draw + collect stats
        for (role, _), result in zip(players, results):
            color = COLORS.get(role, (200, 200, 200))
            if result.valid:
                detected_frames += 1
                kp_conf_all.extend(result.scores.tolist())
                angle_counts.append(len(result.joint_angles))
                RTMPoseEstimator.draw_skeleton(frame, result, color_kpt=color, color_skel=color)

                # Label
                bbox = players_data[role]["bbox"]
                cx, cy = int((bbox[0] + bbox[2]) / 2), int(bbox[1]) - 5
                cv2.putText(frame, f"{role} conf={result.confidence:.2f}",
                            (cx - 30, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # Frame number overlay
        cv2.putText(frame, f"f{frame_idx}  {elapsed*1000:.1f}ms",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        writer.write(frame)
        processed += 1
        frame_idx += 1

        if processed % 25 == 0:
            print(f"  {processed}/{n} frames  avg {np.mean(frame_times):.1f}ms/frame")

    cap.release()
    writer.release()

    # Re-encode to H264
    h264_path = out_dir / "rtmpose_overlay_h264.mp4"
    import subprocess
    subprocess.run([
        "ffmpeg", "-y", "-i", str(out_path),
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-pix_fmt", "yuv420p", str(h264_path),
    ], check=True, capture_output=True)
    out_path.unlink()

    # Metrics
    n_player_frames = detected_frames + missing_frames
    metrics = {
        "video":           args.video,
        "frames_processed":processed,
        "frames_with_tracks": len(tracks),
        "detection_rate":  round(detected_frames / max(processed, 1), 3),
        "avg_frame_ms":    round(float(np.mean(frame_times)), 2) if frame_times else 0,
        "p50_frame_ms":    round(float(np.percentile(frame_times, 50)), 2) if frame_times else 0,
        "p95_frame_ms":    round(float(np.percentile(frame_times, 95)), 2) if frame_times else 0,
        "avg_kp_conf":     round(float(np.mean(kp_conf_all)), 3) if kp_conf_all else 0,
        "avg_joint_angles_per_frame": round(float(np.mean(angle_counts)), 1) if angle_counts else 0,
        "model":           args.model,
    }

    metrics_path = out_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print()
    print("=" * 55)
    print(f"  RTMPose Test Results — {args.video}")
    print("=" * 55)
    print(f"  Frames processed:       {processed}")
    print(f"  Detection rate:         {metrics['detection_rate']:.1%}")
    print(f"  Avg keypoint conf:      {metrics['avg_kp_conf']:.3f}")
    print(f"  Avg joint angles/frame: {metrics['avg_joint_angles_per_frame']:.1f}  (max=8)")
    print(f"  Avg latency:            {metrics['avg_frame_ms']:.1f}ms/frame")
    print(f"  P95 latency:            {metrics['p95_frame_ms']:.1f}ms/frame")
    print("=" * 55)
    print(f"  Video: {h264_path}")
    print(f"  Metrics: {metrics_path}")


if __name__ == "__main__":
    main()
