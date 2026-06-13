"""
compare_pose.py — Side-by-side comparison: RTMPose vs MediaPipe

Runs both estimators on the same frames and produces:
  1. output/comparison_grid.jpg  — 4×3 grid of sample frames, each split left=RTMPose / right=MediaPipe
  2. output/comparison.json      — per-frame metrics (detection rate, confidence, angle coverage)

Usage:
    conda run -n vjepa2 python experiments/exp007_rtmpose/compare_pose.py \\
        --video IMG_3525.mp4 \\
        --tracks phase1/output/IMG_3525_tracks_players.json \\
        --n-frames 200 \\
        --output experiments/exp007_rtmpose/output/
"""

import argparse
import json
import time
import sys
from pathlib import Path

import cv2
import numpy as np

PROLENS = Path(__file__).resolve().parent.parent.parent
EXP_DIR = Path(__file__).resolve().parent
MODEL_PATH = EXP_DIR / "models" / "rtmpose-l_body8_256x192.onnx"

sys.path.insert(0, str(PROLENS / "phase1"))
sys.path.insert(0, str(EXP_DIR))


def load_tracks(path: str) -> dict:
    with open(path) as f:
        data = json.load(f)
    frame_map = {}
    frames = data.get("frames", data.get("tracking", []))
    for entry in frames:
        fi = entry.get("frame_idx", entry.get("frame"))
        players_raw = entry.get("players", [])
        players = {}
        for p in players_raw:
            role = p.get("role")
            if role in ("near", "far") and p.get("bbox"):
                players[role] = p
        if players:
            frame_map[fi] = players
    return frame_map


class _FakePlayer:
    def __init__(self, bbox, track_id):
        self.bbox     = bbox
        self.track_id = track_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video",    required=True)
    ap.add_argument("--tracks",   required=True)
    ap.add_argument("--n-frames", type=int, default=200)
    ap.add_argument("--output",   default="experiments/exp007_rtmpose/output/")
    ap.add_argument("--model",    default=str(MODEL_PATH))
    ap.add_argument("--device",   default="cuda")
    args = ap.parse_args()

    out_dir = Path(PROLENS / args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ─── Load models ─────────────────────────────────────────────
    from rtmpose_estimator import RTMPoseEstimator
    import mediapipe as mp

    rtm = RTMPoseEstimator(model_path=args.model, device=args.device, conf_thresh=0.3)

    mp_pose_mod = mp.solutions.pose
    mediapipe_pose = mp_pose_mod.Pose(
        static_image_mode=True,
        model_complexity=1,
        min_detection_confidence=0.5,
        enable_segmentation=False,
    )
    print("[MediaPipe] Pose initialized (complexity=1)")

    # ─── Load tracks + video ─────────────────────────────────────
    tracks = load_tracks(str(PROLENS / args.tracks))
    cap    = cv2.VideoCapture(str(PROLENS / args.video))
    fps    = cap.get(cv2.CAP_PROP_FPS)
    W      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    n      = min(args.n_frames, total)

    print(f"Video: {args.video}  {W}×{H}  processing {n} frames")

    # ─── Stats collectors ─────────────────────────────────────────
    rtm_ms, mp_ms                     = [], []
    rtm_conf, mp_conf                 = [], []
    rtm_angles, mp_angles             = [], []
    rtm_detected, mp_detected         = 0, 0
    total_player_frames               = 0

    grid_frames = []  # store (rtm_frame, mp_frame) for grid

    frame_idx = 0
    processed = 0

    while processed < n:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx not in tracks:
            frame_idx += 1
            continue

        players_data = tracks[frame_idx]
        player_list  = []
        for role, p in players_data.items():
            player_list.append((role, _FakePlayer(p["bbox"], p.get("track_id", 0))))

        total_player_frames += len(player_list)

        # ── RTMPose ──
        t0 = time.perf_counter()
        rtm_results = rtm.estimate(frame, [fp for _, fp in player_list])
        rtm_ms.append((time.perf_counter() - t0) * 1000)

        rtm_frame = frame.copy()
        for (role, _), res in zip(player_list, rtm_results):
            color = (0, 255, 100) if role == "near" else (255, 180, 0)
            if res.valid:
                rtm_detected += 1
                rtm_conf.extend(res.scores.tolist())
                rtm_angles.append(len(res.joint_angles))
                RTMPoseEstimator.draw_skeleton(rtm_frame, res, color_kpt=color, color_skel=color)
        cv2.putText(rtm_frame, "RTMPose-l", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 2)

        # ── MediaPipe ──
        t0 = time.perf_counter()
        mp_frame = frame.copy()
        for role, player in player_list:
            bbox = player.bbox
            bw = bbox[2] - bbox[0]
            bh = bbox[3] - bbox[1]
            pad = 0.15
            x1 = max(0, int(bbox[0] - bw * pad))
            y1 = max(0, int(bbox[1] - bh * pad))
            x2 = min(W, int(bbox[2] + bw * pad))
            y2 = min(H, int(bbox[3] + bh * pad))
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            crop_rgb  = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            mp_result = mediapipe_pose.process(crop_rgb)
            if mp_result.pose_landmarks:
                mp_detected += 1
                lms = mp_result.pose_landmarks.landmark
                ch, cw = crop.shape[:2]
                vis_vals = [lm.visibility for lm in lms]
                mp_conf.extend(vis_vals)

                # Count angle coverage (landmarks with visibility > 0.3)
                vis_arr = np.array(vis_vals)
                high_vis = int((vis_arr > 0.3).sum())
                mp_angles.append(high_vis)

                # Draw landmarks (selected key joints only)
                color = (0, 255, 100) if role == "near" else (255, 180, 0)
                KEY_LM = [11,12,13,14,15,16,23,24,25,26,27,28]
                for i in KEY_LM:
                    lm = lms[i]
                    if lm.visibility > 0.3:
                        px = int(lm.x * cw) + x1
                        py = int(lm.y * ch) + y1
                        cv2.circle(mp_frame, (px, py), 5, color, -1)
                # Draw some edges
                MP_EDGES = [(11,13),(13,15),(12,14),(14,16),(11,12),(23,24),(11,23),(12,24),(23,25),(25,27),(24,26),(26,28)]
                for a, b in MP_EDGES:
                    la, lb = lms[a], lms[b]
                    if la.visibility > 0.3 and lb.visibility > 0.3:
                        pa = (int(la.x*cw)+x1, int(la.y*ch)+y1)
                        pb = (int(lb.x*cw)+x1, int(lb.y*ch)+y1)
                        cv2.line(mp_frame, pa, pb, color, 2)
        mp_ms.append((time.perf_counter() - t0) * 1000)
        cv2.putText(mp_frame, "MediaPipe", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 100, 0), 2)

        # Save some frames for grid
        if len(grid_frames) < 12 and processed % max(1, n//12) == 0:
            grid_frames.append((rtm_frame.copy(), mp_frame.copy()))

        processed += 1
        frame_idx += 1

        if processed % 50 == 0:
            print(f"  {processed}/{n}  RTM {np.mean(rtm_ms):.1f}ms  MP {np.mean(mp_ms):.1f}ms")

    cap.release()
    mediapipe_pose.close()

    # ─── Comparison grid ─────────────────────────────────────────
    THUMB_W, THUMB_H = 480, 270
    cols, rows = 4, min(3, len(grid_frames))
    grid_img = np.zeros((rows * THUMB_H, cols * THUMB_W, 3), dtype=np.uint8)

    for i, (rf, mf) in enumerate(grid_frames[:rows*2]):
        row = i // 2
        col_base = (i % 2) * 2
        for j, img in enumerate([rf, mf]):
            r = cv2.resize(img, (THUMB_W, THUMB_H))
            grid_img[row*THUMB_H:(row+1)*THUMB_H,
                     (col_base+j)*THUMB_W:(col_base+j+1)*THUMB_W] = r

    grid_path = out_dir / "comparison_grid.jpg"
    cv2.imwrite(str(grid_path), grid_img, [cv2.IMWRITE_JPEG_QUALITY, 90])

    # ─── Metrics ─────────────────────────────────────────────────
    comparison = {
        "video":          args.video,
        "frames_processed": processed,
        "total_player_frames": total_player_frames,
        "rtmpose": {
            "model": "RTMPose-l Body8 17kpt 256x192",
            "detection_rate":   round(rtm_detected / max(total_player_frames, 1), 3),
            "avg_kp_conf":      round(float(np.mean(rtm_conf)), 3) if rtm_conf else 0,
            "avg_angles_per_frame": round(float(np.mean(rtm_angles)), 1) if rtm_angles else 0,
            "avg_ms":           round(float(np.mean(rtm_ms)), 2) if rtm_ms else 0,
            "p50_ms":           round(float(np.percentile(rtm_ms, 50)), 2) if rtm_ms else 0,
            "p95_ms":           round(float(np.percentile(rtm_ms, 95)), 2) if rtm_ms else 0,
        },
        "mediapipe": {
            "model": "MediaPipe Pose complexity=1 (33 landmarks)",
            "detection_rate":   round(mp_detected / max(total_player_frames, 1), 3),
            "avg_kp_conf":      round(float(np.mean(mp_conf)), 3) if mp_conf else 0,
            "avg_high_vis_kps": round(float(np.mean(mp_angles)), 1) if mp_angles else 0,
            "avg_ms":           round(float(np.mean(mp_ms)), 2) if mp_ms else 0,
            "p50_ms":           round(float(np.percentile(mp_ms, 50)), 2) if mp_ms else 0,
            "p95_ms":           round(float(np.percentile(mp_ms, 95)), 2) if mp_ms else 0,
        },
    }

    comp_path = out_dir / "comparison.json"
    with open(comp_path, "w") as f:
        json.dump(comparison, f, indent=2)

    rtm = comparison["rtmpose"]
    mp_ = comparison["mediapipe"]
    winner_det   = "RTMPose" if rtm["detection_rate"] > mp_["detection_rate"] else "MediaPipe"
    winner_conf  = "RTMPose" if rtm["avg_kp_conf"]   > mp_["avg_kp_conf"]    else "MediaPipe"
    winner_speed = "RTMPose" if rtm["avg_ms"]         < mp_["avg_ms"]         else "MediaPipe"

    print()
    print("=" * 62)
    print("  Comparison: RTMPose-l  vs  MediaPipe")
    print(f"  {'Metric':<30} {'RTMPose':>12} {'MediaPipe':>12}")
    print(f"  {'-'*30} {'-'*12} {'-'*12}")
    print(f"  {'Detection rate':<30} {rtm['detection_rate']:>11.1%} {mp_['detection_rate']:>11.1%}  ← {winner_det}")
    print(f"  {'Avg keypoint confidence':<30} {rtm['avg_kp_conf']:>12.3f} {mp_['avg_kp_conf']:>12.3f}  ← {winner_conf}")
    print(f"  {'Avg joint angles / frame':<30} {rtm['avg_angles_per_frame']:>12.1f} {mp_['avg_high_vis_kps']:>12.1f}")
    print(f"  {'Avg latency (ms/frame)':<30} {rtm['avg_ms']:>12.1f} {mp_['avg_ms']:>12.1f}  ← {winner_speed}")
    print(f"  {'P95 latency (ms/frame)':<30} {rtm['p95_ms']:>12.1f} {mp_['p95_ms']:>12.1f}")
    print("=" * 62)
    print(f"\n  Grid:    {grid_path}")
    print(f"  Metrics: {comp_path}")


if __name__ == "__main__":
    main()
