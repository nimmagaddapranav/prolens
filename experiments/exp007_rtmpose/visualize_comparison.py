"""
visualize_comparison.py — Side-by-side RTMPose vs MediaPipe comparison video.

Layout (per frame, full 1920×1080 output):
  ┌──────────────────────┬──────────────────────┐
  │   RTMPose-l Body8    │   MediaPipe Pose     │
  │   (17 keypoints)     │   (33 landmarks)     │
  │                      │                      │
  │  NEAR  ——  cyan      │  NEAR  ——  cyan      │
  │  FAR   ——  magenta   │  FAR   ——  magenta   │
  │                      │                      │
  │  skeleton: colored   │  skeleton: colored   │
  │  bbox:     white     │  bbox:     white     │
  └──────────────────────┴──────────────────────┘

Color scheme:
  RTMPose  near player  keypoints = bright cyan     (0, 255, 255)
  RTMPose  near player  skeleton  = cyan            (0, 200, 200)
  RTMPose  far  player  keypoints = bright magenta  (255, 0, 255)
  RTMPose  far  player  skeleton  = magenta         (200, 0, 200)

  MediaPipe near player landmarks = bright cyan     (0, 255, 255)
  MediaPipe near player skeleton  = cyan            (0, 200, 200)
  MediaPipe far  player landmarks = bright magenta  (255, 0, 255)
  MediaPipe far  player skeleton  = magenta         (200, 0, 200)

  Panel headers: RTMPose = blue banner, MediaPipe = orange banner

Usage:
    conda run -n vjepa2 python experiments/exp007_rtmpose/visualize_comparison.py \\
        --video IMG_3525.mp4 \\
        --tracks phase1/output/IMG_3525_tracks_players.json \\
        --n-frames 300 \\
        --output experiments/exp007_rtmpose/output/
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROLENS  = Path(__file__).resolve().parent.parent.parent
EXP_DIR  = Path(__file__).resolve().parent
MODEL_PATH = EXP_DIR / "models" / "rtmpose-l_body8_256x192.onnx"

sys.path.insert(0, str(EXP_DIR))

# ─── MediaPipe skeleton edges (subset of COCO-style body joints) ─────────────
# MediaPipe landmark indices used for body
MP_BODY_EDGES = [
    (11, 13), (13, 15),   # left arm
    (12, 14), (14, 16),   # right arm
    (11, 12),             # shoulders
    (11, 23), (12, 24),   # torso sides
    (23, 24),             # hips
    (23, 25), (25, 27),   # left leg
    (24, 26), (26, 28),   # right leg
    (27, 29), (29, 31),   # left foot
    (28, 30), (30, 32),   # right foot
    (0, 11),  (0, 12),    # neck
]
MP_BODY_KPS = list({i for e in MP_BODY_EDGES for i in e})

# ─── Color palette ────────────────────────────────────────────────────────────
# Same role colors on both panels — makes cross-panel comparison easy
ROLE_COLORS = {
    "near": {
        "kpt":  (0,   255, 255),   # bright cyan
        "skel": (0,   180, 180),   # darker cyan for bones
        "bbox": (0,   255, 255),
    },
    "far": {
        "kpt":  (255,   0, 255),   # bright magenta
        "skel": (180,   0, 180),   # darker magenta for bones
        "bbox": (255,   0, 255),
    },
}
PANEL_HEADER_COLORS = {
    "rtm": (220, 130, 30),    # blue-ish BGR for RTMPose banner
    "mp":  (30,  130, 220),   # orange-ish BGR for MediaPipe banner
}


# ─── Helpers ──────────────────────────────────────────────────────────────────

def load_tracks(path: str) -> dict:
    with open(path) as f:
        data = json.load(f)
    frame_map = {}
    for entry in data.get("frames", []):
        fi = entry["frame_idx"]
        players = {}
        for p in entry.get("players", []):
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


def draw_bbox(img, bbox, color, label=""):
    x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 1)
    if label:
        cv2.putText(img, label, (x1, max(y1 - 4, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)


def draw_panel_header(img, title, subtitle, color, h=36):
    """Draw a colored banner at the top of a panel."""
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (img.shape[1], h), color, -1)
    cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)
    cv2.putText(img, title,    (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2, cv2.LINE_AA)
    cv2.putText(img, subtitle, (10, h -  5), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220,220,220), 1, cv2.LINE_AA)


def draw_rtmpose(img, result, role):
    """Draw RTMPose 17-keypoint skeleton on img."""
    from rtmpose_estimator import RTMPoseEstimator, SKELETON
    if not result.valid:
        return
    colors = ROLE_COLORS[role]
    RTMPoseEstimator.draw_skeleton(
        img, result,
        color_kpt=colors["kpt"],
        color_skel=colors["skel"],
        kpt_radius=6,
        skel_thickness=2,
        conf_thresh=0.3,
    )
    # Dot at each keypoint with score label (wrist + knee + shoulder only)
    LABEL_KPS = {9: "LW", 10: "RW", 13: "LK", 14: "RK", 5: "LS", 6: "RS"}
    for idx, lbl in LABEL_KPS.items():
        if result.scores[idx] >= 0.3:
            px = int(result.keypoints[idx, 0])
            py = int(result.keypoints[idx, 1])
            cv2.putText(img, lbl, (px + 5, py - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, colors["kpt"], 1, cv2.LINE_AA)


def draw_mediapipe(img, lms, crop_hw, offset_xy, role):
    """Draw MediaPipe landmarks + skeleton on img."""
    if lms is None:
        return
    colors = ROLE_COLORS[role]
    ch, cw = crop_hw
    ox, oy = offset_xy

    def px(lm):
        return (int(lm.x * cw) + ox, int(lm.y * ch) + oy)

    # Skeleton edges
    for a, b in MP_BODY_EDGES:
        la, lb = lms[a], lms[b]
        if la.visibility > 0.3 and lb.visibility > 0.3:
            cv2.line(img, px(la), px(lb), colors["skel"], 2, cv2.LINE_AA)

    # Keypoints
    for i in MP_BODY_KPS:
        lm = lms[i]
        if lm.visibility > 0.3:
            cv2.circle(img, px(lm), 5, colors["kpt"], -1, cv2.LINE_AA)

    # Label key joints
    LABEL_MAP = {15: "LW", 16: "RW", 25: "LK", 26: "RK", 11: "LS", 12: "RS"}
    for idx, lbl in LABEL_MAP.items():
        lm = lms[idx]
        if lm.visibility > 0.3:
            p = px(lm)
            cv2.putText(img, lbl, (p[0] + 5, p[1] - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, colors["kpt"], 1, cv2.LINE_AA)


def draw_stats_bar(img, role, conf, n_angles, model_label, W):
    """Draw small per-player stats line at the bottom of a panel."""
    y_base = img.shape[0] - 8
    role_color = ROLE_COLORS[role]["kpt"]
    txt = f"{role.upper()}  conf={conf:.2f}  angles={n_angles}"
    x = 10 if role == "near" else W // 2 + 10
    cv2.putText(img, txt, (x, y_base),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, role_color, 1, cv2.LINE_AA)


def draw_divider(img):
    """Draw a vertical dividing line between panels."""
    h, w = img.shape[:2]
    mid = w // 2
    cv2.line(img, (mid, 0), (mid, h), (60, 60, 60), 2)


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video",    required=True)
    ap.add_argument("--tracks",   required=True)
    ap.add_argument("--n-frames", type=int, default=300)
    ap.add_argument("--output",   default="experiments/exp007_rtmpose/output/")
    ap.add_argument("--model",    default=str(MODEL_PATH))
    ap.add_argument("--device",   default="cuda")
    args = ap.parse_args()

    out_dir = Path(PROLENS / args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load models ───────────────────────────────────────────────
    from rtmpose_estimator import RTMPoseEstimator
    import mediapipe as mp

    rtm = RTMPoseEstimator(model_path=args.model, device=args.device, conf_thresh=0.3)

    mp_pose = mp.solutions.pose.Pose(
        static_image_mode=True,
        model_complexity=1,
        min_detection_confidence=0.5,
        enable_segmentation=False,
    )

    # ── Load tracks + open video ──────────────────────────────────
    tracks = load_tracks(str(PROLENS / args.tracks))
    cap    = cv2.VideoCapture(str(PROLENS / args.video))
    fps    = cap.get(cv2.CAP_PROP_FPS)
    W      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    n      = min(args.n_frames, total)

    print(f"Video: {args.video}  {W}×{H}  {fps:.1f}fps  |  processing {n} frames")

    # Output: two panels side by side → full original resolution
    # Each panel = W/2 × H, stacked horizontally = W × H
    PW = W // 2   # panel width (960 for 1920-wide)
    out_path  = out_dir / "comparison_video.mp4"
    h264_path = out_dir / "comparison_video_h264.mp4"
    fourcc    = cv2.VideoWriter_fourcc(*"mp4v")
    writer    = cv2.VideoWriter(str(out_path), fourcc, fps, (W, H))

    frame_idx = 0
    processed = 0
    rtm_times, mp_times = [], []

    while processed < n:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx not in tracks:
            # Write black frame pair with just the headers
            canvas = np.zeros((H, W, 3), dtype=np.uint8)
            left  = canvas[:, :PW]
            right = canvas[:, PW:]
            cv2.resize(frame, (PW, H), dst=left)
            cv2.resize(frame, (PW, H), dst=right)
            writer.write(canvas)
            frame_idx += 1
            continue

        players_data = tracks[frame_idx]

        # Build player list
        player_list = []
        for role, p in players_data.items():
            player_list.append((role, _FakePlayer(p["bbox"], p.get("track_id", 0))))

        # ── RTMPose inference ─────────────────────────────────────
        t0 = time.perf_counter()
        rtm_results = rtm.estimate(frame, [fp for _, fp in player_list])
        rtm_times.append((time.perf_counter() - t0) * 1000)

        # ── MediaPipe inference ───────────────────────────────────
        t0 = time.perf_counter()
        mp_results = {}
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
            r = mp_pose.process(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            if r.pose_landmarks:
                mp_results[role] = {
                    "lms":       r.pose_landmarks.landmark,
                    "crop_hw":   crop.shape[:2],
                    "offset_xy": (x1, y1),
                }
        mp_times.append((time.perf_counter() - t0) * 1000)

        # ── Build output frame ────────────────────────────────────
        # Left panel = RTMPose, Right panel = MediaPipe
        left_frame  = cv2.resize(frame, (PW, H))
        right_frame = cv2.resize(frame, (PW, H))
        scale_x = PW / W
        scale_y = H  / H

        # Draw RTMPose on left
        for (role, player), result in zip(player_list, rtm_results):
            if result.valid:
                # Scale keypoints + bbox to panel size
                scaled_result = _scale_rtm_result(result, scale_x, scale_y)
                draw_rtmpose(left_frame, scaled_result, role)
            # Draw bbox
            bbox = player.bbox
            sbbox = [bbox[0]*scale_x, bbox[1]*scale_y, bbox[2]*scale_x, bbox[3]*scale_y]
            conf_str = f"{result.confidence:.2f}" if result.valid else "–"
            draw_bbox(left_frame, sbbox, ROLE_COLORS[role]["bbox"],
                      label=f"{role} {conf_str}")
            if result.valid:
                draw_stats_bar(left_frame, role, result.confidence,
                               len(result.joint_angles), "RTM", PW)

        # Draw MediaPipe on right
        for role, player in player_list:
            mp_r = mp_results.get(role)
            bbox = player.bbox
            sbbox = [bbox[0]*scale_x, bbox[1]*scale_y, bbox[2]*scale_x, bbox[3]*scale_y]
            if mp_r:
                # Scale crop offset + landmarks to panel size
                ox_s = int(mp_r["offset_xy"][0] * scale_x)
                oy_s = int(mp_r["offset_xy"][1] * scale_y)
                ch_s = int(mp_r["crop_hw"][0] * scale_y)
                cw_s = int(mp_r["crop_hw"][1] * scale_x)
                draw_mediapipe(right_frame, mp_r["lms"], (ch_s, cw_s), (ox_s, oy_s), role)
                vis_vals = [lm.visibility for lm in mp_r["lms"]]
                mean_vis = float(np.mean(vis_vals))
                n_high   = int(sum(v > 0.3 for v in vis_vals))
                draw_bbox(right_frame, sbbox, ROLE_COLORS[role]["bbox"],
                          label=f"{role} {mean_vis:.2f}")
                draw_stats_bar(right_frame, role, mean_vis, n_high, "MP", PW)
            else:
                draw_bbox(right_frame, sbbox, (80, 80, 80), label=f"{role} –")

        # Panel headers
        rtm_ms_str = f"{rtm_times[-1]:.1f}ms" if rtm_times else ""
        mp_ms_str  = f"{mp_times[-1]:.1f}ms"  if mp_times  else ""
        draw_panel_header(left_frame,
                          "RTMPose-l  Body8  17kpt",
                          f"256×192  ONNX/CUDA  {rtm_ms_str}",
                          PANEL_HEADER_COLORS["rtm"])
        draw_panel_header(right_frame,
                          "MediaPipe  Pose  33lm",
                          f"complexity=1  CPU  {mp_ms_str}",
                          PANEL_HEADER_COLORS["mp"])

        # Frame counter (bottom-right of left panel)
        cv2.putText(left_frame, f"f{frame_idx}",
                    (PW - 70, H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180,180,180), 1)

        # Stitch + write
        canvas = np.concatenate([left_frame, right_frame], axis=1)
        draw_divider(canvas)
        writer.write(canvas)

        processed += 1
        frame_idx += 1

        if processed % 50 == 0:
            rtm_avg = np.mean(rtm_times)
            mp_avg  = np.mean(mp_times)
            print(f"  {processed}/{n}  RTM {rtm_avg:.1f}ms  MP {mp_avg:.1f}ms")

    cap.release()
    writer.release()
    mp_pose.close()

    # H264 re-encode
    import subprocess
    subprocess.run([
        "ffmpeg", "-y", "-i", str(out_path),
        "-c:v", "libx264", "-preset", "fast", "-crf", "20",
        "-pix_fmt", "yuv420p", str(h264_path),
    ], check=True, capture_output=True)
    out_path.unlink()

    print()
    print("=" * 60)
    print(f"  Comparison video: {h264_path}")
    print(f"  Frames: {processed}  |  RTM avg {np.mean(rtm_times):.1f}ms  MP avg {np.mean(mp_times):.1f}ms")
    print(f"  Speed-up: {np.mean(mp_times)/np.mean(rtm_times):.1f}×  faster with RTMPose")
    print("=" * 60)


def _scale_rtm_result(result, sx, sy):
    """Return a shallow copy of RTMPoseResult with keypoints scaled by (sx, sy)."""
    from rtmpose_estimator import RTMPoseResult
    scaled = RTMPoseResult(
        track_id    = result.track_id,
        keypoints   = result.keypoints.copy(),
        scores      = result.scores,
        joint_angles= result.joint_angles,
        body_angles = result.body_angles,
        confidence  = result.confidence,
        valid       = result.valid,
    )
    scaled.keypoints[:, 0] *= sx
    scaled.keypoints[:, 1] *= sy
    return scaled


if __name__ == "__main__":
    main()
