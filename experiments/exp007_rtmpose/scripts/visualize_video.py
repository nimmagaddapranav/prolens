"""
visualize_video.py — Skeleton + feature dashboard overlay for IMG_3525.

Left half:  original frame with RTMPose skeleton (arms=red, legs=blue, torso=green)
Right half: live dashboard — label, wrist vel gauge, elbow arc, mini court, visible

Output: output/IMG_3525_features_overlay.mp4 (H264, 30fps)
"""

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

EXP       = Path(__file__).parent.parent
VIDEO_IN  = Path("/home/ubuntu/vjepa2/prolens/phase1/IMG_3525.mp4")
RTM_F     = EXP / "output/IMG_3525_rtmpose_all_frames.json"
FEAT_F    = EXP / "output/IMG_3525_features.npy"
LABELS_F  = EXP / "output/IMG_3525_frame_labels.json"
OUT_RAW   = EXP / "output/IMG_3525_features_overlay_raw.mp4"
OUT_H264  = EXP / "output/IMG_3525_features_overlay.mp4"

TOTAL = 1529

# ── Colour palette ────────────────────────────────────────────────────────────
LABEL_COLORS = {
    "break":       (100, 100, 100),
    "rally":       (180, 180, 60),
    "low_serve":   (80,  200, 200),
    "high_serve":  (80,  220, 180),
    "flick_serve": (50,  180, 255),
    "drive_serve": (30,  150, 255),
    "clear":       (100, 230, 100),
    "smash":       (50,   50, 240),
    "drop":        (180,  80, 200),
    "net_shot":    (80,  220,  80),
    "net_kill":    (50,  200,  60),
    "lift":        (230, 160,  50),
    "drive":       (200, 200,  50),
    "block":       (200, 120,  50),
}

# COCO 17 skeleton edges grouped by body part
SKELETON_GROUPS = {
    "torso": [(5, 6), (5, 11), (6, 12), (11, 12)],               # green
    "arms":  [(5, 7), (7, 9), (6, 8), (8, 10)],                  # red
    "legs":  [(11, 13), (13, 15), (12, 14), (14, 16)],           # blue
    "head":  [(0, 1), (0, 2), (1, 3), (2, 4), (0, 5), (0, 6)],  # yellow
}
SKEL_COLORS = {"torso": (80, 200, 80), "arms": (80, 80, 240),
               "legs": (240, 100, 80), "head": (80, 200, 240)}
KP_COLOR = (255, 255, 255)

# Feature channel indices (near player)
RW_VX     = 34 + 10 * 2
RW_VY     = RW_VX + 1
RE_ANGLE  = 102
WSH_RATIO = 108
NEAR_CY   = 112
NEAR_CX   = 111
FAR_CY    = 113 + 112
FAR_CX    = 113 + 111
NEAR_VIS  = 110
FAR_VIS   = 113 + 110


def draw_skeleton(canvas, kpts, x_scale=1.0, color_near=True):
    """Draw COCO-17 skeleton. kpts=[[x,y,c]×17] in full-frame coords.
    x_scale: multiply x before drawing (use PW/W when panel is half-width)."""
    if kpts is None:
        return
    kp = np.array(kpts)
    for group, edges in SKELETON_GROUPS.items():
        col = SKEL_COLORS[group]
        for a, b in edges:
            if kp[a, 2] > 0.3 and kp[b, 2] > 0.3:
                p1 = (int(kp[a, 0] * x_scale), int(kp[a, 1]))
                p2 = (int(kp[b, 0] * x_scale), int(kp[b, 1]))
                cv2.line(canvas, p1, p2, col, 2, cv2.LINE_AA)
    for i in range(17):
        if kp[i, 2] > 0.3:
            cx, cy = int(kp[i, 0] * x_scale), int(kp[i, 1])
            cv2.circle(canvas, (cx, cy), 4, KP_COLOR, -1, cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), 4, SKEL_COLORS["arms"], 1, cv2.LINE_AA)


def draw_gauge(canvas, x, y, w, h, value, vmin, vmax, label, color):
    """Horizontal bar gauge."""
    cv2.rectangle(canvas, (x, y), (x + w, y + h), (40, 40, 40), -1)
    cv2.rectangle(canvas, (x, y), (x + w, y + h), (80, 80, 80), 1)
    ratio = np.clip((value - vmin) / (vmax - vmin + 1e-9), 0, 1)
    fill_w = int(w * ratio)
    if fill_w > 0:
        cv2.rectangle(canvas, (x, y), (x + fill_w, y + h), color, -1)
    cv2.putText(canvas, f"{label}: {value:.2f}", (x + 4, y + h - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (220, 220, 220), 1, cv2.LINE_AA)


def draw_angle_arc(canvas, cx, cy, r, angle_deg, label, color):
    """Draw an arc representing a joint angle."""
    cv2.circle(canvas, (cx, cy), r, (60, 60, 60), 2)
    if angle_deg > 0:
        start_angle = -90
        end_angle   = -90 + angle_deg
        cv2.ellipse(canvas, (cx, cy), (r, r), 0,
                    start_angle, end_angle, color, 3)
    cv2.putText(canvas, f"{label}", (cx - r - 5, cy + r + 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"{angle_deg:.0f}°", (cx - 18, cy + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (220, 220, 220), 1, cv2.LINE_AA)


def draw_mini_court(canvas, x, y, w, h, near_cx, near_cy, far_cx, far_cy,
                    near_vis, far_vis):
    """Draw a top-down mini badminton court with player dots.
    Orientation: near baseline at BOTTOM (camera perspective).
      court_y=0    → canvas bottom (y+h)
      court_y=13.4 → canvas top    (y)
    """
    COURT_LEN = 13.4
    COURT_W   = 6.1

    # Court background
    cv2.rectangle(canvas, (x, y), (x + w, y + h), (20, 60, 20), -1)
    cv2.rectangle(canvas, (x, y), (x + w, y + h), (80, 150, 80), 1)

    def court_to_canvas(cx, cy):
        # Clamp to court bounds
        cx = np.clip(cx, 0.0, COURT_W)
        cy = np.clip(cy, 0.0, COURT_LEN)
        px = int(x + cx / COURT_W * w)
        py = int(y + h - cy / COURT_LEN * h)   # flip: cy=0 → bottom
        return px, py

    # Net line (cy=6.7)
    net_y = int(y + h - (6.7 / COURT_LEN) * h)
    cv2.line(canvas, (x, net_y), (x + w, net_y), (200, 200, 100), 1)

    # Service lines
    for cy_m in [0.76, 4.72, 8.68, 12.64]:
        ly = int(y + h - (cy_m / COURT_LEN) * h)
        cv2.line(canvas, (x, ly), (x + w, ly), (60, 100, 60), 1)

    # Player dots (only draw if visible)
    if near_vis > 0:
        px, py_ = court_to_canvas(near_cx, near_cy)
        cv2.circle(canvas, (px, py_), 5, (0, 220, 220), -1)   # cyan = near
    if far_vis > 0:
        px, py_ = court_to_canvas(far_cx, far_cy)
        cv2.circle(canvas, (px, py_), 5, (220, 100, 220), -1)  # magenta = far

    # Labels: NEAR at bottom, FAR at top
    cv2.putText(canvas, "NEAR", (x + 2, y + h - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.28, (0, 220, 220), 1)
    cv2.putText(canvas, "FAR", (x + 2, y + 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.28, (220, 100, 220), 1)


def main():
    print("Loading data...")
    with open(RTM_F) as f:
        rtm_frames = {fr["frame_idx"]: fr for fr in json.load(f)["frames"]}
    feats  = np.load(FEAT_F)
    with open(LABELS_F) as f:
        labels = json.load(f)["labels"]

    # Pre-compute wrist_vel range for gauge scaling
    wv_all = np.sqrt(feats[:, RW_VX]**2 + feats[:, RW_VY]**2)
    wv_max = float(np.percentile(wv_all, 98))

    cap = cv2.VideoCapture(str(VIDEO_IN))
    W   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    FPS = cap.get(cv2.CAP_PROP_FPS)

    # Canvas: half-width left panel + fixed 480px right dashboard
    PW  = W // 2          # left panel width
    DW  = 480             # dashboard width
    OUT_W = PW + DW
    OUT_H = H

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(OUT_RAW), fourcc, FPS, (OUT_W, OUT_H))

    print(f"Processing {TOTAL} frames → {OUT_W}×{OUT_H} @ {FPS}fps")

    for fidx in range(TOTAL):
        ok, frame = cap.read()
        if not ok:
            break

        # ── Canvas ─────────────────────────────────────────────────────────
        canvas = np.zeros((OUT_H, OUT_W, 3), dtype=np.uint8)

        # Left panel: downscale original frame to PW wide
        left = cv2.resize(frame, (PW, H))
        canvas[:, :PW] = left

        # Draw skeletons on left panel
        fr_data = rtm_frames.get(fidx, {})
        x_scale = PW / W
        for role in ("near", "far"):
            pd = fr_data.get("players", {}).get(role, {})
            kpts = pd.get("keypoints")
            draw_skeleton(canvas, kpts, x_scale=x_scale)

        # Divider
        cv2.line(canvas, (PW, 0), (PW, OUT_H), (80, 80, 80), 1)

        # ── Right dashboard ─────────────────────────────────────────────────
        DX = PW + 10    # dashboard x start (with margin)
        feat = feats[fidx]
        label = labels[fidx]
        label_color = LABEL_COLORS.get(label, (200, 200, 200))

        # Frame counter + label header
        cv2.rectangle(canvas, (PW, 0), (OUT_W, 60), (20, 20, 40), -1)
        cv2.putText(canvas, f"Frame {fidx:04d}", (DX, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 160, 160), 1, cv2.LINE_AA)
        cv2.putText(canvas, label.upper(), (DX, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, label_color, 2, cv2.LINE_AA)

        # Wrist velocity gauge
        wv = float(np.sqrt(feat[RW_VX]**2 + feat[RW_VY]**2))
        draw_gauge(canvas, DX, 75, DW - 20, 22, wv, 0, wv_max,
                   "Near RWrist vel", (80, 80, 230))

        # Wrist-shoulder height ratio gauge
        wsh = float(feat[WSH_RATIO])
        draw_gauge(canvas, DX, 108, DW - 20, 22, wsh, -0.5, 0.8,
                   "Wrist-shoulder ratio", (230, 160, 50))

        # Elbow angle arc
        ea = float(feat[RE_ANGLE])
        draw_angle_arc(canvas, DX + 45, 220, 40, min(ea, 180),
                       "R-elbow", (80, 140, 240))

        # Visible indicators
        n_vis = feat[NEAR_VIS] > 0
        f_vis = feat[FAR_VIS]  > 0
        for i, (name, vis, col) in enumerate([
            ("NEAR", n_vis, (0, 220, 220)),
            ("FAR",  f_vis, (220, 100, 220)),
        ]):
            dot_col = col if vis else (40, 40, 40)
            dot_x = DX + 160 + i * 120
            dot_y = 200
            cv2.circle(canvas, (dot_x, dot_y), 18, dot_col, -1)
            cv2.putText(canvas, name, (dot_x - 18, dot_y + 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, col if vis else (80, 80, 80),
                        1, cv2.LINE_AA)

        # Mini court
        court_margin = 15
        court_h_px = 300
        court_w_px = int(court_h_px * 6.1 / 13.4)
        court_x = DX + (DW - 20 - court_w_px) // 2
        court_y = 280
        draw_mini_court(
            canvas, court_x, court_y, court_w_px, court_h_px,
            float(feat[NEAR_CX]), float(feat[NEAR_CY]),
            float(feat[FAR_CX]),  float(feat[FAR_CY]),
            float(feat[NEAR_VIS]), float(feat[FAR_VIS]),
        )

        # Label colour stripe on right edge
        cv2.rectangle(canvas, (OUT_W - 8, 0), (OUT_W, OUT_H), label_color, -1)

        writer.write(canvas)

        if fidx % 300 == 0 and fidx > 0:
            print(f"  {fidx}/{TOTAL} frames written...")

    cap.release()
    writer.release()
    print(f"Raw video → {OUT_RAW}")

    # ── H264 re-encode ────────────────────────────────────────────────────────
    if OUT_H264.exists():
        OUT_H264.unlink()
    cmd = [
        "ffmpeg", "-y", "-i", str(OUT_RAW),
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-movflags", "+faststart", str(OUT_H264),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    OUT_RAW.unlink()
    size_mb = OUT_H264.stat().st_size / 1e6
    print(f"H264 → {OUT_H264}  ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
