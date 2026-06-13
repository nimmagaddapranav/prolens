"""
visualize_predictions.py — Generic overlay video: skeleton + GT vs predicted labels.

Usage:
  python scripts/visualize_predictions.py \
      --video   <path/to/source.mp4> \
      --rtmpose <path/to/rtmpose_all_frames.json> \
      --feats   <path/to/features.npy> \
      --preds   <path/to/predictions.json> \
      --out     <path/to/output.mp4>

  # matchSaiPushkar example:
  python scripts/visualize_predictions.py \
      --video   /home/ubuntu/vjepa2/prolens/inputVideos/matchSaiPushkar/matchSaiPushkar.mp4 \
      --rtmpose output/matchSaiPushkar_rtmpose_all_frames.json \
      --feats   output/matchSaiPushkar_features.npy \
      --preds   output/ms_tcn_merged_predictions_v3.json \
      --out     output/matchSaiPushkar_predictions.mp4

Dashboard (right panel):
  - Frame index + running accuracy
  - GT label  (coloured)
  - PRED label (green = correct, red = wrong) + match stripe on right edge
  - Wrist velocity gauge
  - Wrist-shoulder ratio gauge
  - Near/far visibility dots
  - Mini court with player positions
"""

import argparse
import subprocess
import tempfile
from pathlib import Path

import cv2
import json
import numpy as np

# ── Feature-vector indices (254-channel layout from compute_features.py) ─────
# Per-player block = 113 channels: near first, far = near + 113
_NEAR = 0
_FAR  = 113

# Within a player block:
_COURT_X   = 111
_COURT_Y   = 112
_VISIBLE    = 110
_RW_VX     = 34 + 10 * 2   # right wrist velocity x  (idx 54)
_RW_VY     = _RW_VX + 1    # right wrist velocity y  (idx 55)
_WSH_RATIO = 108            # wrist-above-shoulder ratio

NEAR_CX  = _NEAR + _COURT_X
NEAR_CY  = _NEAR + _COURT_Y
NEAR_VIS = _NEAR + _VISIBLE
FAR_CX   = _FAR  + _COURT_X
FAR_CY   = _FAR  + _COURT_Y
FAR_VIS  = _FAR  + _VISIBLE
RW_VX    = _NEAR + _RW_VX
RW_VY    = _NEAR + _RW_VY
WSH_RATIO= _NEAR + _WSH_RATIO

# ── Colours ───────────────────────────────────────────────────────────────────
LABEL_COLORS = {
    "break":       (100, 100, 100),  "rally":       (180, 180,  60),
    "low_serve":   ( 80, 200, 200),  "high_serve":  ( 80, 220, 180),
    "flick_serve": ( 50, 180, 255),  "drive_serve": ( 30, 150, 255),
    "clear":       (100, 230, 100),  "smash":       ( 50,  50, 240),
    "drop":        (180,  80, 200),  "net_shot":    ( 80, 220,  80),
    "net_kill":    ( 50, 200,  60),  "lift":        (230, 160,  50),
    "drive":       (200, 200,  50),  "block":       (200, 120,  50),
}
SKELETON_GROUPS = {
    "torso": [(5,6),(5,11),(6,12),(11,12)],
    "arms":  [(5,7),(7,9),(6,8),(8,10)],
    "legs":  [(11,13),(13,15),(12,14),(14,16)],
    "head":  [(0,1),(0,2),(1,3),(2,4),(0,5),(0,6)],
}
SKEL_COLORS = {
    "torso": (80, 200,  80),
    "arms":  (80,  80, 240),
    "legs":  (240, 100,  80),
    "head":  (80, 200, 240),
}


# ── Drawing helpers ───────────────────────────────────────────────────────────

def draw_skeleton(canvas, kpts, x_scale=1.0):
    if kpts is None:
        return
    kp = np.array(kpts)
    for group, edges in SKELETON_GROUPS.items():
        col = SKEL_COLORS[group]
        for a, b in edges:
            if kp[a, 2] > 0.3 and kp[b, 2] > 0.3:
                cv2.line(canvas,
                         (int(kp[a, 0] * x_scale), int(kp[a, 1])),
                         (int(kp[b, 0] * x_scale), int(kp[b, 1])),
                         col, 2, cv2.LINE_AA)
    for i in range(17):
        if kp[i, 2] > 0.3:
            cv2.circle(canvas, (int(kp[i, 0] * x_scale), int(kp[i, 1])),
                       4, (255, 255, 255), -1, cv2.LINE_AA)


def draw_gauge(canvas, x, y, w, h, value, vmin, vmax, label, color):
    cv2.rectangle(canvas, (x, y), (x + w, y + h), (40, 40, 40), -1)
    cv2.rectangle(canvas, (x, y), (x + w, y + h), (80, 80, 80), 1)
    ratio   = float(np.clip((value - vmin) / (vmax - vmin + 1e-9), 0, 1))
    fill_w  = int(w * ratio)
    if fill_w > 0:
        cv2.rectangle(canvas, (x, y), (x + fill_w, y + h), color, -1)
    cv2.putText(canvas, f"{label}: {value:.2f}", (x + 4, y + h - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (220, 220, 220), 1, cv2.LINE_AA)


def draw_mini_court(canvas, x, y, w, h,
                    near_cx, near_cy, far_cx, far_cy, near_vis, far_vis):
    COURT_LEN = 13.4
    COURT_W   = 6.1
    cv2.rectangle(canvas, (x, y), (x + w, y + h), (20, 60, 20), -1)
    cv2.rectangle(canvas, (x, y), (x + w, y + h), (80, 150, 80), 1)

    def c2px(cx, cy):
        cx = float(np.clip(cx, 0, COURT_W))
        cy = float(np.clip(cy, 0, COURT_LEN))
        return int(x + cx / COURT_W * w), int(y + h - cy / COURT_LEN * h)

    net_y = int(y + h - (6.7 / COURT_LEN) * h)
    cv2.line(canvas, (x, net_y), (x + w, net_y), (200, 200, 100), 1)
    for cy_m in [0.76, 4.72, 8.68, 12.64]:
        ly = int(y + h - (cy_m / COURT_LEN) * h)
        cv2.line(canvas, (x, ly), (x + w, ly), (60, 100, 60), 1)

    if near_vis > 0:
        cv2.circle(canvas, c2px(near_cx, near_cy), 5, (0, 220, 220), -1)
    if far_vis > 0:
        cv2.circle(canvas, c2px(far_cx, far_cy),  5, (220, 100, 220), -1)

    cv2.putText(canvas, "NEAR", (x + 2, y + h - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.28, (0, 220, 220), 1)
    cv2.putText(canvas, "FAR",  (x + 2, y + 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.28, (220, 100, 220), 1)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Overlay GT vs predicted labels on video.")
    ap.add_argument("--video",   required=True, help="Source .mp4")
    ap.add_argument("--rtmpose", required=True, help="rtmpose_all_frames.json")
    ap.add_argument("--feats",   required=True, help="features.npy  (T×254)")
    ap.add_argument("--preds",   required=True, help="predictions JSON with ground_truth + predictions lists")
    ap.add_argument("--out",     required=True, help="Output .mp4 (H264)")
    ap.add_argument("--start",   type=int, default=0,    help="Start frame (default: 0)")
    ap.add_argument("--end",     type=int, default=None, help="End frame exclusive (default: all)")
    args = ap.parse_args()

    video_path = Path(args.video)
    out_path   = Path(args.out)

    print("Loading data...")
    with open(args.rtmpose) as f:
        rtm_raw = json.load(f)
    rtm_frames = {fr["frame_idx"]: fr for fr in rtm_raw["frames"]}

    feats = np.load(args.feats)

    with open(args.preds) as f:
        pred_data = json.load(f)
    gt_labels   = pred_data["ground_truth"]
    pred_labels = pred_data["predictions"]

    total_frames = len(gt_labels)
    start = args.start
    end   = args.end if args.end is not None else total_frames
    print(f"Frames {start}–{end-1}  ({end - start} total)")

    # Wrist velocity normalisation over the whole video
    wv_all = np.sqrt(feats[:, RW_VX] ** 2 + feats[:, RW_VY] ** 2)
    wv_max = float(np.percentile(wv_all, 98)) or 1.0

    cap = cv2.VideoCapture(str(video_path))
    W   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    FPS = cap.get(cv2.CAP_PROP_FPS)

    PW    = W // 2   # video panel (half-width to leave room for dashboard)
    DW    = 480      # dashboard width
    OUT_W = PW + DW
    OUT_H = H

    # Write to a temp raw file first, then re-encode to H264 with ffmpeg
    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp_path = Path(tmp.name)
    tmp.close()

    writer = cv2.VideoWriter(str(tmp_path), cv2.VideoWriter_fourcc(*"mp4v"),
                             FPS, (OUT_W, OUT_H))
    print(f"Rendering {OUT_W}×{OUT_H} @ {FPS:.0f}fps ...")

    # Seek to start frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)

    correct_total = wrong_total = 0

    for fidx in range(start, end):
        ok, frame = cap.read()
        if not ok:
            break

        canvas = np.zeros((OUT_H, OUT_W, 3), dtype=np.uint8)
        canvas[:, :PW] = cv2.resize(frame, (PW, H))

        # ── Skeletons ─────────────────────────────────────────────────────────
        x_scale = PW / W
        fr_data = rtm_frames.get(fidx, {})
        for role in ("near", "far"):
            kpts = fr_data.get("players", {}).get(role, {}).get("keypoints")
            draw_skeleton(canvas, kpts, x_scale=x_scale)

        cv2.line(canvas, (PW, 0), (PW, OUT_H), (80, 80, 80), 1)

        # ── Dashboard ─────────────────────────────────────────────────────────
        DX = PW + 10
        feat     = feats[fidx]
        gt_lbl   = gt_labels[fidx]
        pred_lbl = pred_labels[fidx]
        correct  = (gt_lbl == pred_lbl)
        correct_total += int(correct)
        wrong_total   += int(not correct)
        run_acc = correct_total / (correct_total + wrong_total)

        gt_color   = LABEL_COLORS.get(gt_lbl,   (200, 200, 200))
        pred_color = (0, 210, 80) if correct else (50, 50, 220)

        # Header block
        cv2.rectangle(canvas, (PW, 0), (OUT_W, 80), (20, 20, 40), -1)
        cv2.putText(canvas, f"Frame {fidx:05d}", (DX, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (140, 140, 140), 1, cv2.LINE_AA)

        # GT / PRED labels
        cv2.putText(canvas, f"GT:   {gt_lbl.upper()}", (DX, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, gt_color, 2, cv2.LINE_AA)
        cv2.putText(canvas, f"PRED: {pred_lbl.upper()}", (DX, 72),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, pred_color, 2, cv2.LINE_AA)

        # Running accuracy
        cv2.putText(canvas, f"acc: {run_acc:.2%}", (OUT_W - 105, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 160, 160), 1, cv2.LINE_AA)

        # Correct/wrong stripe on right edge
        stripe_col = (0, 180, 60) if correct else (40, 40, 200)
        cv2.rectangle(canvas, (OUT_W - 8, 0), (OUT_W, OUT_H), stripe_col, -1)

        # Wrist velocity gauge
        wv = float(np.sqrt(feat[RW_VX] ** 2 + feat[RW_VY] ** 2))
        draw_gauge(canvas, DX, 92,  DW - 20, 20, wv,  0, wv_max, "Wrist vel",   (80, 80, 230))

        # Wrist-shoulder ratio gauge
        wsh = float(feat[WSH_RATIO])
        draw_gauge(canvas, DX, 122, DW - 20, 20, wsh, -0.5, 0.8, "Wrist-shldr", (230, 160, 50))

        # Visibility dots
        n_vis = feat[NEAR_VIS] > 0
        f_vis = feat[FAR_VIS]  > 0
        for i, (name, vis, col) in enumerate([("NEAR", n_vis, (0, 220, 220)),
                                              ("FAR",  f_vis, (220, 100, 220))]):
            dot_col = col if vis else (40, 40, 40)
            cx_ = DX + 60 + i * 120
            cy_ = 175
            cv2.circle(canvas, (cx_, cy_), 15, dot_col, -1)
            cv2.putText(canvas, name, (cx_ - 18, cy_ + 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                        col if vis else (80, 80, 80), 1, cv2.LINE_AA)

        # Mini court
        court_h_px = 260
        court_w_px = int(court_h_px * 6.1 / 13.4)
        court_x = DX + (DW - 20 - court_w_px) // 2
        court_y = 210
        draw_mini_court(canvas, court_x, court_y, court_w_px, court_h_px,
                        float(feat[NEAR_CX]), float(feat[NEAR_CY]),
                        float(feat[FAR_CX]),  float(feat[FAR_CY]),
                        float(feat[NEAR_VIS]), float(feat[FAR_VIS]))

        writer.write(canvas)

        if fidx % 500 == 0 and fidx > start:
            print(f"  {fidx - start}/{end - start}  running_acc={run_acc:.2%}")

    cap.release()
    writer.release()

    # Re-encode to H264 with ffmpeg (single pass, no double-encode)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(tmp_path),
         "-c:v", "libx264", "-preset", "fast", "-crf", "23",
         "-movflags", "+faststart", str(out_path)],
        check=True, capture_output=True,
    )
    tmp_path.unlink()

    final_acc = correct_total / max(correct_total + wrong_total, 1)
    print(f"Saved → {out_path}  ({out_path.stat().st_size / 1e6:.1f} MB)")
    print(f"Final accuracy over rendered frames: {final_acc:.2%}")


if __name__ == "__main__":
    main()
