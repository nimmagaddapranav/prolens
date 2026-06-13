"""
extract_rtmpose_all_frames.py — Task A

Run RTMPose on all frames of IMG_3525 using bboxes from Phase 1 tracks.
Output: output/IMG_3525_rtmpose_all_frames.json
"""

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from rtmpose_estimator import RTMPoseEstimator

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT       = Path(__file__).parent
TRACKS     = Path("/home/ubuntu/vjepa2/prolens/phase1/output/IMG_3525_tracks_players.json")
VIDEO      = Path("/home/ubuntu/vjepa2/prolens/phase1/IMG_3525.mp4")
MODEL      = ROOT / "models/rtmpose-l_body8_256x192.onnx"
OUTPUT     = ROOT / "output/IMG_3525_rtmpose_all_frames.json"

# ── Load tracks ────────────────────────────────────────────────────────────────
print("Loading tracks...")
with open(TRACKS) as f:
    tracks_data = json.load(f)

# Build frame_idx → {role: {bbox, track_id}} map
tracks_by_frame: dict[int, dict] = {}
for frame in tracks_data["frames"]:
    idx = frame["frame_idx"]
    players = {}
    for p in frame.get("players", []):
        role = p.get("role")
        if role in ("near", "far") and p.get("bbox"):
            players[role] = {
                "bbox":     p["bbox"],
                "track_id": p.get("track_id", 0),
            }
    tracks_by_frame[idx] = players

# ── Init model ─────────────────────────────────────────────────────────────────
print("Loading RTMPose model...")
estimator = RTMPoseEstimator(str(MODEL), device="cuda", conf_thresh=0.3)

# ── Process video ─────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(str(VIDEO))
fps         = cap.get(cv2.CAP_PROP_FPS)
total_raw   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
TOTAL       = 1529

print(f"Video: {fps:.1f}fps, {total_raw} frames (processing {TOTAL})")

results = []
t0 = time.time()

frame_idx = 0
while frame_idx < TOTAL:
    ok, frame = cap.read()
    if not ok:
        break

    players_in_frame = tracks_by_frame.get(frame_idx, {})
    frame_result = {"frame_idx": frame_idx, "players": {}}

    for role in ("near", "far"):
        if role not in players_in_frame:
            frame_result["players"][role] = {"keypoints": None, "bbox": None}
            continue

        pdata = players_in_frame[role]
        bbox  = pdata["bbox"]   # [x1,y1,x2,y2]

        # Create a simple player object the estimator expects
        player_obj = SimpleNamespace(bbox=bbox, track_id=pdata["track_id"])
        rtm_results = estimator.estimate(frame, [player_obj])
        r = rtm_results[0]

        if r.valid:
            # [[x, y, conf], ...] — 17 keypoints
            kpts = [
                [round(float(r.keypoints[i, 0]), 1),
                 round(float(r.keypoints[i, 1]), 1),
                 round(float(r.scores[i]), 3)]
                for i in range(17)
            ]
        else:
            kpts = None

        frame_result["players"][role] = {
            "keypoints": kpts,
            "bbox": [round(v, 1) for v in bbox],
        }

    results.append(frame_result)
    frame_idx += 1

    if frame_idx % 200 == 0:
        elapsed = time.time() - t0
        fps_proc = frame_idx / elapsed
        eta = (TOTAL - frame_idx) / fps_proc
        print(f"  {frame_idx}/{TOTAL} frames — {fps_proc:.1f} fps — ETA {eta:.0f}s")

cap.release()
elapsed = time.time() - t0
print(f"Done in {elapsed:.1f}s ({TOTAL/elapsed:.1f} fps)")

# ── Save ───────────────────────────────────────────────────────────────────────
out = {
    "video":        "IMG_3525.mp4",
    "fps":          fps,
    "total_frames": TOTAL,
    "frames":       results,
}
OUTPUT.parent.mkdir(exist_ok=True)
with open(OUTPUT, "w") as f:
    json.dump(out, f)
print(f"Saved → {OUTPUT}")

# Quick sanity check
valid_near = sum(1 for r in results if r["players"]["near"]["keypoints"] is not None)
valid_far  = sum(1 for r in results if r["players"]["far"]["keypoints"] is not None)
print(f"Near player: {valid_near}/{TOTAL} frames with keypoints")
print(f"Far player:  {valid_far}/{TOTAL} frames with keypoints")
