"""
extract_rtmpose_matchSaiPushkar.py — Run RTMPose on all matchSaiPushkar frames.

Uses bboxes from Phase 1 source_tracks.json (raw, with role per detection).
For each frame picks the largest-bbox player for each role (near/far).
Output: output/matchSaiPushkar_rtmpose_all_frames.json
"""

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2

sys.path.insert(0, str(Path(__file__).parent))
from rtmpose_estimator import RTMPoseEstimator

ROOT   = Path(__file__).parent
TRACKS = Path("/home/ubuntu/vjepa2/prolens/results/c5112ee1-f25/phase1/source_tracks.json")
VIDEO  = Path("/home/ubuntu/vjepa2/prolens/inputVideos/matchSaiPushkar/matchSaiPushkar.mp4")
MODEL  = ROOT / "models/rtmpose-l_body8_256x192.onnx"
OUTPUT = ROOT / "output/matchSaiPushkar_rtmpose_all_frames.json"

TOTAL = 15930

print("Loading tracks...")
with open(TRACKS) as f:
    tracks_data = json.load(f)

# Build frame_idx → {role: {bbox, track_id}} — pick largest-bbox player per role
tracks_by_frame: dict[int, dict] = {}
for frame in tracks_data["frames"]:
    idx = frame["frame_idx"]
    best: dict[str, tuple] = {}   # role → (area, bbox, track_id)
    for p in frame.get("players", []):
        role = p.get("role")
        if role not in ("near", "far") or not p.get("bbox"):
            continue
        x1, y1, x2, y2 = p["bbox"]
        area = max(x2 - x1, 0) * max(y2 - y1, 0)
        if role not in best or area > best[role][0]:
            best[role] = (area, p["bbox"], p.get("track_id", 0))
    tracks_by_frame[idx] = {
        role: {"bbox": v[1], "track_id": v[2]}
        for role, v in best.items()
    }

print("Loading RTMPose model...")
estimator = RTMPoseEstimator(str(MODEL), device="cuda", conf_thresh=0.3)

cap = cv2.VideoCapture(str(VIDEO))
fps = cap.get(cv2.CAP_PROP_FPS)
total_raw = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"Video: {fps:.1f}fps, {total_raw} raw frames (processing {TOTAL})")

results = []
t0 = time.time()

for frame_idx in range(TOTAL):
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
        bbox  = pdata["bbox"]
        player_obj = SimpleNamespace(bbox=bbox, track_id=pdata["track_id"])
        rtm_results = estimator.estimate(frame, [player_obj])
        r = rtm_results[0]

        if r.valid:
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

    if frame_idx % 500 == 0 and frame_idx > 0:
        elapsed = time.time() - t0
        fps_proc = frame_idx / elapsed
        eta = (TOTAL - frame_idx) / fps_proc
        print(f"  {frame_idx}/{TOTAL} — {fps_proc:.1f} fps — ETA {eta:.0f}s")

cap.release()
elapsed = time.time() - t0
print(f"Done in {elapsed:.1f}s ({TOTAL/elapsed:.1f} fps)")

OUTPUT.parent.mkdir(exist_ok=True)
with open(OUTPUT, "w") as f:
    json.dump({"video": "matchSaiPushkar.mp4", "fps": fps, "total_frames": TOTAL, "frames": results}, f)
print(f"Saved → {OUTPUT}")

valid_near = sum(1 for r in results if r["players"]["near"]["keypoints"] is not None)
valid_far  = sum(1 for r in results if r["players"]["far"]["keypoints"] is not None)
print(f"Near: {valid_near}/{TOTAL}  Far: {valid_far}/{TOTAL}")
