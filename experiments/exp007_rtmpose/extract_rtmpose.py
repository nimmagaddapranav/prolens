"""
extract_rtmpose.py — Run RTMPose on all frames of any video.

Reads player bboxes from a Phase 1 source_tracks.json, runs RTMPose on
each frame, and saves per-frame keypoints for near + far players.

Usage:
  python extract_rtmpose.py \
      --tracks  <path/to/source_tracks.json> \
      --video   <path/to/video.mp4> \
      --out     <path/to/output_rtmpose_all_frames.json>

  # matchSaiPushkar:
  python extract_rtmpose.py \
      --tracks  /home/ubuntu/vjepa2/prolens/results/c5112ee1-f25/phase1/source_tracks.json \
      --video   /home/ubuntu/vjepa2/prolens/inputVideos/matchSaiPushkar/matchSaiPushkar.mp4 \
      --out     output/matchSaiPushkar_rtmpose_all_frames.json

Per frame, picks the largest-bbox detection per role (near/far) so that
coaches or spectators briefly classified in a role don't take priority
over the actual player.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2

sys.path.insert(0, str(Path(__file__).parent))
from rtmpose_estimator import RTMPoseEstimator

ROOT  = Path(__file__).parent
MODEL = ROOT / "models/rtmpose-l_body8_256x192.onnx"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", required=True, help="Phase 1 source_tracks.json")
    ap.add_argument("--video",  required=True, help="Source .mp4")
    ap.add_argument("--out",    required=True, help="Output JSON path")
    ap.add_argument("--total",  type=int, default=None,
                    help="Max frames to process (default: all frames in tracks JSON)")
    args = ap.parse_args()

    print("Loading tracks...")
    with open(args.tracks) as f:
        tracks_data = json.load(f)

    # Build frame_idx → {role: {bbox, track_id}}
    # Pick largest-bbox player per role — guards against spectator detections
    tracks_by_frame: dict[int, dict] = {}
    for frame in tracks_data["frames"]:
        idx  = frame["frame_idx"]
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

    total = args.total or len(tracks_data["frames"])

    print("Loading RTMPose model...")
    estimator = RTMPoseEstimator(str(MODEL), device="cuda", conf_thresh=0.3)

    cap       = cv2.VideoCapture(args.video)
    fps       = cap.get(cv2.CAP_PROP_FPS)
    raw_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video: {fps:.1f}fps, {raw_total} raw frames (processing {total})")

    results = []
    t0      = time.time()

    for frame_idx in range(total):
        ok, frame = cap.read()
        if not ok:
            break

        players_in_frame = tracks_by_frame.get(frame_idx, {})
        frame_result     = {"frame_idx": frame_idx, "players": {}}

        for role in ("near", "far"):
            if role not in players_in_frame:
                frame_result["players"][role] = {"keypoints": None, "bbox": None}
                continue

            pdata      = players_in_frame[role]
            bbox       = pdata["bbox"]
            player_obj = SimpleNamespace(bbox=bbox, track_id=pdata["track_id"])
            rtm_results = estimator.estimate(frame, [player_obj])
            r           = rtm_results[0]

            if r.valid:
                kpts = [
                    [round(float(r.keypoints[i, 0]), 1),
                     round(float(r.keypoints[i, 1]), 1),
                     round(float(r.scores[i]),       3)]
                    for i in range(17)
                ]
            else:
                kpts = None

            frame_result["players"][role] = {
                "keypoints": kpts,
                "bbox":      [round(v, 1) for v in bbox],
            }

        results.append(frame_result)

        if frame_idx % 500 == 0 and frame_idx > 0:
            elapsed  = time.time() - t0
            fps_proc = frame_idx / elapsed
            eta      = (total - frame_idx) / fps_proc
            print(f"  {frame_idx}/{total} — {fps_proc:.1f} fps — ETA {eta:.0f}s")

    cap.release()
    elapsed = time.time() - t0
    print(f"Done in {elapsed:.1f}s ({total / elapsed:.1f} fps)")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"video": Path(args.video).name, "fps": fps,
                   "total_frames": total, "frames": results}, f)
    print(f"Saved → {out_path}")

    valid_near = sum(1 for r in results if r["players"]["near"]["keypoints"] is not None)
    valid_far  = sum(1 for r in results if r["players"]["far"]["keypoints"]  is not None)
    print(f"Near: {valid_near}/{total}  Far: {valid_far}/{total}")


if __name__ == "__main__":
    main()
