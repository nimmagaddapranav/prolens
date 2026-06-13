"""
clip_extractor.py — Extract 32-frame video clips per detected shot.

Each clip is centered on the contact frame (16 before + 16 after).
Also saves a JSON metadata sidecar per clip with pose/shuttle context.

Usage:
    python clip_extractor.py \
        --video ../IMG_3525.mp4 \
        --shots output/shots.json \
        --tracks ../phase1/output/IMG_3525_tracks_players.json \
        --output-dir output/clips
"""

import cv2
import json
import argparse
import numpy as np
from pathlib import Path


def extract_clips(
    video_path: str,
    shots_path: str,
    tracks_path: str,
    output_dir: str,
    clip_half_width: int = 16,
):
    """
    Extract video clips for each detected shot.

    Args:
        video_path: original match video
        shots_path: shots.json from shot_detector
        tracks_path: *_tracks_players.json for pose data
        output_dir: directory to save clips
        clip_half_width: frames before/after contact (total = 2 * half + 1)
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Load shots
    with open(shots_path) as f:
        shots_data = json.load(f)
    shots = shots_data["shots"]

    # Load tracks for pose context
    with open(tracks_path) as f:
        tracks = json.load(f)
    frames_data = tracks["frames"]
    fps = tracks["metadata"].get("fps", 30)

    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"[ClipExtractor] {len(shots)} shots from {Path(shots_path).name}")
    print(f"  Video: {width}x{height} @ {fps}fps, {total_frames} frames")
    print(f"  Clip size: {2 * clip_half_width + 1} frames ({(2 * clip_half_width + 1)/fps:.2f}s)")
    print(f"  Output: {out}/")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    extracted = 0

    for shot in shots:
        shot_idx = shot["shot_idx"]
        contact = shot["contact_frame"]
        clip_start = max(0, contact - clip_half_width)
        clip_end = min(total_frames - 1, contact + clip_half_width)

        # Output paths
        clip_name = f"shot_{shot_idx:03d}"
        clip_path = out / f"{clip_name}.mp4"
        meta_path = out / f"{clip_name}.json"

        # Seek to clip start
        cap.set(cv2.CAP_PROP_POS_FRAMES, clip_start)

        # Write clip
        writer = cv2.VideoWriter(str(clip_path), fourcc, fps, (width, height))
        frames_written = 0

        for fi in range(clip_start, clip_end + 1):
            ret, frame = cap.read()
            if not ret:
                break
            writer.write(frame)
            frames_written += 1

        writer.release()

        # Build metadata sidecar
        meta = {
            "shot_idx": shot_idx,
            "rally_idx": shot["rally_idx"],
            "contact_frame": contact,
            "contact_time_sec": shot["contact_time_sec"],
            "player": shot["player"],
            "is_serve": shot["is_serve"],
            "confidence": shot["confidence"],
            "clip_frames": [clip_start, clip_end],
            "clip_duration_sec": round(frames_written / fps, 3),
            "frames_written": frames_written,
            "detection_signals": shot["detection_signals"],
            "context": shot.get("context", {}),
            "video_source": str(Path(video_path).name),
            "clip_path": str(clip_path.name),
        }

        # Add per-frame pose summary within clip
        pose_summary = []
        for fi in range(clip_start, min(clip_end + 1, len(frames_data))):
            fd = frames_data[fi]
            for player in fd.get("players", []):
                if player.get("role") == shot["player"]:
                    pose = player.get("pose", {})
                    if pose.get("valid"):
                        body_angles = pose.get("body_angles", {})
                        pose_summary.append({
                            "frame": fi,
                            "body_angle": round(body_angles.get("torso_lean", 0), 1),
                            "leg_spread": round(body_angles.get("leg_spread", 0), 1),
                            "trunk_flexion": round(body_angles.get("trunk_flexion", 0), 1),
                        })
                    break

        meta["pose_timeline"] = pose_summary

        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)

        extracted += 1

    cap.release()

    print(f"\n[ClipExtractor] Extracted {extracted} clips to {out}/")
    print(f"  Each clip: {clip_name}.mp4 + {clip_name}.json (metadata)")

    # Summary by rally
    rallies = {}
    for shot in shots:
        ri = shot["rally_idx"]
        rallies[ri] = rallies.get(ri, 0) + 1
    for ri, count in sorted(rallies.items()):
        print(f"  Rally {ri}: {count} clips")


def main():
    parser = argparse.ArgumentParser(description="Extract video clips per shot")
    parser.add_argument("--video", required=True, help="Original video")
    parser.add_argument("--shots", required=True, help="shots.json from shot_detector")
    parser.add_argument("--tracks", required=True, help="*_tracks_players.json")
    parser.add_argument("--output-dir", default="output/clips", help="Output directory")
    parser.add_argument("--clip-half-width", type=int, default=16,
                        help="Frames before/after contact (default: 16 = 33 frames total)")
    args = parser.parse_args()

    extract_clips(
        args.video, args.shots, args.tracks,
        args.output_dir, args.clip_half_width,
    )


if __name__ == "__main__":
    main()
