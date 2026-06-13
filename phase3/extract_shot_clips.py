#!/usr/bin/env python3
"""
extract_shot_clips.py — Cut per-shot clips from raw video using MS-TCN clip_range.

Output naming: mstcn_shot_NNN.mp4  (NNN = shot_idx from mstcn_shots.json)
Clips are generated web-ready (H.264 CRF 28, 960px wide, faststart, no audio).

Usage:
    python phase3/extract_shot_clips.py \
        --shots  results/job_id/mstcn_track/source_mstcn_shots.json \
        --video  /path/to/raw.mp4 \
        --output results/job_id/phase3/clips/
"""
import json
import subprocess
import argparse
from pathlib import Path


def extract_clips(shots_path: str, video_path: str, output_dir: str):
    with open(shots_path) as f:
        data = json.load(f)

    shots = data.get("shots", [])
    if not shots:
        print("[ClipExtractor] No shots in mstcn_shots.json — nothing to extract")
        return

    fps = float(data.get("metadata", {}).get("fps", 30.0))
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ok = 0
    for shot in shots:
        idx = shot["shot_idx"]
        clip_range = shot.get("clip_range")
        if not clip_range or len(clip_range) < 2:
            print(f"[ClipExtractor] Shot {idx}: missing clip_range, skipping")
            continue

        start_frame, end_frame = clip_range[0], clip_range[1]
        start_sec   = start_frame / fps
        duration_sec = max((end_frame - start_frame) / fps, 0.1)

        out_path = out_dir / f"mstcn_shot_{idx:03d}.mp4"

        cmd = [
            "ffmpeg", "-y",
            "-ss", f"{start_sec:.4f}",
            "-i", video_path,
            "-t", f"{duration_sec:.4f}",
            "-vf", "scale=960:-2",
            "-c:v", "libx264", "-crf", "28", "-preset", "fast",
            "-movflags", "+faststart",
            "-an",
            str(out_path),
        ]

        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"[ClipExtractor] Shot {idx}: ffmpeg error — {result.stderr[-200:]}")
            continue

        size_kb = out_path.stat().st_size // 1024
        print(
            f"[ClipExtractor] {out_path.name}  "
            f"{shot.get('player','?'):4s}  {shot.get('shot_type','?'):12s}  "
            f"frames {start_frame}-{end_frame}  {size_kb} KB"
        )
        ok += 1

    print(f"[ClipExtractor] Done — {ok}/{len(shots)} clips written to {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract per-shot clips from MS-TCN output")
    parser.add_argument("--shots",  required=True, help="Path to mstcn_shots.json")
    parser.add_argument("--video",  required=True, help="Path to raw input video")
    parser.add_argument("--output", required=True, help="Output directory for clips")
    args = parser.parse_args()
    extract_clips(args.shots, args.video, args.output)
