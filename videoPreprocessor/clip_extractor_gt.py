"""
clip_extractor_gt.py — Extract training clips from ground truth annotations.

Reads ground_truth.json (from VideoAnnotator) and extracts video clips from:
  1. Raw video       → full-frame context (rally dynamics, shuttle, court)
  2. Near player crop → near player biomechanics
  3. Far player crop  → far player biomechanics

V-JEPA 2 receives all 3 views per shot for multi-view training.

Usage:
    python clip_extractor_gt.py \
        --ground-truth ground_truth.json \
        --raw-video IMG_3525.mp4 \
        --near-video preprocessed/IMG_3525_near.mp4 \
        --far-video preprocessed/IMG_3525_far.mp4 \
        --output-dir clips/

Output:
    clips/
    ├── raw/              ← full-frame clips
    │   ├── r1_s1_flick_serve_near.mp4
    │   ├── r1_s2_smash_far.mp4
    │   ...
    ├── near/             ← near player crop clips
    │   ├── r1_s1_flick_serve_near.mp4
    │   ...
    ├── far/              ← far player crop clips
    │   ├── r1_s1_flick_serve_near.mp4
    │   ...
    └── labels.json       ← all labels + clip paths for training
"""

import cv2
import json
import argparse
import numpy as np
from pathlib import Path


def extract_clip(cap: cv2.VideoCapture, start_frame: int, end_frame: int,
                 output_path: str, fps: float) -> dict:
    """
    Extract a clip from a video between start_frame and end_frame.
    Returns clip metadata.
    """
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    num_frames = end_frame - start_frame

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (frame_w, frame_h))

    frames_written = 0
    for fi in range(num_frames):
        ret, frame = cap.read()
        if not ret:
            break
        writer.write(frame)
        frames_written += 1

    writer.release()

    return {
        "path": output_path,
        "start_frame": start_frame,
        "end_frame": end_frame,
        "num_frames": frames_written,
        "resolution": [frame_w, frame_h],
    }


def build_clip_name(rally_idx: int, shot_idx: int, shot_type: str,
                    player: str) -> str:
    """Build a descriptive filename for a clip."""
    return f"r{rally_idx}_s{shot_idx}_{shot_type}_{player}"


def extract_clips(
    ground_truth_path: str,
    raw_video_path: str,
    near_video_path: str,
    far_video_path: str,
    output_dir: str,
    pad_frames: int = 5,
):
    """
    Extract all training clips from ground truth annotations.

    For each annotated shot, extracts clips from 3 video sources:
      - raw: full frame (court context, shuttle trajectory)
      - near: near player tracking crop (biomechanics)
      - far: far player tracking crop (biomechanics)

    Args:
        ground_truth_path: Path to ground_truth.json
        raw_video_path: Path to raw match video
        near_video_path: Path to near player crop video
        far_video_path: Path to far player crop video
        output_dir: Output directory for clips
        pad_frames: Extra frames before/after clip boundaries
    """
    out = Path(output_dir)
    raw_dir = out / "raw"
    near_dir = out / "near"
    far_dir = out / "far"
    raw_dir.mkdir(parents=True, exist_ok=True)
    near_dir.mkdir(parents=True, exist_ok=True)
    far_dir.mkdir(parents=True, exist_ok=True)

    # Load ground truth
    with open(ground_truth_path) as f:
        gt = json.load(f)

    fps = gt["metadata"]["fps"]
    total_frames = gt["metadata"]["total_frames"]

    print(f"[Clip Extractor]")
    print(f"  Ground truth: {ground_truth_path}")
    print(f"  FPS: {fps}, Total frames: {total_frames}")
    print(f"  Taxonomy: {gt['metadata'].get('taxonomy_version', 'unknown')}")

    # Open all 3 video sources
    sources = {}
    for name, path, out_d in [
        ("raw", raw_video_path, raw_dir),
        ("near", near_video_path, near_dir),
        ("far", far_video_path, far_dir),
    ]:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            print(f"  WARNING: Cannot open {name} video: {path}")
            cap = None
        else:
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            print(f"  {name}: {path} ({w}x{h}, {n} frames)")
        sources[name] = {"cap": cap, "dir": out_d}

    # Extract clips for each shot
    labels = []
    shot_global_idx = 0

    for seg in gt["segments"]:
        if seg["type"] != "rally":
            continue

        rally_idx = seg["idx"]
        rally_start = seg["start_frame"]
        rally_end = seg["end_frame"]

        for shot in seg.get("shots", []):
            shot_global_idx += 1
            shot_idx = shot["shot_idx"]
            shot_type = shot["shot_type"]
            player = shot["player"]
            clip_start = shot["clip_start_frame"]
            clip_end = shot["clip_end_frame"]

            # Apply padding (but clamp to video bounds)
            padded_start = max(0, clip_start - pad_frames)
            padded_end = min(total_frames, clip_end + pad_frames)

            clip_name = build_clip_name(rally_idx, shot_idx, shot_type, player)
            num_frames = padded_end - padded_start

            print(f"\n  Shot {shot_global_idx}: {clip_name}")
            print(f"    Frames {padded_start}-{padded_end} ({num_frames} frames, {num_frames/fps:.2f}s)")
            print(f"    Labels: {shot_type} | {shot['technique']} | {shot['direction']} | {shot['width']} | {shot['court_side']}")

            # Extract from each video source
            clip_paths = {}
            for src_name, src in sources.items():
                if src["cap"] is None:
                    clip_paths[src_name] = None
                    continue

                clip_path = str(src["dir"] / f"{clip_name}.mp4")
                info = extract_clip(
                    src["cap"], padded_start, padded_end, clip_path, fps
                )
                clip_paths[src_name] = clip_path
                print(f"    {src_name}: {info['num_frames']} frames → {clip_path}")

            # Build label entry
            label = {
                "global_idx": shot_global_idx,
                "rally_idx": rally_idx,
                "shot_idx": shot_idx,
                "player": player,
                "is_serve": shot["is_serve"],

                # 5 label heads
                "shot_type": shot_type,
                "technique": shot["technique"],
                "direction": shot["direction"],
                "width": shot["width"],
                "court_side": shot["court_side"],

                # Frame info
                "clip_start_frame": padded_start,
                "clip_end_frame": padded_end,
                "original_start_frame": clip_start,
                "original_end_frame": clip_end,
                "num_frames": num_frames,
                "duration_sec": round(num_frames / fps, 3),
                "rally_start_frame": rally_start,
                "rally_end_frame": rally_end,

                # Clip paths (relative to output dir)
                "clips": {
                    "raw": f"raw/{clip_name}.mp4" if clip_paths.get("raw") else None,
                    "near": f"near/{clip_name}.mp4" if clip_paths.get("near") else None,
                    "far": f"far/{clip_name}.mp4" if clip_paths.get("far") else None,
                },
            }
            labels.append(label)

    # Release video captures
    for src in sources.values():
        if src["cap"]:
            src["cap"].release()

    # Save labels
    labels_data = {
        "metadata": {
            "source_video": str(Path(raw_video_path).name),
            "ground_truth": str(Path(ground_truth_path).name),
            "fps": fps,
            "total_clips": len(labels),
            "pad_frames": pad_frames,
            "taxonomy_version": gt["metadata"].get("taxonomy_version", "unknown"),
            "views": ["raw", "near", "far"],
            "label_heads": ["shot_type", "technique", "direction", "width", "court_side"],
        },
        "clips": labels,
        "summary": {
            "total_clips": len(labels),
            "by_type": {},
            "by_technique": {},
            "by_direction": {},
            "by_width": {},
            "by_court_side": {},
            "by_player": {},
            "frame_stats": {
                "min_frames": min(l["num_frames"] for l in labels) if labels else 0,
                "max_frames": max(l["num_frames"] for l in labels) if labels else 0,
                "mean_frames": round(sum(l["num_frames"] for l in labels) / len(labels), 1) if labels else 0,
            },
        },
    }

    # Compute summaries
    for field in ["shot_type", "technique", "direction", "width", "court_side", "player"]:
        counts = {}
        for l in labels:
            val = l[field]
            counts[val] = counts.get(val, 0) + 1
        if field == "shot_type":
            key = "by_type"
        elif field == "player":
            key = "by_player"
        else:
            key = f"by_{field}"
        labels_data["summary"][key] = counts

    labels_path = out / "labels.json"
    with open(labels_path, "w") as f:
        json.dump(labels_data, f, indent=2)

    # Print summary
    print(f"\n{'='*60}")
    print(f"Clip Extraction Complete")
    print(f"{'='*60}")
    print(f"\n  Total clips: {len(labels)}")
    print(f"  Output: {output_dir}/")
    print(f"    raw/   ({len([l for l in labels if l['clips']['raw']])} clips)")
    print(f"    near/  ({len([l for l in labels if l['clips']['near']])} clips)")
    print(f"    far/   ({len([l for l in labels if l['clips']['far']])} clips)")
    print(f"    labels.json")

    stats = labels_data["summary"]["frame_stats"]
    print(f"\n  Frame stats:")
    print(f"    Min: {stats['min_frames']} ({stats['min_frames']/fps:.2f}s)")
    print(f"    Max: {stats['max_frames']} ({stats['max_frames']/fps:.2f}s)")
    print(f"    Mean: {stats['mean_frames']} ({stats['mean_frames']/fps:.2f}s)")

    print(f"\n  Shot types: {labels_data['summary']['by_type']}")
    print(f"  Techniques: {labels_data['summary']['by_technique']}")
    print(f"  Directions: {labels_data['summary']['by_direction']}")
    print(f"  Widths:     {labels_data['summary']['by_width']}")
    print(f"  Court side: {labels_data['summary']['by_court_side']}")
    print(f"  Players:    {labels_data['summary']['by_player']}")

    print(f"\n  V-JEPA 2 training: use labels.json + clips/raw + clips/near + clips/far")


def main():
    parser = argparse.ArgumentParser(
        description="Extract V-JEPA 2 training clips from ground truth annotations"
    )
    parser.add_argument("--ground-truth", required=True,
                        help="ground_truth.json from VideoAnnotator")
    parser.add_argument("--raw-video", required=True,
                        help="Raw match video (full frame)")
    parser.add_argument("--near-video", required=True,
                        help="Near player crop video from preprocessor")
    parser.add_argument("--far-video", required=True,
                        help="Far player crop video from preprocessor")
    parser.add_argument("--output-dir", default="clips/",
                        help="Output directory for clips (default: clips/)")
    parser.add_argument("--pad-frames", type=int, default=5,
                        help="Extra frames before/after clip boundaries (default: 5)")
    args = parser.parse_args()

    extract_clips(
        ground_truth_path=args.ground_truth,
        raw_video_path=args.raw_video,
        near_video_path=args.near_video,
        far_video_path=args.far_video,
        output_dir=args.output_dir,
        pad_frames=args.pad_frames,
    )


if __name__ == "__main__":
    main()
