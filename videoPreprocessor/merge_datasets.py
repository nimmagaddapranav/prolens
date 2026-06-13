"""
merge_datasets.py — Merge per-video clip datasets into one training dataset.

Each video has its own ground_truth.json + clips/ from clip_extractor_gt.py.
This script merges them into a single labels.json + clips/ for training.

Workflow:
  1. Annotate each video → ground_truth.json per video
  2. Run clip_extractor_gt.py per video → clips/ per video
  3. Run this script → merged dataset for training

Usage:
    python merge_datasets.py \
        --datasets datasets/IMG_3525/clips datasets/IMG_3526/clips datasets/IMG_3527/clips \
        --output-dir datasets/merged

    # Or auto-discover all datasets:
    python merge_datasets.py \
        --scan-dir datasets/ \
        --output-dir datasets/merged
"""

import json
import shutil
import argparse
from pathlib import Path


def merge_datasets(dataset_dirs: list, output_dir: str):
    """
    Merge multiple per-video clip datasets into one.

    Each dataset_dir should contain:
      - labels.json
      - raw/   (clip files)
      - near/  (clip files)
      - far/   (clip files)

    Output:
      - merged labels.json with updated clip paths
      - all clips copied with video-prefixed names (no conflicts)
    """
    out = Path(output_dir)
    out_raw = out / "clips" / "raw"
    out_near = out / "clips" / "near"
    out_far = out / "clips" / "far"
    out_raw.mkdir(parents=True, exist_ok=True)
    out_near.mkdir(parents=True, exist_ok=True)
    out_far.mkdir(parents=True, exist_ok=True)

    all_clips = []
    global_idx = 0
    total_copied = 0

    summary_totals = {
        "by_type": {}, "by_technique": {}, "by_direction": {},
        "by_width": {}, "by_court_side": {}, "by_player": {"near": 0, "far": 0},
    }

    print(f"[Merge Datasets]")
    print(f"  Output: {output_dir}")
    print(f"  Datasets: {len(dataset_dirs)}")

    for ds_path in dataset_dirs:
        ds = Path(ds_path)
        labels_path = ds / "labels.json"

        if not labels_path.exists():
            print(f"\n  WARNING: No labels.json in {ds_path}, skipping")
            continue

        with open(labels_path) as f:
            data = json.load(f)

        source_video = data["metadata"].get("source_video", ds.parent.name)
        # Create a prefix from the video name to avoid clip name conflicts
        prefix = Path(source_video).stem

        clips = data.get("clips", [])
        print(f"\n  [{prefix}] {len(clips)} clips from {source_video}")

        for clip in clips:
            global_idx += 1

            # Copy clip files with prefix
            new_paths = {}
            for view in ["raw", "near", "far"]:
                old_rel = clip["clips"].get(view)
                if not old_rel:
                    new_paths[view] = None
                    continue

                old_file = ds / old_rel
                # New filename: prefix_originalname.mp4
                old_name = Path(old_rel).name
                new_name = f"{prefix}_{old_name}"
                new_rel = f"{view}/{new_name}"
                new_file = out / "clips" / new_rel

                if old_file.exists():
                    shutil.copy2(old_file, new_file)
                    total_copied += 1
                else:
                    print(f"    WARNING: Missing clip {old_file}")

                new_paths[view] = new_rel

            # Build merged clip entry
            merged_clip = {
                "global_idx": global_idx,
                "source_video": source_video,
                "rally_idx": clip.get("rally_idx"),
                "shot_idx": clip.get("shot_idx"),
                "player": clip.get("player"),
                "is_serve": clip.get("is_serve"),
                "shot_type": clip.get("shot_type"),
                "technique": clip.get("technique"),
                "direction": clip.get("direction"),
                "width": clip.get("width"),
                "court_side": clip.get("court_side"),
                "clip_start_frame": clip.get("clip_start_frame"),
                "clip_end_frame": clip.get("clip_end_frame"),
                "num_frames": clip.get("num_frames"),
                "duration_sec": clip.get("duration_sec"),
                "clips": new_paths,
            }
            all_clips.append(merged_clip)

            # Update summary counts
            for field, key in [
                ("shot_type", "by_type"), ("technique", "by_technique"),
                ("direction", "by_direction"), ("width", "by_width"),
                ("court_side", "by_court_side"),
            ]:
                val = clip.get(field)
                if val:
                    summary_totals[key][val] = summary_totals[key].get(val, 0) + 1

            player = clip.get("player", "near")
            if player in summary_totals["by_player"]:
                summary_totals["by_player"][player] += 1

    # Frame stats
    frame_counts = [c["num_frames"] for c in all_clips if c.get("num_frames")]
    frame_stats = {
        "min_frames": min(frame_counts) if frame_counts else 0,
        "max_frames": max(frame_counts) if frame_counts else 0,
        "mean_frames": round(sum(frame_counts) / len(frame_counts), 1) if frame_counts else 0,
    }

    # Build merged labels.json
    merged = {
        "metadata": {
            "merged_from": [str(d) for d in dataset_dirs],
            "num_sources": len(dataset_dirs),
            "total_clips": len(all_clips),
            "taxonomy_version": "v3_final",
            "views": ["raw", "near", "far"],
            "label_heads": ["shot_type", "technique", "direction", "width", "court_side"],
        },
        "clips": all_clips,
        "summary": {
            "total_clips": len(all_clips),
            **summary_totals,
            "frame_stats": frame_stats,
        },
    }

    labels_out = out / "clips" / "labels.json"
    with open(labels_out, "w") as f:
        json.dump(merged, f, indent=2)

    # Print summary
    print(f"\n{'='*60}")
    print(f"Merge Complete")
    print(f"{'='*60}")
    print(f"\n  Total clips: {len(all_clips)}")
    print(f"  Files copied: {total_copied}")
    print(f"  Output: {labels_out}")
    print(f"\n  Shot types: {summary_totals['by_type']}")
    print(f"  Techniques: {summary_totals['by_technique']}")
    print(f"  Directions: {summary_totals['by_direction']}")
    print(f"  Widths:     {summary_totals['by_width']}")
    print(f"  Court side: {summary_totals['by_court_side']}")
    print(f"  Players:    {summary_totals['by_player']}")

    if frame_counts:
        fps = 30
        print(f"\n  Frame stats:")
        print(f"    Min: {frame_stats['min_frames']} ({frame_stats['min_frames']/fps:.2f}s)")
        print(f"    Max: {frame_stats['max_frames']} ({frame_stats['max_frames']/fps:.2f}s)")
        print(f"    Mean: {frame_stats['mean_frames']} ({frame_stats['mean_frames']/fps:.2f}s)")

    print(f"\n  Train with:")
    print(f"    python train_shot_probe.py \\")
    print(f"        --labels {labels_out} \\")
    print(f"        --clips-dir {out / 'clips'} \\")
    print(f"        --output-dir runs/shot_v2/")


def main():
    parser = argparse.ArgumentParser(description="Merge per-video clip datasets for training")
    parser.add_argument("--datasets", nargs="+", help="Paths to individual clips/ directories")
    parser.add_argument("--scan-dir", help="Auto-discover all datasets under this directory")
    parser.add_argument("--output-dir", default="datasets/merged", help="Output directory")
    args = parser.parse_args()

    if args.scan_dir:
        # Auto-discover: find all directories containing labels.json
        scan = Path(args.scan_dir)
        dataset_dirs = sorted([
            str(p.parent) for p in scan.rglob("labels.json")
            if "merged" not in str(p)  # skip previously merged
        ])
        print(f"  Auto-discovered {len(dataset_dirs)} datasets under {args.scan_dir}")
    elif args.datasets:
        dataset_dirs = args.datasets
    else:
        print("Error: Provide either --datasets or --scan-dir")
        parser.print_help()
        return

    if not dataset_dirs:
        print("No datasets found.")
        return

    merge_datasets(dataset_dirs, args.output_dir)


if __name__ == "__main__":
    main()
