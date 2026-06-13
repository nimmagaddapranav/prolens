"""
prepare_rally_data.py — Generate sliding-window training labels for rally vs break detection.

Reads ground_truth.json (from VideoAnnotator) and generates window-level labels.
No video clips are extracted — just frame ranges + labels. Training loads frames
on-the-fly from the full videos.

Usage:
    # Single video
    python prepare_rally_data.py \
        --ground-truth ../videoPreprocessor/ground_truth.json \
        --raw-video ../IMG_3525.mp4 \
        --near-video ../videoPreprocessor/output/IMG_3525_near.mp4 \
        --far-video ../videoPreprocessor/output/IMG_3525_far.mp4 \
        --output-dir datasets/IMG_3525/

    # After annotating multiple videos, merge them
    python prepare_rally_data.py \
        --merge \
        --scan-dir datasets/ \
        --output-dir datasets/merged/
"""

import json
import argparse
from pathlib import Path


def generate_windows(gt_path: str, raw_video: str, near_video: str, far_video: str,
                     output_dir: str, window_size: int = 16, stride: int = 8):
    """
    Generate sliding-window labels from ground truth annotations.

    For each window of `window_size` frames (stride `stride`):
      - If >75% of frames fall within a rally → label "rally"
      - If >75% of frames fall within a break → label "break"
      - Otherwise → label "transition" (discarded during training)

    This avoids boundary noise where a window straddles rally↔break.
    """
    with open(gt_path) as f:
        gt = json.load(f)

    fps = gt["metadata"]["fps"]
    total_frames = gt["metadata"]["total_frames"]
    stem = Path(raw_video).stem

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"[Prepare Rally Data]")
    print(f"  Ground truth: {gt_path}")
    print(f"  Video: {raw_video} ({total_frames} frames, {fps} fps)")
    print(f"  Window: {window_size} frames ({window_size/fps:.2f}s), stride {stride}")

    # Build frame-level labels: 0=unlabeled, 1=rally, 2=break
    frame_labels = [0] * total_frames
    for seg in gt["segments"]:
        label = 1 if seg["type"] == "rally" else 2
        start = max(0, seg["start_frame"])
        end = min(total_frames, seg["end_frame"])
        for f in range(start, end):
            frame_labels[f] = label

    # Generate windows
    windows = []
    counts = {"rally": 0, "break": 0, "transition": 0}

    for start in range(0, total_frames - window_size + 1, stride):
        end = start + window_size
        window_labels = frame_labels[start:end]

        rally_count = window_labels.count(1)
        break_count = window_labels.count(2)
        total = len(window_labels)

        # Require >75% agreement for a clean label
        if rally_count / total > 0.75:
            label = "rally"
        elif break_count / total > 0.75:
            label = "break"
        else:
            label = "transition"

        counts[label] += 1

        # Only keep clean labels (discard transitions)
        if label == "transition":
            continue

        windows.append({
            "start_frame": start,
            "end_frame": end,
            "label": label,
            "rally_pct": round(rally_count / total, 2),
            "break_pct": round(break_count / total, 2),
        })

    # Build output
    data = {
        "metadata": {
            "source_video": stem,
            "raw_video": str(Path(raw_video).resolve()),
            "near_video": str(Path(near_video).resolve()),
            "far_video": str(Path(far_video).resolve()),
            "ground_truth": str(Path(gt_path).resolve()),
            "fps": fps,
            "total_frames": total_frames,
            "window_size": window_size,
            "stride": stride,
            "threshold": 0.75,
        },
        "windows": windows,
        "summary": {
            "total_windows": len(windows),
            "rally_windows": counts["rally"],
            "break_windows": counts["break"],
            "transition_discarded": counts["transition"],
            "rally_pct": round(counts["rally"] / max(len(windows), 1), 2),
        },
    }

    output_path = out / "rally_windows.json"
    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)

    print(f"\n  Windows generated: {len(windows)}")
    print(f"    Rally:      {counts['rally']:4d} ({counts['rally']/max(len(windows),1):.0%})")
    print(f"    Break:      {counts['break']:4d} ({counts['break']/max(len(windows),1):.0%})")
    print(f"    Transition: {counts['transition']:4d} (discarded)")
    print(f"\n  Output: {output_path}")
    print(f"\n  Train with:")
    print(f"    python train_rally_probe.py --data {output_path} --output-dir runs/rally_v1/")


def merge_datasets(scan_dir: str, output_dir: str):
    """
    Merge multiple per-video rally_windows.json into one training set.

    Each video keeps its own video paths; the merged file just concatenates windows
    with a source_video field so the dataloader knows which video to load from.
    """
    scan = Path(scan_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Find all rally_windows.json (skip merged/)
    sources = sorted([
        p for p in scan.rglob("rally_windows.json")
        if "merged" not in str(p)
    ])

    if not sources:
        print(f"No rally_windows.json found under {scan_dir}")
        return

    print(f"[Merge Rally Datasets]")
    print(f"  Found {len(sources)} datasets")

    all_windows = []
    video_map = {}  # source_video → {raw, near, far}
    total_rally = 0
    total_break = 0

    for src_path in sources:
        with open(src_path) as f:
            data = json.load(f)

        meta = data["metadata"]
        stem = meta["source_video"]
        print(f"\n  [{stem}] {len(data['windows'])} windows")

        # Store video paths for this source
        video_map[stem] = {
            "raw_video": meta["raw_video"],
            "near_video": meta["near_video"],
            "far_video": meta["far_video"],
            "fps": meta["fps"],
            "total_frames": meta["total_frames"],
        }

        # Add source_video to each window
        for w in data["windows"]:
            w["source_video"] = stem
            all_windows.append(w)

        total_rally += data["summary"]["rally_windows"]
        total_break += data["summary"]["break_windows"]

    merged = {
        "metadata": {
            "merged_from": [str(p) for p in sources],
            "num_sources": len(sources),
            "window_size": data["metadata"]["window_size"],
            "stride": data["metadata"]["stride"],
        },
        "video_map": video_map,
        "windows": all_windows,
        "summary": {
            "total_windows": len(all_windows),
            "rally_windows": total_rally,
            "break_windows": total_break,
            "rally_pct": round(total_rally / max(len(all_windows), 1), 2),
        },
    }

    output_path = out / "rally_windows.json"
    with open(output_path, "w") as f:
        json.dump(merged, f, indent=2)

    print(f"\n{'='*60}")
    print(f"Merge Complete")
    print(f"{'='*60}")
    print(f"  Total windows: {len(all_windows)}")
    print(f"    Rally: {total_rally}")
    print(f"    Break: {total_break}")
    print(f"  Output: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Prepare rally/break training data")

    # Single video mode
    parser.add_argument("--ground-truth", help="ground_truth.json from VideoAnnotator")
    parser.add_argument("--raw-video", help="Raw match video")
    parser.add_argument("--near-video", help="Near player crop video")
    parser.add_argument("--far-video", help="Far player crop video")
    parser.add_argument("--output-dir", default="datasets/", help="Output directory")
    parser.add_argument("--window-size", type=int, default=16, help="Frames per window (default: 16)")
    parser.add_argument("--stride", type=int, default=8, help="Window stride (default: 8)")

    # Merge mode
    parser.add_argument("--merge", action="store_true", help="Merge multiple datasets")
    parser.add_argument("--scan-dir", help="Directory to scan for rally_windows.json")

    args = parser.parse_args()

    if args.merge:
        merge_datasets(args.scan_dir or args.output_dir, args.output_dir + "/merged")
    elif args.ground_truth:
        generate_windows(
            args.ground_truth, args.raw_video, args.near_video, args.far_video,
            args.output_dir, args.window_size, args.stride,
        )
    else:
        print("Provide --ground-truth OR --merge")
        parser.print_help()


if __name__ == "__main__":
    main()
