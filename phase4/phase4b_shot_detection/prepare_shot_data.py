"""
prepare_shot_data.py — Generate sliding-window training labels for shot moment detection.

Within each rally, slides a window and labels it:
  - "shot" if the window overlaps significantly with a ground truth shot clip
  - "no_shot" otherwise

Also labels which player (near/far) for shot windows, enabling player-aware detection.

Usage:
    python prepare_shot_data.py \
        --ground-truth ../../videoPreprocessor/ground_truth.json \
        --raw-video ../../IMG_3525.mp4 \
        --near-video ../../videoPreprocessor/output/IMG_3525_near.mp4 \
        --far-video ../../videoPreprocessor/output/IMG_3525_far.mp4 \
        --output-dir datasets/IMG_3525/

    # Merge multiple videos
    python prepare_shot_data.py \
        --merge --scan-dir datasets/ --output-dir datasets/merged/
"""

import json
import argparse
from pathlib import Path


def compute_overlap(win_start, win_end, shot_start, shot_end):
    """Compute fraction of window that overlaps with a shot clip."""
    overlap_start = max(win_start, shot_start)
    overlap_end = min(win_end, shot_end)
    overlap = max(0, overlap_end - overlap_start)
    win_size = win_end - win_start
    return overlap / win_size if win_size > 0 else 0


def generate_windows(gt_path: str, raw_video: str, near_video: str, far_video: str,
                     output_dir: str, window_size: int = 16, stride: int = 4):
    """
    Generate sliding-window labels for shot detection.

    Strategy:
      - Only generate windows WITHIN rally segments (breaks have no shots)
      - A window is labeled "shot" if >50% overlaps with a ground truth shot clip
      - Shot windows also get the player label (near/far) and shot_type
      - Negative mining: "no_shot" windows are sampled from gaps between shots

    Uses a smaller stride (4 frames) than rally detection for finer temporal precision.
    """
    with open(gt_path) as f:
        gt = json.load(f)

    fps = gt["metadata"]["fps"]
    total_frames = gt["metadata"]["total_frames"]
    stem = Path(raw_video).stem

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"[Prepare Shot Detection Data]")
    print(f"  Ground truth: {gt_path}")
    print(f"  Video: {raw_video} ({total_frames} frames, {fps} fps)")
    print(f"  Window: {window_size} frames ({window_size/fps:.2f}s), stride {stride}")

    windows = []
    counts = {"shot": 0, "no_shot": 0}
    player_counts = {"near": 0, "far": 0}

    for seg in gt["segments"]:
        if seg["type"] != "rally":
            continue

        rally_start = seg["start_frame"]
        rally_end = seg["end_frame"]
        shots = seg.get("shots", [])

        # Build list of shot frame ranges in this rally
        shot_ranges = []
        for shot in shots:
            shot_ranges.append({
                "start": shot["clip_start_frame"],
                "end": shot["clip_end_frame"],
                "player": shot["player"],
                "is_serve": shot["is_serve"],
                "shot_type": shot["shot_type"],
                "shot_idx": shot["shot_idx"],
            })

        # Slide window within this rally
        for win_start in range(rally_start, rally_end - window_size + 1, stride):
            win_end = win_start + window_size

            # Check overlap with each shot
            best_overlap = 0
            best_shot = None

            for sr in shot_ranges:
                overlap = compute_overlap(win_start, win_end, sr["start"], sr["end"])
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_shot = sr

            # Label the window
            if best_overlap > 0.50 and best_shot is not None:
                label = "shot"
                counts["shot"] += 1
                player_counts[best_shot["player"]] += 1

                window = {
                    "start_frame": win_start,
                    "end_frame": win_end,
                    "label": label,
                    "player": best_shot["player"],
                    "is_serve": best_shot["is_serve"],
                    "shot_type": best_shot["shot_type"],
                    "shot_idx": best_shot["shot_idx"],
                    "rally_idx": seg["idx"],
                    "overlap": round(best_overlap, 2),
                }
            else:
                label = "no_shot"
                counts["no_shot"] += 1

                window = {
                    "start_frame": win_start,
                    "end_frame": win_end,
                    "label": label,
                    "player": None,
                    "is_serve": False,
                    "shot_type": None,
                    "shot_idx": None,
                    "rally_idx": seg["idx"],
                    "overlap": round(best_overlap, 2),
                }

            windows.append(window)

    # Balance check — shots are sparse, no_shot will dominate
    # Optionally downsample no_shot to 2:1 ratio (no_shot:shot)
    import random
    random.seed(42)

    shot_windows = [w for w in windows if w["label"] == "shot"]
    no_shot_windows = [w for w in windows if w["label"] == "no_shot"]

    max_negatives = len(shot_windows) * 3  # 3:1 ratio
    if len(no_shot_windows) > max_negatives:
        no_shot_sampled = random.sample(no_shot_windows, max_negatives)
        balanced_windows = shot_windows + no_shot_sampled
        random.shuffle(balanced_windows)
        print(f"\n  Balancing: {len(no_shot_windows)} no_shot → {max_negatives} (3:1 ratio)")
    else:
        balanced_windows = windows

    # Recount after balancing
    final_shot = sum(1 for w in balanced_windows if w["label"] == "shot")
    final_noshot = sum(1 for w in balanced_windows if w["label"] == "no_shot")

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
            "overlap_threshold": 0.50,
            "negative_ratio": 3,
        },
        "windows": balanced_windows,
        "summary": {
            "total_windows": len(balanced_windows),
            "shot_windows": final_shot,
            "no_shot_windows": final_noshot,
            "shot_pct": round(final_shot / max(len(balanced_windows), 1), 2),
            "player_counts": player_counts,
            "original_total": len(windows),
            "original_shot": counts["shot"],
            "original_no_shot": counts["no_shot"],
        },
    }

    output_path = out / "shot_windows.json"
    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)

    print(f"\n  Total windows (before balancing): {len(windows)}")
    print(f"    Shot:    {counts['shot']:4d}")
    print(f"    No shot: {counts['no_shot']:4d}")
    print(f"\n  After balancing (3:1 ratio): {len(balanced_windows)}")
    print(f"    Shot:    {final_shot:4d} ({final_shot/max(len(balanced_windows),1):.0%})")
    print(f"    No shot: {final_noshot:4d} ({final_noshot/max(len(balanced_windows),1):.0%})")
    print(f"    Players: near={player_counts['near']}, far={player_counts['far']}")
    print(f"\n  Output: {output_path}")
    print(f"\n  Train with:")
    print(f"    python train_shot_detector.py --data {output_path} --output-dir runs/shot_det_v1/")


def merge_datasets(scan_dir: str, output_dir: str):
    """Merge multiple per-video shot_windows.json into one training set."""
    scan = Path(scan_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    sources = sorted([
        p for p in scan.rglob("shot_windows.json")
        if "merged" not in str(p)
    ])

    if not sources:
        print(f"No shot_windows.json found under {scan_dir}")
        return

    print(f"[Merge Shot Detection Datasets]")
    print(f"  Found {len(sources)} datasets")

    all_windows = []
    video_map = {}
    total_shot = 0
    total_noshot = 0

    for src_path in sources:
        with open(src_path) as f:
            data = json.load(f)

        meta = data["metadata"]
        stem = meta["source_video"]
        print(f"\n  [{stem}] {len(data['windows'])} windows")

        video_map[stem] = {
            "raw_video": meta["raw_video"],
            "near_video": meta["near_video"],
            "far_video": meta["far_video"],
            "fps": meta["fps"],
            "total_frames": meta["total_frames"],
        }

        for w in data["windows"]:
            w["source_video"] = stem
            all_windows.append(w)

        total_shot += data["summary"]["shot_windows"]
        total_noshot += data["summary"]["no_shot_windows"]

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
            "shot_windows": total_shot,
            "no_shot_windows": total_noshot,
            "shot_pct": round(total_shot / max(len(all_windows), 1), 2),
        },
    }

    output_path = out / "shot_windows.json"
    with open(output_path, "w") as f:
        json.dump(merged, f, indent=2)

    print(f"\n{'='*60}")
    print(f"Merge Complete: {len(all_windows)} windows (shot={total_shot}, no_shot={total_noshot})")
    print(f"  Output: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Prepare shot detection training data")
    parser.add_argument("--ground-truth", help="ground_truth.json")
    parser.add_argument("--raw-video", help="Raw match video")
    parser.add_argument("--near-video", help="Near player crop video")
    parser.add_argument("--far-video", help="Far player crop video")
    parser.add_argument("--output-dir", default="datasets/")
    parser.add_argument("--window-size", type=int, default=16)
    parser.add_argument("--stride", type=int, default=4, help="Smaller stride for finer detection (default: 4)")
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--scan-dir", help="Directory to scan for merging")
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
