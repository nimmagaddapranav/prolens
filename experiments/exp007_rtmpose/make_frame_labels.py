"""
make_frame_labels.py — Convert any ground_truth.json to per-frame labels.

Reads a ground_truth.json with the standard ProLens segment/shot schema and
produces a flat list of per-frame label strings (one per frame).

Usage:
  python make_frame_labels.py \
      --gt   <path/to/ground_truth.json> \
      --out  <path/to/output_frame_labels.json>

  # matchSaiPushkar:
  python make_frame_labels.py \
      --gt   /home/ubuntu/vjepa2/prolens/inputVideos/matchSaiPushkar/ground_truth.json \
      --out  output/matchSaiPushkar_frame_labels.json

  # IMG_3525:
  python make_frame_labels.py \
      --gt   /home/ubuntu/vjepa2/prolens/videoPreprocessor/ground_truth.json \
      --out  output/IMG_3525_frame_labels.json

The total frame count is read from ground_truth.json["total_frames"] if present;
use --total to override.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

LABEL_ORDER = [
    "break", "rally",
    "low_serve", "high_serve", "flick_serve", "drive_serve",
    "clear", "smash", "drop", "net_shot", "net_kill",
    "lift", "drive", "block",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt",    required=True, help="ground_truth.json")
    ap.add_argument("--out",   required=True, help="Output frame_labels.json")
    ap.add_argument("--total", type=int, default=None,
                    help="Total frame count (overrides value in ground_truth.json)")
    args = ap.parse_args()

    with open(args.gt) as f:
        gt = json.load(f)

    total = args.total or gt.get("total_frames")
    if total is None:
        raise ValueError("--total is required when ground_truth.json has no 'total_frames' field")

    labels = ["break"] * total

    for seg in gt["segments"]:
        s = seg["start_frame"]
        e = seg["end_frame"]

        if seg["type"] == "rally":
            for frm in range(s, min(e + 1, total)):
                labels[frm] = "rally"
            for shot in seg.get("shots", []):
                cs        = shot["clip_start_frame"]
                ce        = shot["clip_end_frame"]
                shot_type = shot["shot_type"]
                for frm in range(cs, min(ce + 1, total)):
                    labels[frm] = shot_type

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"total_frames": total, "labels": labels}, f)
    print(f"Saved → {out_path}")

    counts = Counter(labels)
    print(f"\nFrame label distribution ({total} total):")
    for label in LABEL_ORDER:
        if label in counts:
            pct = counts[label] / total * 100
            print(f"  {label:<14} {counts[label]:>6}  ({pct:5.1f}%)")
    for label, cnt in counts.items():
        if label not in LABEL_ORDER:
            print(f"  {label:<14} {cnt:>6}  ({cnt/total*100:5.1f}%)")


if __name__ == "__main__":
    main()
