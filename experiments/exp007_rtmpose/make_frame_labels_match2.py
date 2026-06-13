"""
make_frame_labels_match2.py — Convert match2 ground_truth.json to per-frame labels.
Output: output/match2_frame_labels.json
"""

import json
from collections import Counter
from pathlib import Path

GT     = Path("/home/ubuntu/vjepa2/prolens/inputVideos/match2/ground_truth.json")
OUTPUT = Path(__file__).parent / "output/match2_frame_labels.json"

TOTAL = 2680

with open(GT) as f:
    gt = json.load(f)

labels = ["break"] * TOTAL

for seg in gt["segments"]:
    s = seg["start_frame"]
    e = seg["end_frame"]

    if seg["type"] == "rally":
        for f in range(s, min(e + 1, TOTAL)):
            labels[f] = "rally"
        for shot in seg.get("shots", []):
            cs = shot["clip_start_frame"]
            ce = shot["clip_end_frame"]
            shot_type = shot["shot_type"]
            for f in range(cs, min(ce + 1, TOTAL)):
                labels[f] = shot_type

OUTPUT.parent.mkdir(exist_ok=True)
out = {"total_frames": TOTAL, "labels": labels}
with open(OUTPUT, "w") as f:
    json.dump(out, f)
print(f"Saved → {OUTPUT}")

counts = Counter(labels)
order = ["break", "rally",
         "low_serve", "high_serve", "flick_serve", "drive_serve",
         "clear", "smash", "drop", "net_shot", "net_kill",
         "lift", "drive", "block"]
print(f"\nFrame label distribution ({TOTAL} total):")
for label in order:
    if label in counts:
        pct = counts[label] / TOTAL * 100
        print(f"  {label:<14} {counts[label]:>5}  ({pct:5.1f}%)")
