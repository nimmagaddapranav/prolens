#!/usr/bin/env python3
"""
build_merged_v6.py — Rebuild merged dataset with v6 bbox-fixed labels for our 51 images.

Strategy:
  - Copy merged_dataset/ → merged_dataset_v6/
  - For each of our 51 images (labels named N.txt in merged_dataset):
      replace bbox fields (1-4) with the corrected values from court_keypoint_dataset_v6.json
  - Roboflow labels are untouched
  - data.yaml updated to point to merged_dataset_v6/
"""

import json
import shutil
from pathlib import Path

EXP = Path(__file__).parent
SRC_MERGED  = EXP / "merged_dataset"
DST_MERGED  = EXP / "merged_dataset_v6"
V6_JSON     = EXP / "raw_data/court_keypoint_dataset_v6.json"


def load_v6_bboxes() -> dict:
    """Return {stem: (cx, cy, w, h)} for all images in v6 JSON."""
    with open(V6_JSON) as f:
        data = json.load(f)
    bboxes = {}
    for img_name, label in data["yolo_labels"].items():
        parts = label.strip().split()
        stem = Path(img_name).stem          # "1.png" → "1"
        bboxes[stem] = tuple(parts[1:5])    # (cx, cy, w, h) as strings, full precision
    return bboxes


def is_our_image(stem: str) -> bool:
    """Our 51 images are named with plain integers (1, 2, ..., 51)."""
    try:
        int(stem)
        return True
    except ValueError:
        return False


def patch_bbox(label_line: str, cx: str, cy: str, w: str, h: str) -> str:
    parts = label_line.strip().split()
    parts[1], parts[2], parts[3], parts[4] = cx, cy, w, h
    return " ".join(parts)


def main():
    v6_bboxes = load_v6_bboxes()
    print(f"Loaded v6 bboxes for {len(v6_bboxes)} images")

    # Copy entire merged_dataset → merged_dataset_v6
    if DST_MERGED.exists():
        shutil.rmtree(DST_MERGED)
    shutil.copytree(SRC_MERGED, DST_MERGED)
    print(f"Copied {SRC_MERGED} → {DST_MERGED}")

    # Patch bbox in our 51 image labels (both train and val)
    patched, skipped, not_found = [], [], []

    for split in ("train", "val"):
        labels_dir = DST_MERGED / split / "labels"
        if not labels_dir.exists():
            continue
        for lbl_path in sorted(labels_dir.glob("*.txt")):
            stem = lbl_path.stem
            if not is_our_image(stem):
                continue
            if stem not in v6_bboxes:
                not_found.append(stem)
                continue
            cx, cy, w, h = v6_bboxes[stem]
            old_text = lbl_path.read_text().strip()
            new_text = patch_bbox(old_text, cx, cy, w, h)
            lbl_path.write_text(new_text + "\n")
            # Log change
            old_parts = old_text.split()
            patched.append((split, stem, old_parts[1], old_parts[2], old_parts[3], old_parts[4],
                            cx, cy, w, h))

    print(f"\nPatched : {len(patched)} labels")
    print(f"Skipped : {len(skipped)}")
    print(f"Not found in v6: {not_found}")

    print("\nSample bbox changes (old → new):")
    for row in patched[:8]:
        split, stem, ocx, ocy, ow, oh, ncx, ncy, nw, nh = row
        print(f"  [{split}] {stem}.png")
        print(f"    old: cx={ocx} cy={ocy} w={ow} h={oh}")
        print(f"    new: cx={ncx} cy={ncy} w={nw} h={nh}")

    # Update data.yaml to point to new directory
    yaml_path = DST_MERGED / "data.yaml"
    yaml_text = yaml_path.read_text()
    yaml_text = yaml_text.replace(str(SRC_MERGED), str(DST_MERGED))
    yaml_path.write_text(yaml_text)
    print(f"\nUpdated data.yaml → {yaml_path}")

    # Count totals
    train_count = len(list((DST_MERGED / "train" / "labels").glob("*.txt")))
    val_count   = len(list((DST_MERGED / "val"   / "labels").glob("*.txt")))
    print(f"\nDataset: {train_count} train / {val_count} val labels")
    print(f"Done → {DST_MERGED}")


if __name__ == "__main__":
    main()
