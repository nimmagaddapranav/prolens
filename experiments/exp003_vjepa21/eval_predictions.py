"""
eval_predictions.py — Side-by-side prediction comparison + confusion matrix.

Usage:
    python experiments/exp003_vjepa21/eval_predictions.py \
        --v2  experiments/exp003_vjepa21/preds_v2.json \
        --v21 experiments/exp003_vjepa21/preds_v21.json
"""

import json
import argparse
from collections import defaultdict

SHOT_TYPES = [
    "low_serve", "high_serve", "flick_serve", "drive_serve",
    "clear", "smash", "drop",
    "net_shot", "net_kill",
    "lift", "drive", "block",
]


def load(path):
    with open(path) as f:
        return json.load(f)


def per_shot_table(shots_v2, shots_v21):
    print("\n" + "="*90)
    print(f"  {'#':>3}  {'Clip':<28}  {'Ground Truth':<14}  {'V-JEPA 2':<16}  {'V-JEPA 2.1':<16}")
    print("="*90)
    for s2, s21 in zip(shots_v2, shots_v21):
        gt   = s2["predictions"]["shot_type"].get("ground_truth", "?")
        p2   = s2["predictions"]["shot_type"]["prediction"]
        p21  = s21["predictions"]["shot_type"]["prediction"]
        c2   = s2["predictions"]["shot_type"]["confidence"]
        c21  = s21["predictions"]["shot_type"]["confidence"]
        ok2  = "✓" if p2  == gt else "✗"
        ok21 = "✓" if p21 == gt else "✗"
        clip = s2.get("clip_name", s2.get("shot_id", "?"))[:28]
        print(f"  {s2.get('shot_idx', '?'):>3}  {clip:<28}  {gt:<14}  "
              f"{ok2} {p2:<12} {c2:.0%}  {ok21} {p21:<12} {c21:.0%}")


def accuracy_table(shots_v2, shots_v21):
    heads = ["shot_type", "technique", "direction", "width", "court_side"]
    print("\n" + "="*60)
    print(f"  {'Head':<14}  {'V-JEPA 2':>10}  {'V-JEPA 2.1':>12}  {'Delta':>8}")
    print("="*60)
    for h in heads:
        ok2  = sum(1 for s in shots_v2  if s["predictions"][h].get("correct"))
        ok21 = sum(1 for s in shots_v21 if s["predictions"][h].get("correct"))
        n = len(shots_v2)
        a2  = ok2  / n
        a21 = ok21 / n
        delta = a21 - a2
        arrow = "↑" if delta > 0 else ("↓" if delta < 0 else "=")
        print(f"  {h:<14}  {a2:>9.1%}  {a21:>11.1%}  {arrow}{abs(delta):>6.1%}")


def confusion_matrix(shots_v2, shots_v21):
    # Only show shot types that actually appear
    gt_types  = sorted({s["predictions"]["shot_type"].get("ground_truth","?") for s in shots_v2} - {"?"})

    for label, shots in [("V-JEPA 2", shots_v2), ("V-JEPA 2.1", shots_v21)]:
        matrix = defaultdict(lambda: defaultdict(int))
        for s in shots:
            gt   = s["predictions"]["shot_type"].get("ground_truth", "?")
            pred = s["predictions"]["shot_type"]["prediction"]
            if gt != "?":
                matrix[gt][pred] += 1

        # Collect all predicted types
        pred_types = sorted({p for row in matrix.values() for p in row})

        print(f"\n  Confusion matrix — {label}  (rows=GT, cols=predicted)")
        header = f"  {'GT \\ Pred':<16}" + "".join(f"{t[:8]:>9}" for t in pred_types)
        print(header)
        print("  " + "-" * (len(header) - 2))
        for gt in gt_types:
            row = f"  {gt:<16}"
            for pred in pred_types:
                val = matrix[gt][pred]
                marker = f"[{val}]" if gt == pred else f" {val} "
                row += f"{marker:>9}"
            total = sum(matrix[gt].values())
            acc = matrix[gt].get(gt, 0) / total if total else 0
            row += f"  ({acc:.0%} of {total})"
            print(row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v2",  default="experiments/exp003_vjepa21/preds_v2.json")
    parser.add_argument("--v21", default="experiments/exp003_vjepa21/preds_v21.json")
    args = parser.parse_args()

    d2  = load(args.v2)
    d21 = load(args.v21)

    shots_v2  = d2["shots"]
    shots_v21 = d21["shots"]

    print("\n" + "="*90)
    print("  exp003 — Per-Shot Prediction Analysis: V-JEPA 2 vs V-JEPA 2.1")
    print("="*90)
    print(f"  Total clips: {len(shots_v2)}  |  V-JEPA 2 model: ep{d2.get('model_info',{}).get('best_epoch','?')}  "
          f"|  V-JEPA 2.1 model: ep{d21.get('model_info',{}).get('best_epoch','?')}")

    per_shot_table(shots_v2, shots_v21)
    accuracy_table(shots_v2, shots_v21)
    confusion_matrix(shots_v2, shots_v21)

    # Disagreement analysis
    disagree = [(s2, s21) for s2, s21 in zip(shots_v2, shots_v21)
                if s2["predictions"]["shot_type"]["prediction"] !=
                   s21["predictions"]["shot_type"]["prediction"]]
    print(f"\n  Models disagree on {len(disagree)}/{len(shots_v2)} clips "
          f"({len(disagree)/len(shots_v2):.0%})")

    # V-JEPA 2.1 correct where V-JEPA 2 wrong
    v21_wins = [(s2, s21) for s2, s21 in zip(shots_v2, shots_v21)
                if not s2["predictions"]["shot_type"].get("correct") and
                   s21["predictions"]["shot_type"].get("correct")]
    v2_wins  = [(s2, s21) for s2, s21 in zip(shots_v2, shots_v21)
                if s2["predictions"]["shot_type"].get("correct") and
                   not s21["predictions"]["shot_type"].get("correct")]

    print(f"  V-JEPA 2.1 correct where V-JEPA 2 wrong: {len(v21_wins)}")
    print(f"  V-JEPA 2 correct where V-JEPA 2.1 wrong: {len(v2_wins)}")
    if v21_wins:
        print(f"  V-JEPA 2.1 wins on:")
        for s2, s21 in v21_wins:
            gt = s21["predictions"]["shot_type"].get("ground_truth","?")
            p21 = s21["predictions"]["shot_type"]["prediction"]
            p2  = s2["predictions"]["shot_type"]["prediction"]
            clip = s2.get("clip_name", s2.get("shot_id","?"))
            print(f"    {clip}: GT={gt}  v2={p2}  v21={p21} ✓")


if __name__ == "__main__":
    main()
