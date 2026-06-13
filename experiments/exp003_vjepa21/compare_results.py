"""
compare_results.py — Side-by-side comparison of V-JEPA 2 vs V-JEPA 2.1 probe training.

Reads training_log.json from both runs and prints a comparison table.
Optionally plots learning curves if matplotlib is available.

Usage:
    conda run -n vjepa2 python experiments/exp003_vjepa21/compare_results.py

    # Custom paths:
    conda run -n vjepa2 python experiments/exp003_vjepa21/compare_results.py \
        --v2-log   videoPreprocessor/runs/shot_v1/training_log.json \
        --v21-log  videoPreprocessor/runs/shot_v21/training_log.json
"""

import argparse
import json
from pathlib import Path


PROLENS = Path(__file__).parent.parent.parent


def load_log(path: str) -> list[dict]:
    """Load training_log.json. Returns list of epoch dicts."""
    p = Path(path)
    if not p.exists():
        return []
    with open(p) as f:
        data = json.load(f)
    # Support both bare list and {"log": [...]} format
    return data.get("log", data) if isinstance(data, dict) else data


def best_epoch(log: list[dict]) -> dict | None:
    if not log:
        return None
    return min(log, key=lambda r: r.get("val_loss", float("inf")))


def print_comparison(v2_log, v21_log, v2_label="V-JEPA 2 (vitl 256px)", v21_label="V-JEPA 2.1 (vitl 384px)"):
    b2  = best_epoch(v2_log)
    b21 = best_epoch(v21_log)

    print(f"\n{'='*70}")
    print(f"  exp003 — V-JEPA 2 vs V-JEPA 2.1: Shot Probe Comparison")
    print(f"{'='*70}")

    # Header
    print(f"\n  {'Metric':<30}  {'V-JEPA 2':>15}  {'V-JEPA 2.1':>15}  {'Delta':>10}")
    print(f"  {'-'*30}  {'-'*15}  {'-'*15}  {'-'*10}")

    def row(label, fn, fmt="{:.4f}", higher_better=False):
        v2_val  = fn(b2)  if b2  else None
        v21_val = fn(b21) if b21 else None
        v2_str  = fmt.format(v2_val)  if v2_val  is not None else "N/A"
        v21_str = fmt.format(v21_val) if v21_val is not None else "N/A"
        if v2_val is not None and v21_val is not None:
            delta = v21_val - v2_val
            sign  = "+" if delta > 0 else ""
            delta_str = f"{sign}{fmt.format(delta)}"
            better = (delta > 0) == higher_better
            flag = " ✓" if better else (" ✗" if abs(delta) > 0.002 else "  ~")
        else:
            delta_str = "N/A"
            flag = ""
        print(f"  {label:<30}  {v2_str:>15}  {v21_str:>15}  {delta_str:>10}{flag}")

    row("Best val loss",       lambda r: r.get("val_loss"),  higher_better=False)
    row("Best val accuracy",   lambda r: r.get("val_acc"),   fmt="{:.1%}", higher_better=True)
    row("Best epoch",          lambda r: r.get("epoch"),     fmt="{:.0f}", higher_better=False)

    n2  = len(v2_log)
    n21 = len(v21_log)
    print(f"\n  {'Epochs trained':<30}  {n2:>15}  {n21:>15}")

    # Final epoch stats
    if v2_log:
        last2 = v2_log[-1]
        print(f"\n  [V-JEPA 2]   Final epoch: train={last2.get('train_loss',0):.4f}  "
              f"val={last2.get('val_loss',0):.4f}")
    if v21_log:
        last21 = v21_log[-1]
        print(f"  [V-JEPA 2.1] Final epoch: train={last21.get('train_loss',0):.4f}  "
              f"val={last21.get('val_loss',0):.4f}")

    print(f"\n{'='*70}")

    # Verdict
    if b2 and b21:
        v2_vl  = b2.get("val_loss",  float("inf"))
        v21_vl = b21.get("val_loss", float("inf"))
        v2_acc  = b2.get("val_acc",  0)
        v21_acc = b21.get("val_acc", 0)

        print(f"\n  VERDICT:")
        if v21_vl < v2_vl and v21_acc > v2_acc:
            print(f"  V-JEPA 2.1 is BETTER on both metrics.")
            print(f"  → Consider integrating vjepa2.1 checkpoint into main pipeline.")
            print(f"  → Update VJEPA_MODEL in pipeline_runner.py + train_shot_probe.py.")
        elif v21_vl < v2_vl:
            print(f"  V-JEPA 2.1 has lower val loss but mixed accuracy.")
            print(f"  → Collect more data and retrain before deciding.")
        elif v21_acc > v2_acc:
            print(f"  V-JEPA 2.1 has higher accuracy but higher loss — possible calibration diff.")
            print(f"  → Check per-class accuracy with --detailed flag.")
        else:
            print(f"  V-JEPA 2 and V-JEPA 2.1 are comparable on this dataset size.")
            print(f"  → More training data needed to see statistically significant difference.")
            print(f"  → Collect 10+ more annotated videos and re-run exp003.")
        print(f"{'='*70}\n")
    else:
        missing = []
        if not b2:  missing.append("V-JEPA 2 (run shot_v1 training first)")
        if not b21: missing.append("V-JEPA 2.1 (run train_probe_v21.sh first)")
        print(f"\n  Missing data: {', '.join(missing)}")
        print(f"{'='*70}\n")


def plot_curves(v2_log, v21_log):
    try:
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        fig.suptitle("V-JEPA 2 vs V-JEPA 2.1 — Shot Probe Training (exp003)")

        for log, label, color in [
            (v2_log,  "V-JEPA 2 (256px)",  "royalblue"),
            (v21_log, "V-JEPA 2.1 (384px)", "tomato"),
        ]:
            if not log:
                continue
            epochs     = [r["epoch"]     for r in log]
            val_losses = [r["val_loss"]   for r in log]
            val_accs   = [r.get("val_acc", 0) for r in log]

            ax1.plot(epochs, val_losses, label=label, color=color, linewidth=2)
            ax2.plot(epochs, val_accs,   label=label, color=color, linewidth=2)

        ax1.set_title("Validation Loss")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        ax2.set_title("Validation Accuracy")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Accuracy")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        out = Path(__file__).parent / "comparison_curves.png"
        plt.tight_layout()
        plt.savefig(out, dpi=150, bbox_inches="tight")
        print(f"  Plot saved: {out}")
        plt.close()

    except ImportError:
        print("  (matplotlib not available — skipping plot)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v2-log",  default=str(PROLENS / "videoPreprocessor/runs/shot_v1_exp003/training_log.json"))
    parser.add_argument("--v21-log", default=str(PROLENS / "videoPreprocessor/runs/shot_v21/training_log.json"))
    parser.add_argument("--plot",    action="store_true", help="Save learning curve plot")
    args = parser.parse_args()

    v2_log  = load_log(args.v2_log)
    v21_log = load_log(args.v21_log)

    print_comparison(v2_log, v21_log)

    if args.plot:
        plot_curves(v2_log, v21_log)


if __name__ == "__main__":
    main()
