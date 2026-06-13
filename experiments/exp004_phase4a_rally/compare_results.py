"""
compare_results.py — Compare V-JEPA 2 vs V-JEPA 2.1 for rally/break detection (exp004).

Reads training_log.json from both runs and produces:
  1. Side-by-side metrics table (best epoch per model)
  2. Val loss curve plot
  3. F1 curve plot
  4. Precision/Recall breakdown

Usage:
    conda run -n vjepa2 python experiments/exp004_phase4a_rally/compare_results.py \\
        --v2-log  phase4/phase4a_rally_detection/runs/rally_v2_merged/training_log.json \\
        --v21-log experiments/exp004_phase4a_rally/runs/rally_v21/training_log.json
"""

import argparse
import json
from pathlib import Path

PROLENS = Path(__file__).resolve().parent.parent.parent

DEFAULT_V2  = str(PROLENS / "phase4/phase4a_rally_detection/runs/rally_v2_merged/training_log.json")
DEFAULT_V21 = str(Path(__file__).parent / "runs/rally_v21/training_log.json")


def load_log(path: str):
    with open(path) as f:
        data = json.load(f)
    return data["config"], data["log"]


def best_epoch(log, metric="val_f1"):
    return max(log, key=lambda e: e[metric])


def print_table(cfg2, log2, cfg21, log21):
    b2  = best_epoch(log2)
    b21 = best_epoch(log21)

    print("\n" + "=" * 70)
    print("  exp004 — Phase 4A Rally Detection: V-JEPA 2 vs V-JEPA 2.1")
    print("=" * 70)
    print(f"  {'Metric':<22} {'V-JEPA 2':>14} {'V-JEPA 2.1':>14}  {'Winner':>10}")
    print(f"  {'-'*22} {'-'*14} {'-'*14}  {'-'*10}")

    rows = [
        ("Best epoch",      b2["epoch"],                  b21["epoch"],                 None),
        ("Val loss",        b2["val_loss"],                b21["val_loss"],              "lower"),
        ("Val accuracy",    f"{b2['val_acc']:.1%}",        f"{b21['val_acc']:.1%}",      "higher"),
        ("Precision",       f"{b2['val_precision']:.1%}",  f"{b21['val_precision']:.1%}","higher"),
        ("Recall",          f"{b2['val_recall']:.1%}",     f"{b21['val_recall']:.1%}",   "higher"),
        ("F1",              f"{b2['val_f1']:.3f}",         f"{b21['val_f1']:.3f}",       "higher"),
    ]

    for label, v2_val, v21_val, direction in rows:
        if direction is None:
            winner = ""
        else:
            try:
                raw2  = float(str(v2_val).strip('%')) / (100 if '%' in str(v2_val) else 1)
                raw21 = float(str(v21_val).strip('%')) / (100 if '%' in str(v21_val) else 1)
                if direction == "higher":
                    winner = "V-JEPA 2.1 ✓" if raw21 > raw2 else ("V-JEPA 2 ✓" if raw2 > raw21 else "tie")
                else:
                    winner = "V-JEPA 2.1 ✓" if raw21 < raw2 else ("V-JEPA 2 ✓" if raw2 < raw21 else "tie")
            except Exception:
                winner = ""
        print(f"  {label:<22} {str(v2_val):>14} {str(v21_val):>14}  {winner:>10}")

    print("=" * 70)

    # Recommendation
    f1_2  = b2["val_f1"]
    f1_21 = b21["val_f1"]
    delta = abs(f1_21 - f1_2)
    if delta < 0.02:
        print(f"\n  VERDICT: Too close to call (ΔF1={delta:.3f} < 0.02).")
        print(f"  → Keep V-JEPA 2 (simpler, faster inference at 224px).")
    elif f1_21 > f1_2:
        print(f"\n  VERDICT: V-JEPA 2.1 wins (ΔF1=+{delta:.3f}).")
        print(f"  → Promote train_rally_probe_v21.py to phase4a main pipeline.")
    else:
        print(f"\n  VERDICT: V-JEPA 2 wins (ΔF1=+{delta:.3f}).")
        print(f"  → Keep existing train_rally_probe.py in phase4a.")


def plot_curves(log2, log21, out_path: str):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        epochs2  = [e["epoch"] for e in log2]
        epochs21 = [e["epoch"] for e in log21]

        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        fig.suptitle("exp004 — Phase 4A Rally Detection: V-JEPA 2 vs V-JEPA 2.1", fontsize=13)

        # Val loss
        axes[0].plot(epochs2,  [e["val_loss"] for e in log2],  label="V-JEPA 2",   color="royalblue")
        axes[0].plot(epochs21, [e["val_loss"] for e in log21], label="V-JEPA 2.1", color="tomato", linestyle="--")
        axes[0].set_title("Val Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # F1
        axes[1].plot(epochs2,  [e["val_f1"] for e in log2],  label="V-JEPA 2",   color="royalblue")
        axes[1].plot(epochs21, [e["val_f1"] for e in log21], label="V-JEPA 2.1", color="tomato", linestyle="--")
        axes[1].set_title("Val F1")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylim(0, 1.05)
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        # Precision vs Recall (final epoch dots + best epoch stars)
        b2  = best_epoch(log2)
        b21 = best_epoch(log21)
        axes[2].scatter([b2["val_recall"]],  [b2["val_precision"]],  s=150, marker="*",
                        color="royalblue", label=f"V-JEPA 2 best (ep{b2['epoch']})",  zorder=5)
        axes[2].scatter([b21["val_recall"]], [b21["val_precision"]], s=150, marker="*",
                        color="tomato",    label=f"V-JEPA 2.1 best (ep{b21['epoch']})", zorder=5)
        # Plot all epochs as small dots
        axes[2].scatter([e["val_recall"] for e in log2],  [e["val_precision"] for e in log2],
                        s=20, alpha=0.4, color="royalblue")
        axes[2].scatter([e["val_recall"] for e in log21], [e["val_precision"] for e in log21],
                        s=20, alpha=0.4, color="tomato")
        axes[2].set_title("Precision vs Recall")
        axes[2].set_xlabel("Recall")
        axes[2].set_ylabel("Precision")
        axes[2].set_xlim(0, 1.05)
        axes[2].set_ylim(0, 1.05)
        axes[2].legend(fontsize=8)
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(out_path, dpi=120, bbox_inches="tight")
        print(f"\n  Plot saved: {out_path}")

    except ImportError:
        print("\n  (matplotlib not available — skipping plot)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v2-log",  default=DEFAULT_V2)
    parser.add_argument("--v21-log", default=DEFAULT_V21)
    parser.add_argument("--plot",    default=str(Path(__file__).parent / "comparison_curves.png"))
    args = parser.parse_args()

    missing = [p for p in [args.v2_log, args.v21_log] if not Path(p).exists()]
    if missing:
        print("Missing training logs:")
        for m in missing:
            print(f"  {m}")
        print("\nTrain both models first:")
        print("  V-JEPA 2:   conda run -n vjepa2   python phase4/phase4a_rally_detection/train_rally_probe.py \\")
        print("                  --data phase4/phase4a_rally_detection/datasets/merged/rally_windows.json \\")
        print("                  --output-dir phase4/phase4a_rally_detection/runs/rally_v2_merged/ --epochs 30")
        print()
        print("  V-JEPA 2.1: conda run -n vjepa2.1 python experiments/exp004_phase4a_rally/train_rally_probe_v21.py \\")
        print("                  --data phase4/phase4a_rally_detection/datasets/merged/rally_windows.json \\")
        print("                  --output-dir experiments/exp004_phase4a_rally/runs/rally_v21/ --epochs 30")
        return

    cfg2,  log2  = load_log(args.v2_log)
    cfg21, log21 = load_log(args.v21_log)

    print_table(cfg2, log2, cfg21, log21)
    plot_curves(log2, log21, args.plot)


if __name__ == "__main__":
    main()
