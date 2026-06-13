"""
rally_plot.py — Generate motion energy timeline plot with rally segments.

Produces a PNG showing:
  - Near player energy (green line)
  - Far player energy (pink line)
  - Match energy (white line, max of both)
  - Rally segments as shaded regions
  - Serve markers
  - Threshold lines
"""

import numpy as np
from pathlib import Path


def plot_energy_with_rallies(
    energies: list,
    rallies: list,
    output_path: str,
    fps: int = 30,
):
    """
    Generate a timeline plot of motion energy with rally overlays.

    Uses matplotlib (imported here to avoid hard dependency elsewhere).
    """
    try:
        import matplotlib

        matplotlib.use("Agg")  # non-interactive backend
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except ImportError:
        print(
            "[Plot] matplotlib not installed. "
            "Install with: pip install matplotlib --break-system-packages"
        )
        return

    timestamps = [e.timestamp_sec for e in energies]
    near_e = [e.near_energy for e in energies]
    far_e = [e.far_energy for e in energies]
    match_e = [e.match_energy for e in energies]

    # ─── Create figure ───
    fig, axes = plt.subplots(3, 1, figsize=(18, 10), sharex=True)
    fig.patch.set_facecolor("#0a0f1a")

    colors = {
        "near": "#22c55e",
        "far": "#ec4899",
        "match": "#e2e8f0",
        "rally_bg": "#1e3a5f",
        "serve_near": "#22c55e",
        "serve_far": "#ec4899",
        "grid": "#1e2a3e",
        "text": "#e2e8f0",
        "dim": "#64748b",
    }

    # ─── Panel 1: Match energy with rally regions ───
    ax1 = axes[0]
    ax1.set_facecolor("#0a0f1a")
    ax1.plot(timestamps, match_e, color=colors["match"], linewidth=1, alpha=0.9)
    ax1.set_ylabel("Match Energy", color=colors["text"], fontsize=10)
    ax1.set_title(
        f"Rally Segmentation — {len(rallies)} rallies detected",
        color=colors["text"], fontsize=13, fontweight="bold", pad=10,
    )

    # Shade rally regions
    for r in rallies:
        ax1.axvspan(
            r.start_sec, r.end_sec,
            alpha=0.25, color=colors["rally_bg"],
        )
        # Rally number label at top
        mid = (r.start_sec + r.end_sec) / 2
        ax1.text(
            mid, ax1.get_ylim()[1] * 0.92 if ax1.get_ylim()[1] > 0 else 0.9,
            f"R{r.rally_idx}",
            ha="center", va="top",
            fontsize=8, color=colors["text"], alpha=0.7,
        )
        # Serve marker
        if r.server in ("near", "far"):
            serve_color = colors[f"serve_{r.server}"]
            ax1.axvline(
                r.start_sec, color=serve_color,
                linewidth=1, linestyle="--", alpha=0.5,
            )

    ax1.tick_params(colors=colors["dim"])
    ax1.grid(True, alpha=0.15, color=colors["grid"])

    # ─── Panel 2: Per-player energy ───
    ax2 = axes[1]
    ax2.set_facecolor("#0a0f1a")
    ax2.plot(
        timestamps, near_e,
        color=colors["near"], linewidth=1, alpha=0.8, label="Near player",
    )
    ax2.plot(
        timestamps, far_e,
        color=colors["far"], linewidth=1, alpha=0.8, label="Far player",
    )
    ax2.set_ylabel("Player Energy", color=colors["text"], fontsize=10)
    ax2.legend(
        loc="upper right", fontsize=9,
        facecolor="#111827", edgecolor=colors["grid"],
        labelcolor=colors["text"],
    )

    for r in rallies:
        ax2.axvspan(r.start_sec, r.end_sec, alpha=0.15, color=colors["rally_bg"])

    ax2.tick_params(colors=colors["dim"])
    ax2.grid(True, alpha=0.15, color=colors["grid"])

    # ─── Panel 3: Foot displacement (raw movement) ───
    ax3 = axes[2]
    ax3.set_facecolor("#0a0f1a")
    near_foot = [e.near_foot_disp for e in energies]
    far_foot = [e.far_foot_disp for e in energies]
    ax3.plot(
        timestamps, near_foot,
        color=colors["near"], linewidth=0.8, alpha=0.7, label="Near foot disp",
    )
    ax3.plot(
        timestamps, far_foot,
        color=colors["far"], linewidth=0.8, alpha=0.7, label="Far foot disp",
    )
    ax3.set_ylabel("Foot Displacement (px)", color=colors["text"], fontsize=10)
    ax3.set_xlabel("Time (seconds)", color=colors["text"], fontsize=10)
    ax3.legend(
        loc="upper right", fontsize=9,
        facecolor="#111827", edgecolor=colors["grid"],
        labelcolor=colors["text"],
    )

    for r in rallies:
        ax3.axvspan(r.start_sec, r.end_sec, alpha=0.15, color=colors["rally_bg"])

    ax3.tick_params(colors=colors["dim"])
    ax3.grid(True, alpha=0.15, color=colors["grid"])

    # ─── Save ───
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[Plot] Saved energy plot to {output_path}")
