"""
rally_plot.py — 4-panel energy timeline with rally segments.

Panels:
  1. Match energy + rally regions + serve markers
  2. Per-player energy (near vs far)
  3. Court-space displacement (meters/frame) per player
  4. Frame differencing + ready-position indicator
"""

import numpy as np
from pathlib import Path


def plot_energy_with_rallies(
    energies: list,
    rallies: list,
    output_path: str,
    fps: int = 30,
):
    """Generate 4-panel timeline plot."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except ImportError:
        print(
            "[Plot] matplotlib not installed. "
            "Install: pip install matplotlib --break-system-packages"
        )
        return

    timestamps = [e.timestamp_sec for e in energies]
    near_e = [e.near_energy for e in energies]
    far_e = [e.far_energy for e in energies]
    match_e = [e.match_energy for e in energies]
    near_court = [e.near_court_disp for e in energies]
    far_court = [e.far_court_disp for e in energies]
    frame_diff = [e.frame_diff_energy for e in energies]
    both_base = [1.0 if e.both_at_base else 0.0 for e in energies]

    has_frame_diff = any(d > 0 for d in frame_diff)
    n_panels = 4 if has_frame_diff else 3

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
        "frame_diff": "#f59e0b",
        "base": "#3b82f6",
    }

    fig, axes = plt.subplots(
        n_panels, 1, figsize=(18, 3.2 * n_panels), sharex=True
    )
    fig.patch.set_facecolor("#0a0f1a")
    if n_panels == 1:
        axes = [axes]

    def shade_rallies(ax):
        for r in rallies:
            ax.axvspan(r.start_sec, r.end_sec, alpha=0.2, color=colors["rally_bg"])

    def style_ax(ax, ylabel):
        ax.set_facecolor("#0a0f1a")
        ax.set_ylabel(ylabel, color=colors["text"], fontsize=10)
        ax.tick_params(colors=colors["dim"])
        ax.grid(True, alpha=0.15, color=colors["grid"])

    # ─── Panel 1: Match energy + rally regions ───
    ax1 = axes[0]
    ax1.plot(timestamps, match_e, color=colors["match"], linewidth=1, alpha=0.9)
    style_ax(ax1, "Match Energy")
    ax1.set_title(
        f"Rally Segmentation — {len(rallies)} rallies detected",
        color=colors["text"], fontsize=13, fontweight="bold", pad=10,
    )
    shade_rallies(ax1)

    for r in rallies:
        mid = (r.start_sec + r.end_sec) / 2
        ymax = ax1.get_ylim()[1] if ax1.get_ylim()[1] > 0 else 1.0
        ax1.text(
            mid, ymax * 0.92, f"R{r.rally_idx}",
            ha="center", va="top", fontsize=8, color=colors["text"], alpha=0.7,
        )
        if r.server in ("near", "far"):
            ax1.axvline(
                r.start_sec, color=colors[f"serve_{r.server}"],
                linewidth=1.5, linestyle="--", alpha=0.5,
            )

    # ─── Panel 2: Per-player energy ───
    ax2 = axes[1]
    ax2.plot(timestamps, near_e, color=colors["near"], linewidth=1, alpha=0.8, label="Near")
    ax2.plot(timestamps, far_e, color=colors["far"], linewidth=1, alpha=0.8, label="Far")
    style_ax(ax2, "Player Energy")
    ax2.legend(
        loc="upper right", fontsize=9,
        facecolor="#111827", edgecolor=colors["grid"], labelcolor=colors["text"],
    )
    shade_rallies(ax2)

    # ─── Panel 3: Court-space displacement ───
    ax3 = axes[2]
    ax3.plot(timestamps, near_court, color=colors["near"], linewidth=0.8, alpha=0.7, label="Near (m/frame)")
    ax3.plot(timestamps, far_court, color=colors["far"], linewidth=0.8, alpha=0.7, label="Far (m/frame)")
    style_ax(ax3, "Court Displacement (m)")
    ax3.legend(
        loc="upper right", fontsize=9,
        facecolor="#111827", edgecolor=colors["grid"], labelcolor=colors["text"],
    )
    shade_rallies(ax3)

    # ─── Panel 4: Frame diff + ready position (if available) ───
    if has_frame_diff:
        ax4 = axes[3]
        ax4.plot(
            timestamps, frame_diff, color=colors["frame_diff"],
            linewidth=0.8, alpha=0.8, label="Frame diff",
        )
        # Ready position as filled region at bottom
        ax4.fill_between(
            timestamps, 0, [b * 0.15 for b in both_base],
            color=colors["base"], alpha=0.4, label="Both at base",
        )
        style_ax(ax4, "Scene Motion / Base")
        ax4.set_xlabel("Time (seconds)", color=colors["text"], fontsize=10)
        ax4.legend(
            loc="upper right", fontsize=9,
            facecolor="#111827", edgecolor=colors["grid"], labelcolor=colors["text"],
        )
        shade_rallies(ax4)
    else:
        axes[-1].set_xlabel("Time (seconds)", color=colors["text"], fontsize=10)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[Plot] Saved {n_panels}-panel energy plot to {output_path}")
