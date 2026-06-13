"""
rally_plot.py — 5-panel timeline showing dual-channel detection.

Panels:
  1. Dual channels: break_score (orange) + rally_energy (green) + state_score (white)
  2. Court-space displacement per player
  3. Inter-player distance + net/service indicators
  4. Speed + walking/explosive classifiers
  5. Body posture + frame differencing + arm-raised
"""

import numpy as np


def plot_energy_with_rallies(
    energies: list, rallies: list, output_path: str, fps: int = 30,
):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[Plot] pip install matplotlib --break-system-packages")
        return

    t = [e.timestamp_sec for e in energies]

    c = {
        "near": "#22c55e", "far": "#ec4899",
        "break_ch": "#f59e0b", "rally_ch": "#22c55e", "state": "#e2e8f0",
        "rally_bg": "#1e3a5f", "break_bg": "#5f3a1e",
        "grid": "#1e2a3e", "text": "#e2e8f0", "dim": "#64748b",
        "dist": "#06b6d4", "net": "#8b5cf6", "svc": "#f97316",
        "walk": "#22d3ee", "explosive": "#ef4444",
        "frame_diff": "#f59e0b", "body": "#a78bfa",
        "conf_break": "#f59e0b", "conf_rally": "#22c55e",
    }

    fig, axes = plt.subplots(5, 1, figsize=(20, 16), sharex=True)
    fig.patch.set_facecolor("#0a0f1a")

    def style(ax, ylabel):
        ax.set_facecolor("#0a0f1a")
        ax.set_ylabel(ylabel, color=c["text"], fontsize=10)
        ax.tick_params(colors=c["dim"], labelsize=8)
        ax.grid(True, alpha=0.12, color=c["grid"])

    def shade(ax):
        for r in rallies:
            ax.axvspan(r.start_sec, r.end_sec, alpha=0.15, color=c["rally_bg"])

    # ═══ Panel 1: Dual Channels + State Score ═══
    ax1 = axes[0]
    ax1.plot(t, [e.break_score for e in energies],
             color=c["break_ch"], linewidth=1, alpha=0.8, label="Break channel (A)")
    ax1.plot(t, [e.rally_energy for e in energies],
             color=c["rally_ch"], linewidth=1, alpha=0.8, label="Rally channel (B)")

    # State score on secondary y-axis (-1 to +1)
    ax1b = ax1.twinx()
    ax1b.plot(t, [e.state_score for e in energies],
              color=c["state"], linewidth=1.5, alpha=0.9, label="State score")
    ax1b.axhline(0, color=c["dim"], linewidth=0.5, alpha=0.3)
    ax1b.axhline(-0.05, color=c["break_ch"], linewidth=0.7, linestyle="--", alpha=0.3)
    ax1b.axhline(0.05, color=c["rally_ch"], linewidth=0.7, linestyle="--", alpha=0.3)
    ax1b.set_ylabel("State Score", color=c["state"], fontsize=9)
    ax1b.tick_params(colors=c["dim"], labelsize=8)
    ax1b.set_ylim(-0.6, 0.6)

    style(ax1, "Channel Scores")
    ax1.set_title(
        f"Dual-Channel Rally Detection — {len(rallies)} rallies",
        color=c["text"], fontsize=13, fontweight="bold", pad=10)
    shade(ax1)

    # Rally labels
    for r in rallies:
        mid = (r.start_sec + r.end_sec) / 2
        ax1.text(mid, 0.02, f"R{r.rally_idx}", ha="center", fontsize=8,
                 color=c["text"], alpha=0.7)

    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1b.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2,
               loc="upper right", fontsize=8,
               facecolor="#111827", edgecolor=c["grid"], labelcolor=c["text"])

    # ═══ Panel 2: Court displacement ═══
    ax2 = axes[1]
    ax2.plot(t, [e.near_court_disp for e in energies],
             color=c["near"], linewidth=0.8, alpha=0.8, label="Near (m/frame)")
    ax2.plot(t, [e.far_court_disp for e in energies],
             color=c["far"], linewidth=0.8, alpha=0.8, label="Far (m/frame)")
    style(ax2, "Court Displacement (m)")
    ax2.legend(loc="upper right", fontsize=8,
               facecolor="#111827", edgecolor=c["grid"], labelcolor=c["text"])
    shade(ax2)

    # ═══ Panel 3: Inter-player distance + positions ═══
    ax3 = axes[2]
    ax3.plot(t, [e.inter_player_dist for e in energies],
             color=c["dist"], linewidth=1, alpha=0.8, label="Player distance (m)")
    ax3.axhline(5.0, color=c["dim"], linestyle=":", linewidth=0.7, alpha=0.4)
    ax3.axhline(8.0, color=c["dim"], linestyle=":", linewidth=0.7, alpha=0.4)
    ax3.text(t[0] + 0.3, 5.2, "close (break)", fontsize=7, color=c["dim"])
    ax3.text(t[0] + 0.3, 8.2, "far (rally)", fontsize=7, color=c["dim"])

    net_sig = [0.5 if e.either_at_net else 0 for e in energies]
    ax3.fill_between(t, 0, net_sig, color=c["net"], alpha=0.3, label="At net")

    svc_t = [e.timestamp_sec for e in energies if e.service_diagonal]
    if svc_t:
        ax3.scatter(svc_t, [0.3]*len(svc_t), color=c["svc"], s=3, alpha=0.6, label="Svc diagonal")

    style(ax3, "Distance / Position")
    ax3.legend(loc="upper right", fontsize=8,
               facecolor="#111827", edgecolor=c["grid"], labelcolor=c["text"])
    shade(ax3)

    # ═══ Panel 4: Speed + movement classifiers ═══
    ax4 = axes[3]
    ax4.plot(t, [e.near_speed for e in energies],
             color=c["near"], linewidth=0.8, alpha=0.7, label="Near speed (m/s)")
    ax4.plot(t, [e.far_speed for e in energies],
             color=c["far"], linewidth=0.8, alpha=0.7, label="Far speed (m/s)")
    ax4.axhline(1.8, color=c["walk"], linestyle="--", linewidth=0.7, alpha=0.4)
    ax4.axhline(2.5, color=c["explosive"], linestyle="--", linewidth=0.7, alpha=0.4)

    walk_sig = [0.3 if e.both_walking_or_still else 0 for e in energies]
    ax4.fill_between(t, 0, walk_sig, color=c["walk"], alpha=0.2, label="Both walk/still")
    expl_sig = [0.4 if e.either_explosive else 0 for e in energies]
    ax4.fill_between(t, 0, expl_sig, color=c["explosive"], alpha=0.15, label="Explosive")

    style(ax4, "Speed (m/s)")
    ax4.legend(loc="upper right", fontsize=8,
               facecolor="#111827", edgecolor=c["grid"], labelcolor=c["text"])
    shade(ax4)

    # ═══ Panel 5: Body angle + frame diff ═══
    ax5 = axes[4]
    avg_body = [(e.near_body_angle_dev + e.far_body_angle_dev) / 2 for e in energies]
    ax5.plot(t, avg_body, color=c["body"], linewidth=0.8, alpha=0.8, label="Avg body dev (deg)")

    ax5b = ax5.twinx()
    ax5b.plot(t, [e.frame_diff_energy for e in energies],
              color=c["frame_diff"], linewidth=0.7, alpha=0.6, label="Frame diff")
    ax5b.set_ylabel("Frame Diff", color=c["frame_diff"], fontsize=9)
    ax5b.tick_params(colors=c["dim"], labelsize=8)

    arm_t = [e.timestamp_sec for e in energies if e.near_arm_raised or e.far_arm_raised]
    if arm_t:
        ax5.scatter(arm_t, [2]*len(arm_t), color="#ef4444", s=5, alpha=0.6,
                    label="Arm raised", marker="v")

    style(ax5, "Body Posture (deg)")
    ax5.set_xlabel("Time (seconds)", color=c["text"], fontsize=10)

    lines1, labels1 = ax5.get_legend_handles_labels()
    lines2, labels2 = ax5b.get_legend_handles_labels()
    ax5.legend(lines1 + lines2, labels1 + labels2,
               loc="upper right", fontsize=8,
               facecolor="#111827", edgecolor=c["grid"], labelcolor=c["text"])
    shade(ax5)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[Plot] Saved 5-panel dual-channel plot to {output_path}")
