#!/usr/bin/env python3
"""
generate_timeline.py — MS-TCN prediction timeline chart.

Reads mstcn_shots.json and produces a PNG showing:
  Top strip   : rally/break segmentation from S1 (green = rally, gray = break)
  Bottom panel: per-shot markers coloured by player (blue = near, red = far)
                shot type abbreviations above each marker
                confidence bar below each marker

Usage:
    python experiments/exp007_rtmpose/generate_timeline.py \
        --shots  results/job_id/mstcn_track/source_mstcn_shots.json \
        --output results/job_id/mstcn_track/mstcn_timeline.png
"""
import json
import argparse
from pathlib import Path

ABBREV = {
    "low_serve":   "LS",  "high_serve":  "HS",  "flick_serve": "FS",  "drive_serve": "DS",
    "clear":       "Clr", "smash":       "Smsh", "drop":        "Drp",
    "net_shot":    "Net", "net_kill":    "NK",
    "lift":        "Lft", "drive":       "Drv",  "block":       "Blk",
}

C_NEAR   = "#3b82f6"   # blue
C_FAR    = "#ef4444"   # red
C_RALLY  = "#22c55e"   # green
C_BREAK  = "#334155"   # dark gray
C_BG     = "#0f172a"
C_PANEL  = "#1e293b"
C_TEXT   = "#e2e8f0"
C_MUTED  = "#94a3b8"
C_DIM    = "#475569"


def generate_timeline(shots_path: str, output_path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import matplotlib.ticker as ticker

    with open(shots_path) as f:
        data = json.load(f)

    meta        = data.get("metadata", {})
    fps         = float(meta.get("fps", 30.0))
    total_frames = int(meta.get("total_frames", 0))
    total_sec   = total_frames / fps if total_frames else 0.0

    rallies = data.get("rallies", [])
    shots   = data.get("shots",   [])

    # ── Figure layout ────────────────────────────────────────────────────
    fig_w = max(16, total_sec * 0.35)
    fig, (ax_seg, ax_shots) = plt.subplots(
        2, 1,
        figsize=(fig_w, 5),
        gridspec_kw={"height_ratios": [0.6, 2]},
        sharex=True,
    )
    fig.patch.set_facecolor(C_BG)
    fig.subplots_adjust(hspace=0.06, left=0.05, right=0.99, top=0.88, bottom=0.10)

    for ax in (ax_seg, ax_shots):
        ax.set_facecolor(C_PANEL)
        ax.tick_params(colors=C_MUTED, labelsize=8)
        for sp in ax.spines.values():
            sp.set_edgecolor(C_DIM)
            sp.set_linewidth(0.5)

    # ── Top strip: S1 rally/break ────────────────────────────────────────
    ax_seg.set_ylim(0, 1)
    ax_seg.set_yticks([])
    ax_seg.set_ylabel("S1", color=C_MUTED, fontsize=8, rotation=0, labelpad=18, va="center")

    ax_seg.axhspan(0, 1, color=C_BREAK, alpha=0.6, zorder=1)   # base = all break

    for r in rallies:
        s_t = r["start_frame"] / fps
        e_t = r["end_frame"]   / fps
        ax_seg.axvspan(s_t, e_t, color=C_RALLY, alpha=0.75, zorder=2)
        mid = (s_t + e_t) / 2
        ax_seg.text(mid, 0.5, f"R{r['rally_idx']}", ha="center", va="center",
                    fontsize=7, color="white", fontweight="bold", zorder=3)

    s1_f1 = meta.get("test_metrics", {}).get("s1_f1", "?")
    s3_f1 = meta.get("test_metrics", {}).get("s3_f1", "?")
    ax_seg.set_title(
        f"MS-TCN  ·  {len(rallies)} rallies  ·  {len(shots)} shots  ·  "
        f"S1 F1={s1_f1}  S3 F1={s3_f1}  ·  {total_sec:.0f}s match",
        color=C_TEXT, fontsize=10, pad=7, loc="left",
    )

    # ── Bottom panel: shot markers ───────────────────────────────────────
    ax_shots.set_ylim(-0.7, 1.9)
    ax_shots.set_yticks([0, 1])
    ax_shots.set_yticklabels(["Far", "Near"], color=C_MUTED, fontsize=8)
    ax_shots.axhline(0.5, color=C_DIM, linewidth=0.6, linestyle="--", alpha=0.6)

    for r in rallies:
        s_t = r["start_frame"] / fps
        e_t = r["end_frame"]   / fps
        ax_shots.axvspan(s_t, e_t, color="#166534", alpha=0.15, zorder=1)

    for shot in shots:
        t       = shot["contact_frame"] / fps
        player  = shot.get("player", "near")
        stype   = shot.get("shot_type", "?")
        conf    = float(shot.get("confidence", 0))
        abbrev  = ABBREV.get(stype, stype[:3].title())

        y   = 1.0 if player == "near" else 0.0
        col = C_NEAR if player == "near" else C_FAR

        ax_shots.vlines(t, y - 0.32, y + 0.32, color=col, linewidth=1.6, alpha=0.85, zorder=3)
        ax_shots.scatter([t], [y], s=18, color=col, zorder=4, alpha=0.95)
        ax_shots.text(t, y + 0.38, abbrev,
                      ha="center", va="bottom", fontsize=6.5, color=col,
                      rotation=45, zorder=5)
        # Confidence bar (below main row, height ∝ confidence)
        bar_y0 = -0.60
        ax_shots.vlines(t, bar_y0, bar_y0 + conf * 0.25, color=col,
                        linewidth=2.5, alpha=0.4, zorder=2)

    ax_shots.set_xlabel("Time (seconds)", color=C_MUTED, fontsize=9, labelpad=4)
    ax_shots.set_ylabel("Player", color=C_MUTED, fontsize=8, labelpad=4)
    ax_shots.xaxis.set_minor_locator(ticker.AutoMinorLocator(5))
    ax_shots.tick_params(which="minor", length=3, color=C_DIM)

    near_p = mpatches.Patch(color=C_NEAR, label="Near player")
    far_p  = mpatches.Patch(color=C_FAR,  label="Far player")
    rally_p = mpatches.Patch(color=C_RALLY, alpha=0.7, label="Rally (S1)")
    ax_shots.legend(
        handles=[near_p, far_p, rally_p],
        loc="upper right", fontsize=7,
        facecolor=C_PANEL, edgecolor=C_DIM, labelcolor=C_MUTED,
    )

    if total_sec > 0:
        ax_shots.set_xlim(0, total_sec)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out), dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    size_kb = out.stat().st_size // 1024
    print(f"[Timeline] Saved {out}  ({size_kb} KB, {total_sec:.0f}s match, "
          f"{len(rallies)} rallies, {len(shots)} shots)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate MS-TCN prediction timeline chart")
    parser.add_argument("--shots",  required=True, help="Path to mstcn_shots.json")
    parser.add_argument("--output", required=True, help="Output PNG path")
    args = parser.parse_args()
    generate_timeline(args.shots, args.output)
