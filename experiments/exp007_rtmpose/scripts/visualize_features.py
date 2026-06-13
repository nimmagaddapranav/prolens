"""
visualize_features.py — Feature timeline plot for IMG_3525.

Output: output/IMG_3524_feature_timeline.png
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

EXP      = Path(__file__).parent.parent
FEAT_F   = EXP / "output/IMG_3525_features.npy"
LABELS_F = EXP / "output/IMG_3525_frame_labels.json"
GT_F     = Path("/home/ubuntu/vjepa2/prolens/videoPreprocessor/ground_truth.json")
OUT      = EXP / "output/IMG_3525_feature_timeline.png"

# ── Label colour map ─────────────────────────────────────────────────────────
COLORS = {
    "break":       "#aaaaaa",
    "rally":       "#aed6f1",
    "low_serve":   "#f9e79f",
    "high_serve":  "#fad7a0",
    "flick_serve": "#f0b27a",
    "drive_serve": "#e59866",
    "clear":       "#a9dfbf",
    "smash":       "#e74c3c",
    "drop":        "#8e44ad",
    "net_shot":    "#2ecc71",
    "net_kill":    "#1abc9c",
    "lift":        "#3498db",
    "drive":       "#1a5276",
    "block":       "#e67e22",
}

# ── Channel indices (near player, offset=0) ──────────────────────────────────
# velocity block 34-67: joint i → vx=34+i*2, vy=34+i*2+1
RW_VX = 34 + 10 * 2          # right_wrist vx
RW_VY = RW_VX + 1
RE_ANGLE = 102                 # right_elbow angle
WSH_RATIO = 108                # wrist-shoulder height ratio
NEAR_CY   = 112                # court_y near
NEAR_VIS  = 110                # visible near
FAR_VIS   = 113 + 110          # visible far

def main():
    feats  = np.load(FEAT_F)                                  # (1529, 230)
    with open(LABELS_F) as f: labels = np.array(json.load(f)["labels"])
    with open(GT_F) as f: gt = json.load(f)

    T = len(labels)
    frames = np.arange(T)

    # ── Compute signals ──────────────────────────────────────────────────────
    wrist_vel   = np.sqrt(feats[:, RW_VX]**2 + feats[:, RW_VY]**2)
    elbow_angle = feats[:, RE_ANGLE]
    wsh_ratio   = feats[:, WSH_RATIO]
    court_y     = feats[:, NEAR_CY]
    near_vis    = feats[:, NEAR_VIS]
    far_vis     = feats[:, FAR_VIS]

    # ── Shot contact frames (midpoint of each shot clip) ─────────────────────
    contact_frames = []
    contact_labels = []
    for seg in gt["segments"]:
        if seg["type"] != "rally":
            continue
        for shot in seg.get("shots", []):
            mid = (shot["clip_start_frame"] + shot["clip_end_frame"]) // 2
            contact_frames.append(mid)
            contact_labels.append(shot["shot_type"])

    # ── Plot ─────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(
        6, 1, figsize=(20, 14),
        gridspec_kw={"height_ratios": [1, 2, 2, 2, 2, 1.5]},
        sharex=True,
    )
    fig.patch.set_facecolor("#1a1a2e")
    for ax in axes:
        ax.set_facecolor("#16213e")
        ax.tick_params(colors="white")
        ax.yaxis.label.set_color("white")
        for spine in ax.spines.values():
            spine.set_edgecolor("#444466")

    # ROW 0 — label band ──────────────────────────────────────────────────────
    ax = axes[0]
    prev_label = labels[0]
    start = 0
    for i in range(1, T + 1):
        curr = labels[i] if i < T else None
        if curr != prev_label or i == T:
            color = COLORS.get(prev_label, "#ffffff")
            ax.axvspan(start, i - 1, color=color, alpha=0.85)
            prev_label = curr
            start = i

    ax.set_yticks([])
    ax.set_ylabel("Labels", color="white", fontsize=9)
    ax.set_xlim(0, T - 1)

    # Legend
    seen = sorted(set(labels))
    patches = [mpatches.Patch(color=COLORS.get(l, "#fff"), label=l) for l in seen]
    ax.legend(handles=patches, loc="upper right", ncol=6,
              fontsize=7, framealpha=0.3,
              labelcolor="white", facecolor="#111133")

    # ROW 1 — right wrist velocity ────────────────────────────────────────────
    ax = axes[1]
    ax.fill_between(frames, wrist_vel, alpha=0.6, color="#e74c3c")
    ax.plot(frames, wrist_vel, color="#ff6b6b", linewidth=0.5)
    ax.set_ylabel("Wrist vel\n(norm)", color="white", fontsize=9)
    ax.set_ylim(0, wrist_vel.max() * 1.1 + 1e-6)

    # ROW 2 — right elbow angle ───────────────────────────────────────────────
    ax = axes[2]
    masked = np.where(elbow_angle > 0, elbow_angle, np.nan)
    ax.plot(frames, masked, color="#3498db", linewidth=0.7, alpha=0.9)
    ax.set_ylabel("Elbow angle\n(deg)", color="white", fontsize=9)
    ax.set_ylim(0, 185)
    ax.axhline(90, color="#444466", linewidth=0.5, linestyle="--")

    # ROW 3 — wrist-shoulder height ratio ─────────────────────────────────────
    ax = axes[3]
    ax.fill_between(frames, wsh_ratio, alpha=0.6, color="#f39c12")
    ax.plot(frames, wsh_ratio, color="#f9ca24", linewidth=0.5)
    ax.axhline(0, color="#444466", linewidth=0.8, linestyle="--")
    ax.set_ylabel("Wrist above\nshoulder", color="white", fontsize=9)

    # ROW 4 — court Y position ────────────────────────────────────────────────
    ax = axes[4]
    court_y_vis = np.where(near_vis > 0, court_y, np.nan)
    ax.scatter(frames, court_y_vis, s=0.5, color="#2ecc71", alpha=0.7)
    ax.axhline(0,   color="#666688", linewidth=0.5, linestyle=":")
    ax.axhline(6.7, color="#f39c12", linewidth=0.8, linestyle="--", label="net")
    ax.set_ylabel("Court Y (m)", color="white", fontsize=9)
    ax.set_ylim(-1, 14)
    ax.legend(fontsize=7, framealpha=0.2, labelcolor="white", facecolor="#111133")

    # ROW 5 — visible flags ───────────────────────────────────────────────────
    ax = axes[5]
    ax.fill_between(frames, near_vis, alpha=0.6, color="#00cec9", label="near")
    ax.fill_between(frames, -far_vis, alpha=0.6, color="#fd79a8", label="far")
    ax.axhline(0, color="#444466", linewidth=0.5)
    ax.set_ylabel("Visible", color="white", fontsize=9)
    ax.set_ylim(-1.3, 1.3)
    ax.set_yticks([-1, 0, 1])
    ax.set_yticklabels(["far", "0", "near"], color="white", fontsize=7)
    ax.legend(fontsize=7, framealpha=0.2, labelcolor="white", facecolor="#111133")
    ax.set_xlabel("Frame", color="white", fontsize=9)

    # Vertical dashed lines at contact frames — all rows
    for cf, cl in zip(contact_frames, contact_labels):
        col = COLORS.get(cl, "#ffffff")
        for ax in axes:
            ax.axvline(cf, color=col, linewidth=1.0, linestyle="--", alpha=0.7)

    fig.suptitle("IMG_3525 — Feature Timeline", color="white", fontsize=14, y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.995])
    OUT.parent.mkdir(exist_ok=True)
    plt.savefig(str(OUT), dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"Saved → {OUT}")

if __name__ == "__main__":
    main()
