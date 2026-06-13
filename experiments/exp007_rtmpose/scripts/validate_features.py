"""
validate_features.py — Feature validation on merged dataset (IMG_3525 + match2).

1. Handedness check: which wrist has higher mean velocity per player.
2. Per-shot-type mean table for 6 dominant-arm features.
3. 2×3 histogram grid saved to output/feature_distributions.png.
4. Discriminative power ranking for well-performing classes.

Dominant-arm logic (per frame, near player):
  - Wrist vel:   max(left_vel_mag, right_vel_mag)
  - Elbow angle: angle of the side with higher wrist velocity
  - Wrist accel: max(left_accel_mag, right_accel_mag)
  - Arm ext:     right arm only (left not stored — noted as limitation)
"""

import json
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

EXP       = Path(__file__).parent.parent
FEAT_V1   = EXP / "output/IMG_3525_features.npy"
FEAT_V2   = EXP / "output/match2_features.npy"
LABELS_V1 = EXP / "output/IMG_3525_frame_labels.json"
LABELS_V2 = EXP / "output/match2_frame_labels.json"
OUT_PNG   = EXP / "output/feature_distributions.png"

# ── Near-player raw indices ────────────────────────────────────────────────────
LW_VX, LW_VY = 52, 53   # left  wrist velocity
RW_VX, RW_VY = 54, 55   # right wrist velocity
LW_AX, LW_AY = 86, 87   # left  wrist acceleration
RW_AX, RW_AY = 88, 89   # right wrist acceleration
L_ELBOW      = 103       # near_angle_left_elbow
R_ELBOW      = 102       # near_angle_right_elbow
WSH          = 108       # near_wrist_shoulder_ratio
COURT_Y      = 112       # near_court_y
ARM_EXT      = 109       # near_arm_extension_ratio (right arm only)

# Far-player equivalents (offset +113)
FAR = 113
F_LW_VX, F_LW_VY = LW_VX+FAR, LW_VY+FAR
F_RW_VX, F_RW_VY = RW_VX+FAR, RW_VY+FAR

WELL_PERFORMING = ["smash", "lift", "block", "low_serve"]

# ── Dominant-arm feature names (for table/plots) ──────────────────────────────
FEAT_NAMES = ["Dom wrist vel", "Dom elbow°", "Wrist/shldr",
              "Court Y", "Dom wrist accel", "Arm ext (R)"]

LABEL_ORDER = [
    "break", "rally",
    "low_serve", "high_serve", "flick_serve", "drive_serve",
    "clear", "smash", "drop", "net_shot", "net_kill",
    "lift", "drive", "block",
]

COLORS = {
    "break": "#888888", "rally": "#aed6f1",
    "low_serve": "#f9e79f", "high_serve": "#fad7a0",
    "flick_serve": "#f0b27a", "drive_serve": "#e59866",
    "clear": "#a9dfbf", "smash": "#e74c3c",
    "drop": "#8e44ad", "net_shot": "#2ecc71",
    "net_kill": "#1abc9c", "lift": "#3498db",
    "drive": "#1a5276", "block": "#e67e22",
}


def dominant_features(feats):
    """Compute 6 dominant-arm feature arrays, shape (T,) each."""
    lv = np.sqrt(feats[:, LW_VX]**2 + feats[:, LW_VY]**2)   # left  wrist vel mag
    rv = np.sqrt(feats[:, RW_VX]**2 + feats[:, RW_VY]**2)   # right wrist vel mag
    la = np.sqrt(feats[:, LW_AX]**2 + feats[:, LW_AY]**2)   # left  wrist accel mag
    ra = np.sqrt(feats[:, RW_AX]**2 + feats[:, RW_AY]**2)   # right wrist accel mag

    right_dominant = rv >= lv   # bool mask, shape (T,)

    dom_vel   = np.maximum(lv, rv)
    dom_accel = np.maximum(la, ra)
    dom_elbow = np.where(right_dominant, feats[:, R_ELBOW], feats[:, L_ELBOW])
    # Arm extension: only right arm stored — use it when right is dominant, else 0
    dom_arm_ext = np.where(right_dominant, feats[:, ARM_EXT], 0.0)

    return {
        "Dom wrist vel":  dom_vel,
        "Dom elbow°":     dom_elbow,
        "Wrist/shldr":    feats[:, WSH],
        "Court Y":        feats[:, COURT_Y],
        "Dom wrist accel":dom_accel,
        "Arm ext (R)":    dom_arm_ext,
    }


def bhattacharyya_dist(a, b):
    """Bhattacharyya distance between two 1-D arrays."""
    mu_a, mu_b = a.mean(), b.mean()
    va, vb = a.var() + 1e-9, b.var() + 1e-9
    return abs(mu_a - mu_b) / np.sqrt((va + vb) / 2)


def main():
    # ── Load ──────────────────────────────────────────────────────────────────
    feats_v1 = np.load(FEAT_V1).astype(np.float32)
    feats_v2 = np.load(FEAT_V2).astype(np.float32)
    feats    = np.concatenate([feats_v1, feats_v2], axis=0)

    with open(LABELS_V1) as f: lv1 = json.load(f)["labels"]
    with open(LABELS_V2) as f: lv2 = json.load(f)["labels"]
    labels = np.array(lv1 + lv2)

    T = feats.shape[0]
    print(f"Merged dataset: {T} frames  ({feats_v1.shape[0]} + {feats_v2.shape[0]})")

    unique, counts = np.unique(labels, return_counts=True)
    cnt = dict(zip(unique, counts))
    all_types = [l for l in LABEL_ORDER if l in cnt] + \
                [l for l in sorted(cnt) if l not in LABEL_ORDER]

    # ── 0. Handedness check ───────────────────────────────────────────────────
    print("\n" + "="*60)
    print("HANDEDNESS CHECK — mean wrist velocity across shot frames")
    print("(shot frames = any label that is not 'break' or 'rally')")
    shot_mask = np.array([l not in ("break", "rally") for l in labels])

    for video, feat_slice, vid_labels in [
        ("IMG_3525 (V1)", feats_v1, np.array(lv1)),
        ("match2   (V2)", feats_v2, np.array(lv2)),
    ]:
        smask_v = np.array([l not in ("break", "rally") for l in vid_labels])
        fs = feat_slice[smask_v]
        if len(fs) == 0:
            continue
        near_lv = np.sqrt(fs[:, LW_VX]**2 + fs[:, LW_VY]**2).mean()
        near_rv = np.sqrt(fs[:, RW_VX]**2 + fs[:, RW_VY]**2).mean()
        far_lv  = np.sqrt(fs[:, LW_VX+FAR]**2 + fs[:, LW_VY+FAR]**2).mean()
        far_rv  = np.sqrt(fs[:, RW_VX+FAR]**2 + fs[:, RW_VY+FAR]**2).mean()
        near_hand = "RIGHT" if near_rv > near_lv else "LEFT"
        far_hand  = "RIGHT" if far_rv  > far_lv  else "LEFT"
        print(f"\n  {video}  (n={smask_v.sum()} shot frames)")
        print(f"    Near player:  left={near_lv:.4f}  right={near_rv:.4f}  → {near_hand}-handed")
        print(f"    Far  player:  left={far_lv:.4f}  right={far_rv:.4f}  → {far_hand}-handed")
        near_pct = near_rv / (near_lv + near_rv + 1e-9) * 100
        far_pct  = far_rv  / (far_lv  + far_rv  + 1e-9) * 100
        print(f"    (right wrist contributes {near_pct:.1f}% / {far_pct:.1f}% of total vel for near/far)")

    print()

    # ── Dominant-arm feature arrays ───────────────────────────────────────────
    feat_arrays = dominant_features(feats)

    # Fraction of frames where right arm is dominant (across shot frames)
    lv_all = np.sqrt(feats[:, LW_VX]**2 + feats[:, LW_VY]**2)
    rv_all = np.sqrt(feats[:, RW_VX]**2 + feats[:, RW_VY]**2)
    right_dom_pct = (rv_all[shot_mask] >= lv_all[shot_mask]).mean() * 100
    print(f"Right arm dominant on {right_dom_pct:.1f}% of shot frames (near player)")
    print("Note: Arm ext (R) only uses right arm regardless of dominance — "
          "left arm extension not stored.\n")

    # ── 1. Mean table ─────────────────────────────────────────────────────────
    col_w = 16
    header = f"{'Shot type':<16}" + "".join(f"{n:>{col_w}}" for n in FEAT_NAMES)
    sep = "─" * len(header)
    print(sep); print(header); print(sep)

    for lbl in all_types:
        mask = labels == lbl
        row  = f"{lbl:<16}"
        for name in FEAT_NAMES:
            vals = feat_arrays[name][mask]
            # Exclude zero arm-ext values when left is dominant (not stored)
            if name == "Arm ext (R)":
                vals = vals[vals > 0]
            mu = vals.mean() if len(vals) else float("nan")
            row += f"{mu:>{col_w}.3f}"
        print(f"{row}  (n={cnt[lbl]})")

    print(sep)
    print("* Arm ext (R): zeros excluded (frames where left arm is dominant)\n")

    # ── 2. Histogram grid ─────────────────────────────────────────────────────
    plot_types = [l for l in all_types if cnt[l] >= 30]
    print(f"Plotting {len(plot_types)} types with ≥30 frames: {plot_types}")

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.patch.set_facecolor("#1a1a2e")

    for ax, name in zip(axes.ravel(), FEAT_NAMES):
        ax.set_facecolor("#16213e")
        ax.tick_params(colors="white")
        ax.xaxis.label.set_color("white")
        ax.title.set_color("white")
        for spine in ax.spines.values():
            spine.set_edgecolor("#444466")

        arr = feat_arrays[name]
        all_vals = np.concatenate([
            (arr[labels == l][arr[labels == l] > 0] if name == "Arm ext (R)"
             else arr[labels == l])
            for l in plot_types
        ])
        lo, hi = np.percentile(all_vals[all_vals != 0] if name == "Arm ext (R)"
                                else all_vals, [1, 99])
        bins = np.linspace(lo, hi, 40)

        for lbl in plot_types:
            vals = arr[labels == lbl]
            if name == "Arm ext (R)":
                vals = vals[vals > 0]
            if len(vals) < 5:
                continue
            col = COLORS.get(lbl, "#ffffff")
            ax.hist(vals, bins=bins, density=True, alpha=0.4, color=col,
                    label=f"{lbl} (n={cnt[lbl]})")

        ax.set_title(name, fontsize=11, fontweight="bold")
        ax.set_xlabel("value")

    handles = [mpatches.Patch(color=COLORS.get(l, "#fff"), label=l) for l in plot_types]
    axes[1, 2].legend(handles=handles, loc="upper right", fontsize=7,
                      framealpha=0.4, labelcolor="white", facecolor="#111133")

    fig.suptitle("Dominant-Arm Feature Distributions — Merged Dataset",
                 color="white", fontsize=14, y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.995])
    OUT_PNG.parent.mkdir(exist_ok=True)
    plt.savefig(str(OUT_PNG), dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print(f"Saved → {OUT_PNG}")

    # ── 3. Discriminative power ────────────────────────────────────────────────
    print("\n" + "="*60)
    print("Discriminative power for:", WELL_PERFORMING)
    print("Metric: |μA − μB| / sqrt((σA² + σB²)/2)\n")

    wp_present = [l for l in WELL_PERFORMING if l in cnt and cnt[l] >= 10]
    pairs = list(combinations(wp_present, 2))

    feat_disc = {}
    pair_disc = {name: {} for name in FEAT_NAMES}

    for name in FEAT_NAMES:
        arr = feat_arrays[name]
        scores = []
        for a, b in pairs:
            va = arr[labels == a]; vb = arr[labels == b]
            if name == "Arm ext (R)":
                va = va[va > 0]; vb = vb[vb > 0]
            d = bhattacharyya_dist(va, vb)
            pair_disc[name][(a, b)] = d
            scores.append(d)
        feat_disc[name] = np.mean(scores)

    ranked = sorted(feat_disc.items(), key=lambda x: -x[1])
    print(f"{'Feature':<20} {'Avg disc':>10}  {'Top pair'}")
    print("─" * 60)
    for name, avg_d in ranked:
        best_pair = max(pair_disc[name], key=pair_disc[name].get)
        best_val  = pair_disc[name][best_pair]
        print(f"{name:<20} {avg_d:>10.3f}  {best_pair[0]} vs {best_pair[1]}: {best_val:.3f}")

    print(f"\nTop 3 discriminative features: {[n for n,_ in ranked[:3]]}")

    top3 = [n for n, _ in ranked[:3]]
    print("\nPer-pair scores for top 3 features:")
    header2 = f"{'Pair':<26}" + "".join(f"{n:>18}" for n in top3)
    print(header2); print("─" * len(header2))
    for a, b in pairs:
        row = f"{a+' vs '+b:<26}"
        for name in top3:
            row += f"{pair_disc[name][(a,b)]:>18.3f}"
        print(row)


if __name__ == "__main__":
    main()
