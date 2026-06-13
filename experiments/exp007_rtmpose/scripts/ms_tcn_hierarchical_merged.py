"""
ms_tcn_hierarchical_merged.py — Hierarchical MS-TCN trained on all three videos.

Merges IMG_3525 (V1, 4 rallies) + match2 (V2, 6 rallies)
      + matchSaiPushkar (V3, 25 rallies) → 35 rallies total.

Split strategy
──────────────
  TEST SET  (7 rallies, never seen during training — honest held-out evaluation):
    V1 R4, V2 R6, V3 R3/R5/R10/R16/R22
    Chosen to cover: drive, net_kill, block, clear, and diverse rally lengths.

  TRAINING SET (28 rallies):
    V1 R1–R3, V2 R1–R5, V3 all except the 5 held-out.

Pipeline
────────
  1. Leave-one-rally-out CV on the 28 training rallies → honest per-fold metrics.
     Best model state (highest fold F1) saved across all folds per stage.
  2. Final model trained on ALL 28 training rallies (full training set).
     This is the model that ships for inference.
  3. Held-out test evaluation using the final model + training-set mean/std.
     These are the honest generalisation numbers.

Outputs
───────
  output/ms_tcn_merged_results.txt        CV + test report
  output/ms_tcn_merged_predictions_v*.json  full-video predictions (training-set model)
  output/ms_tcn_test_predictions.json     held-out test predictions only
  models/ms_tcn_merged_stage*.pt          best CV checkpoint per stage
  models/ms_tcn_final_stage*.pt           final model trained on full training set
  models/training_stats.npz              mean/std for inference normalisation
"""

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score

sys.path.insert(0, str(Path(__file__).parent))
from ms_tcn import MSTCN, total_loss, predict

# ── Paths ─────────────────────────────────────────────────────────────────────
EXP       = Path(__file__).parent.parent
FEAT_V1   = EXP / "output/IMG_3525_features.npy"
FEAT_V2   = EXP / "output/match2_features.npy"
FEAT_V3   = EXP / "output/matchSaiPushkar_features.npy"
LABELS_V1 = EXP / "output/IMG_3525_frame_labels.json"
LABELS_V2 = EXP / "output/match2_frame_labels.json"
LABELS_V3 = EXP / "output/matchSaiPushkar_frame_labels.json"
GT_V1     = Path("/home/ubuntu/vjepa2/prolens/inputVideos/match1/ground_truth.json")
GT_V2     = Path("/home/ubuntu/vjepa2/prolens/inputVideos/match2/ground_truth.json")
GT_V3     = Path("/home/ubuntu/vjepa2/prolens/inputVideos/matchSaiPushkar/ground_truth.json")
RESULTS_F     = EXP / "output/ms_tcn_merged_results.txt"
PRED_V1       = EXP / "output/ms_tcn_merged_predictions_v1.json"
PRED_V2       = EXP / "output/ms_tcn_merged_predictions_v2.json"
PRED_V3       = EXP / "output/ms_tcn_merged_predictions_v3.json"
PRED_TEST     = EXP / "output/ms_tcn_test_predictions.json"

# ── Held-out test rallies (0-indexed rally number within each video) ──────────
# Never included in training or CV folds.
# Chosen for shot-type diversity: drive, net_kill, block, clear all represented.
TEST_RALLIES = {
    "v1": [3],              # V1 R4  — 351f: flick_serve, drop, net_shot, lift, clear, smash, block
    "v2": [5],              # V2 R6  — 324f: low_serve, net_shot×2, lift×2, drop, smash
    "v3": [2, 4, 9, 15, 21],# V3 R3  — 596f: high_serve, smash×2, block×3, lift×3, drop×2, net_shot×3, drive
                             # V3 R5  — 570f: high_serve, drop, net_shot×2, lift×2, smash×3, block×2, drive×3, clear
                             # V3 R10 — 564f: low_serve, net_shot×2, lift×2, smash×3, drive, clear×2, block
                             # V3 R16 — 572f: high_serve, smash×2, block×2, lift×3, clear, net_shot×3, net_kill
                             # V3 R22 — 595f: low_serve, lift×3, clear, drop×3, net_shot×3, net_kill
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IN_CHANNELS    = 275   # S2: 267 base + 5 shuttle + 3 contact (reversal, near/far wrist_ang_vel)
IN_CHANNELS_S1 = 266   # S1: 261 base + 5 shuttle channels
IN_CHANNELS_S3 = 284   # S3: 267 base + 12 context + 5 shuttle (no contact — cleaner signal)
HIDDEN      = 64
HIDDEN_S3   = 128
DILATIONS   = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
KERNEL_SIZE = 3
DROPOUT     = 0.3
EPOCHS      = 200
EPOCHS_S3   = 400
LR          = 5e-4
LAMBDA_S    = 0.15

T_V1      = 1529
T_V2      = 2680
T_V3      = 15930
OFFSET_V2 = T_V1
OFFSET_V3 = T_V1 + T_V2


# ── Helpers ───────────────────────────────────────────────────────────────────

def make_weights(labels_list, classes):
    counts = Counter(labels_list)
    n      = len(labels_list)
    n_cls  = len(classes)
    w = np.array([n / (n_cls * max(counts[c], 1)) for c in classes], dtype=np.float32)
    return torch.tensor(w).to(DEVICE)


def train_stage(feats_t, labels_t, train_idx, num_classes, class_weights,
                epochs, tag, hidden=HIDDEN, in_channels=IN_CHANNELS,
                noise_channels=None, noise_prob=0.30):
    """Train one MS-TCN stage.

    noise_channels: list of channel indices to randomly zero out (one-hot context).
      When provided, ~noise_prob fraction of training frames have those channels
      zeroed each epoch — teaches the model to treat them as soft hints.
    """
    model = MSTCN(in_channels, hidden, num_classes,
                  DILATIONS, KERNEL_SIZE, DROPOUT).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    x_base = feats_t[:, train_idx, :].permute(0, 2, 1)   # [1, C, N]
    y = labels_t[:, train_idx]
    best_loss, best_state = float("inf"), None
    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        if noise_channels is not None:
            x = x_base.clone()
            N = x.shape[2]
            frame_mask = (torch.rand(N) < noise_prob).to(x.device)
            for c in noise_channels:
                x[0, c, frame_mask] = 0.0
        else:
            x = x_base
        loss = total_loss(model(x), y, class_weights, LAMBDA_S)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if loss.item() < best_loss:
            best_loss  = loss.item()
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if epoch % 50 == 0:
            print(f"      [{tag}] epoch {epoch:>3}/{epochs}  loss={loss.item():.4f}")
    model.load_state_dict(best_state)
    return model


def build_folds(gt, T_vid, offset, total_T, vid_tag, test_rally_indices):
    """CV folds for this video, skipping held-out test rallies."""
    segs    = gt["segments"]
    rallies = [s for s in segs if s["type"] == "rally"]
    breaks  = [s for s in segs if s["type"] == "break"]
    folds   = []
    for ri, rally in enumerate(rallies):
        if ri in test_rally_indices:
            continue   # never use test rallies for CV
        r_start, r_end = rally["start_frame"], rally["end_frame"]
        test_local = set(range(r_start, min(r_end + 1, T_vid)))
        for brk in breaks:
            if brk["end_frame"] == r_start or brk["start_frame"] == r_end:
                test_local.update(range(brk["start_frame"], min(brk["end_frame"] + 1, T_vid)))
        test_global  = {i + offset for i in test_local}
        train_global = [i for i in range(total_T)
                        if i not in test_global
                        and i not in _test_global_all]   # also exclude held-out test frames
        folds.append({
            "label":        f"{vid_tag}_R{ri+1}",
            "rally_range":  (r_start + offset, r_end + offset),
            "test_frames":  sorted(test_global),
            "train_frames": train_global,
        })
    return folds


def get_test_frames(gt, T_vid, offset, test_rally_indices):
    """Return global frame indices for all held-out test rallies in this video."""
    segs    = gt["segments"]
    rallies = [s for s in segs if s["type"] == "rally"]
    breaks  = [s for s in segs if s["type"] == "break"]
    frames  = set()
    for ri, rally in enumerate(rallies):
        if ri not in test_rally_indices:
            continue
        r_start, r_end = rally["start_frame"], rally["end_frame"]
        local = set(range(r_start, min(r_end + 1, T_vid)))
        for brk in breaks:
            if brk["end_frame"] == r_start or brk["start_frame"] == r_end:
                local.update(range(brk["start_frame"], min(brk["end_frame"] + 1, T_vid)))
        frames.update(i + offset for i in local)
    return sorted(frames)


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--s3-only", action="store_true",
                        help="Skip S1/S2 training — load existing final models and retrain S3 only")
    parser.add_argument("--s2-only", action="store_true",
                        help="Skip S1/S3 training — load existing S1 final model and retrain S2 only")
    args = parser.parse_args()
    s3_only = args.s3_only
    s2_only = args.s2_only
    if s3_only and s2_only:
        raise ValueError("Cannot use --s3-only and --s2-only together")

    # S3 noise corruption: zero channels 267-277 (prev_shot one-hot × 11) with 30% prob
    # Channel 278 (shot_number_norm) is NOT corrupted
    S3_NOISE_CHANNELS = list(range(267, 278))

    print(f"Device: {DEVICE}")
    if s3_only:
        print("Mode: S3-only (loading existing S1/S2 models, retraining S3)")
    if s2_only:
        print("Mode: S2-only (loading existing S1 model, retraining S2, skipping S3)")

    # ── Load features + labels ────────────────────────────────────────────────
    feats_v1 = np.load(FEAT_V1).astype(np.float32)
    feats_v2 = np.load(FEAT_V2).astype(np.float32)
    feats_v3 = np.load(FEAT_V3).astype(np.float32)
    feats    = np.concatenate([feats_v1, feats_v2, feats_v3], axis=0)
    T        = feats.shape[0]
    print(f"Features: {feats_v1.shape} + {feats_v2.shape} + {feats_v3.shape} → {feats.shape}")

    with open(LABELS_V1) as f: lv1 = json.load(f)["labels"]
    with open(LABELS_V2) as f: lv2 = json.load(f)["labels"]
    with open(LABELS_V3) as f: lv3 = json.load(f)["labels"]
    raw_labels = lv1 + lv2 + lv3

    with open(GT_V1) as f: gt_v1 = json.load(f)
    with open(GT_V2) as f: gt_v2 = json.load(f)
    with open(GT_V3) as f: gt_v3 = json.load(f)

    # ── Shot type union ───────────────────────────────────────────────────────
    S3_CLASSES = sorted({l for l in raw_labels if l not in ("break", "rally")})
    s3_cls2idx = {c: i for i, c in enumerate(S3_CLASSES)}
    print(f"Shot types ({len(S3_CLASSES)}): {S3_CLASSES}")

    # ── Label index arrays ────────────────────────────────────────────────────
    s1_idx = np.array([0 if l == "break" else 1 for l in raw_labels], dtype=np.int64)
    s2_idx = np.array([0 if l == "rally" else 1 for l in raw_labels], dtype=np.int64)
    s3_idx = np.array([s3_cls2idx.get(l, 0) for l in raw_labels], dtype=np.int64)

    active_mask = np.array([l != "break"       for l in raw_labels])
    shot_mask   = np.array([l in s3_cls2idx    for l in raw_labels])
    s1_labels   = ["break" if l == "break" else "active" for l in raw_labels]
    s2_labels   = ["rally" if l == "rally" else "shot"   for l in raw_labels]

    # ── Held-out test frame indices (global) ──────────────────────────────────
    global _test_global_all
    test_v1 = get_test_frames(gt_v1, T_V1, 0,         TEST_RALLIES["v1"])
    test_v2 = get_test_frames(gt_v2, T_V2, OFFSET_V2, TEST_RALLIES["v2"])
    test_v3 = get_test_frames(gt_v3, T_V3, OFFSET_V3, TEST_RALLIES["v3"])
    _test_global_all = set(test_v1 + test_v2 + test_v3)
    test_all = sorted(_test_global_all)

    # Training frames = everything not in test set
    train_all = [i for i in range(T) if i not in _test_global_all]

    n_test_shots = sum(1 for i in test_all if shot_mask[i])
    print(f"\nTest set:     {len(test_all)} frames  ({n_test_shots} shot frames)")
    print(f"Training set: {len(train_all)} frames")

    # ── Build CV folds (training rallies only) ────────────────────────────────
    folds_v1 = build_folds(gt_v1, T_V1, 0,         T, "V1", TEST_RALLIES["v1"])
    folds_v2 = build_folds(gt_v2, T_V2, OFFSET_V2, T, "V2", TEST_RALLIES["v2"])
    folds_v3 = build_folds(gt_v3, T_V3, OFFSET_V3, T, "V3", TEST_RALLIES["v3"])
    folds    = folds_v1 + folds_v2 + folds_v3
    n_train_rallies = len(folds_v1) + len(folds_v2) + len(folds_v3)
    print(f"CV folds: {len(folds)}  (V1={len(folds_v1)}, V2={len(folds_v2)}, V3={len(folds_v3)})")

    # ── CV accumulators ───────────────────────────────────────────────────────
    s1_true_all, s1_pred_all = [], []
    s2_true_all, s2_pred_all = [], []
    s3_true_all, s3_pred_all = [], []
    end_true_all, end_pred_all = [], []

    best_s1_f1, best_s1_state = -1, None
    best_s2_f1, best_s2_state = -1, None
    best_s3_f1, best_s3_state = -1, None

    out_lines = [
        "MS-TCN Hierarchical Results — MERGED (V1 + V2 + V3)\n\n"
        f"Training rallies: {n_train_rallies}  |  Test rallies: 7 (held-out)\n"
        f"Test set: V1 R4, V2 R6, V3 R3/R5/R10/R16/R22\n\n"
    ]

    # ══════════════════════════════════════════════════════════════════════════
    # Cross-validation loop (training rallies only)
    # ══════════════════════════════════════════════════════════════════════════
    for fold in folds:
        label          = fold["label"]
        r_start, r_end = fold["rally_range"]
        test_idx       = fold["test_frames"]
        train_idx      = fold["train_frames"]

        print(f"\n{'='*64}")
        print(f"Fold {label} — frames {r_start}–{r_end}")
        print(f"  train={len(train_idx)}  test={len(test_idx)}")
        out_lines.append(f"{'='*64}\nFold {label} (frames {r_start}–{r_end})\n")

        # Per-fold z-score normalisation on first 267 channels only (train stats → no leakage)
        # Channels [267:279] are sequence context features; [279:284] shuttle; [284:289] contact.
        # None of these are normalised.
        fold_mean    = feats[train_idx, :267].mean(axis=0)   # (267,)
        fold_std     = feats[train_idx, :267].std(axis=0) + 1e-8
        feats_norm   = (feats[:, :267] - fold_mean) / fold_std   # (T, 267) normalised base
        shuttle      = feats[:, 279:284]                          # (T, 5) shuttle, un-normalised
        # 3 contact channels: shuttle_reversal, near_wrist_angular_vel, far_wrist_angular_vel
        contact3     = feats[:, 284:287]                          # (T, 3) contact, un-normalised

        # S2 tensor: 267 normalised base + 5 shuttle + 3 contact = 275 ch
        feats_s2     = np.concatenate([feats_norm, shuttle, contact3], axis=1)   # (T, 275)
        # S3 tensor: 267 base + 12 context + 5 shuttle = 284 ch  (no contact — cleaner signal)
        feats_norm_s3 = np.concatenate([feats_norm, feats[:, 267:279], shuttle], axis=1)  # (T, 284)
        # S1 tensor: 261 base + 5 shuttle = 266 ch
        feats_s1     = np.concatenate([feats_norm[:, :261], shuttle], axis=1) # (T, 266)

        feats_t    = torch.tensor(feats_s2,     dtype=torch.float32).unsqueeze(0).to(DEVICE)
        feats_t_s3 = torch.tensor(feats_norm_s3, dtype=torch.float32).unsqueeze(0).to(DEVICE)
        feats_t_s1 = torch.tensor(feats_s1,     dtype=torch.float32).unsqueeze(0).to(DEVICE)

        s1_t = torch.tensor(s1_idx).unsqueeze(0).to(DEVICE)
        s2_t = torch.tensor(s2_idx).unsqueeze(0).to(DEVICE)
        s3_t = torch.tensor(s3_idx).unsqueeze(0).to(DEVICE)

        if s3_only:
            # S1/S2: skip training, use GT masks for fold eval
            s1_acc = s1_f1 = float("nan")
            s2_acc = s2_f1 = float("nan")
            m1 = m2 = None   # not used in cascade during s3-only CV

        elif s2_only:
            # S1: skip training, use GT active_mask
            s1_acc = s1_f1 = float("nan")
            m1 = None
            # S2: train with GT active frames
            print("  Stage 2: rally/shot")
            train_active = [i for i in train_idx if active_mask[i]]
            s2_w = make_weights([s2_labels[i] for i in train_active], ["rally", "shot"])
            t0   = time.time()
            m2   = train_stage(feats_t, s2_t, train_active, 2, s2_w, EPOCHS, "S2")
            print(f"    trained in {time.time()-t0:.1f}s")
            test_active_gt = [i for i in test_idx if active_mask[i]]
            s2_pred = predict(m2, feats_t, test_active_gt)
            s2_true = s2_idx[test_active_gt]
            s2_acc  = accuracy_score(s2_true, s2_pred)
            s2_f1   = f1_score(s2_true, s2_pred, average="macro", zero_division=0)
            print(f"    acc={s2_acc:.3f}  F1={s2_f1:.3f}")
            s2_true_all.extend(s2_true.tolist())
            s2_pred_all.extend(s2_pred.tolist())
            if s2_f1 > best_s2_f1:
                best_s2_f1, best_s2_state = s2_f1, {k: v.cpu().clone() for k,v in m2.state_dict().items()}
            # S3: skip
            s3_acc = s3_f1 = float("nan")
            m3 = None

        else:
            print("  Stage 1: break/active")
            s1_w = make_weights([s1_labels[i] for i in train_idx], ["break", "active"])
            t0   = time.time()
            m1   = train_stage(feats_t_s1, s1_t, train_idx, 2, s1_w, EPOCHS, "S1",
                               in_channels=IN_CHANNELS_S1)
            print(f"    trained in {time.time()-t0:.1f}s")
            s1_pred = predict(m1, feats_t_s1, test_idx)
            s1_true = s1_idx[test_idx]
            s1_acc  = accuracy_score(s1_true, s1_pred)
            s1_f1   = f1_score(s1_true, s1_pred, average="macro", zero_division=0)
            print(f"    acc={s1_acc:.3f}  F1={s1_f1:.3f}")
            s1_true_all.extend(s1_true.tolist())
            s1_pred_all.extend(s1_pred.tolist())
            if s1_f1 > best_s1_f1:
                best_s1_f1, best_s1_state = s1_f1, {k: v.cpu().clone() for k,v in m1.state_dict().items()}

            # S2
            print("  Stage 2: rally/shot")
            train_active = [i for i in train_idx if active_mask[i]]
            s2_w = make_weights([s2_labels[i] for i in train_active], ["rally", "shot"])
            t0   = time.time()
            m2   = train_stage(feats_t, s2_t, train_active, 2, s2_w, EPOCHS, "S2")
            print(f"    trained in {time.time()-t0:.1f}s")
            test_active_gt = [i for i in test_idx if active_mask[i]]
            s2_pred = predict(m2, feats_t, test_active_gt)
            s2_true = s2_idx[test_active_gt]
            s2_acc  = accuracy_score(s2_true, s2_pred)
            s2_f1   = f1_score(s2_true, s2_pred, average="macro", zero_division=0)
            print(f"    acc={s2_acc:.3f}  F1={s2_f1:.3f}")
            s2_true_all.extend(s2_true.tolist())
            s2_pred_all.extend(s2_pred.tolist())
            if s2_f1 > best_s2_f1:
                best_s2_f1, best_s2_state = s2_f1, {k: v.cpu().clone() for k,v in m2.state_dict().items()}

        if not s2_only:
            # S3 — 284-ch input, noise corruption on prev_shot channels during training
            print(f"  Stage 3: shot type ({len(S3_CLASSES)} classes)")
            train_shot = [i for i in train_idx if shot_mask[i]]
            s3_w = make_weights([raw_labels[i] for i in train_shot], S3_CLASSES)
            t0   = time.time()
            m3   = train_stage(feats_t_s3, s3_t, train_shot, len(S3_CLASSES), s3_w, EPOCHS_S3, "S3",
                               hidden=HIDDEN_S3, in_channels=IN_CHANNELS_S3,
                               noise_channels=S3_NOISE_CHANNELS)
            print(f"    trained in {time.time()-t0:.1f}s")
            test_shot_gt = [i for i in test_idx if shot_mask[i]]
            s3_acc = s3_f1 = float("nan")
            if test_shot_gt:
                s3_pred = predict(m3, feats_t_s3, test_shot_gt)
                s3_true = s3_idx[test_shot_gt]
                s3_acc  = accuracy_score(s3_true, s3_pred)
                s3_f1   = f1_score(s3_true, s3_pred, average="macro", zero_division=0,
                                   labels=list(range(len(S3_CLASSES))))
                print(f"    acc={s3_acc:.3f}  F1={s3_f1:.3f}")
                s3_true_all.extend(s3_true.tolist())
                s3_pred_all.extend(s3_pred.tolist())
                if not np.isnan(s3_f1) and s3_f1 > best_s3_f1:
                    best_s3_f1, best_s3_state = s3_f1, {k: v.cpu().clone() for k,v in m3.state_dict().items()}
            else:
                print("    (no shot frames in test set)")

        if s3_only:
            # s3-only CV: use GT S1/S2 labels to measure S3 quality in isolation
            test_shot_gt = [i for i in test_idx if shot_mask[i]]
            s3_map_fold = {}
            if test_shot_gt:
                s3_map_fold = dict(zip(test_shot_gt,
                                       predict(m3, feats_t_s3, test_shot_gt).tolist()))
            end_pred = []
            for fi in test_idx:
                if not active_mask[fi]:
                    end_pred.append("break")
                elif not shot_mask[fi]:
                    end_pred.append("rally")
                else:
                    end_pred.append(S3_CLASSES[s3_map_fold.get(fi, 0)])
            end_true = [raw_labels[i] for i in test_idx]
            end_acc  = accuracy_score(end_true, end_pred)
            print(f"    S3 cascade acc (GT S1/S2)={end_acc:.3f}")
            end_true_all.extend(end_true)
            end_pred_all.extend(end_pred)

        elif s2_only:
            # s2-only CV: use GT S1 mask + trained S2 + GT S3 labels
            test_active_gt = [i for i in test_idx if active_mask[i]]
            s2_map_fold = dict(zip(test_active_gt,
                                   predict(m2, feats_t, test_active_gt).tolist()))
            end_pred = []
            for fi in test_idx:
                if not active_mask[fi]:
                    end_pred.append("break")
                elif s2_map_fold.get(fi, 0) == 0:
                    end_pred.append("rally")
                else:
                    # Use GT shot type (S3 not retrained here)
                    end_pred.append(raw_labels[fi] if shot_mask[fi] else "rally")
            end_true = [raw_labels[i] for i in test_idx]
            end_acc  = accuracy_score(end_true, end_pred)
            print(f"    S2 cascade acc (GT S1/S3)={end_acc:.3f}")
            end_true_all.extend(end_true)
            end_pred_all.extend(end_pred)

        else:
            # Full cascade with trained S1/S2/S3
            print("  Cascade:")
            s1_out = predict(m1, feats_t_s1, test_idx)
            test_active_pred = [test_idx[i] for i, p in enumerate(s1_out) if p == 1]
            s2_out_map = {}
            if test_active_pred:
                s2_out_map = dict(zip(test_active_pred,
                                      predict(m2, feats_t, test_active_pred).tolist()))
            test_shot_pred = [fi for fi, p in s2_out_map.items() if p == 1]
            s3_out_map = {}
            if test_shot_pred:
                s3_out_map = dict(zip(test_shot_pred,
                                      predict(m3, feats_t_s3, test_shot_pred).tolist()))
            end_pred = []
            for fi, s1p in zip(test_idx, s1_out):
                if s1p == 0:
                    end_pred.append("break")
                elif s2_out_map.get(fi, 0) == 0:
                    end_pred.append("rally")
                else:
                    end_pred.append(S3_CLASSES[s3_out_map.get(fi, 0)])
            end_true = [raw_labels[i] for i in test_idx]
            end_acc  = accuracy_score(end_true, end_pred)
            print(f"    end-to-end acc={end_acc:.3f}")
            end_true_all.extend(end_true)
            end_pred_all.extend(end_pred)

        out_lines.append(
            f"  S1 acc={s1_acc:.3f} F1={s1_f1:.3f}\n"
            f"  S2 acc={s2_acc:.3f} F1={s2_f1:.3f}\n"
            f"  S3 acc={s3_acc:.3f} F1={s3_f1:.3f}\n"
            f"  End acc={end_acc:.3f}\n\n"
        )

    # ── CV summary ────────────────────────────────────────────────────────────
    print(f"\n{'='*64}")
    print("CV RESULTS (training rallies only)")

    if s1_true_all:
        s1_oa = accuracy_score(s1_true_all, s1_pred_all)
        s1_of = f1_score(s1_true_all, s1_pred_all, average="macro", zero_division=0)
        print(f"Stage 1: acc={s1_oa:.3f}  F1={s1_of:.3f}")
        print(classification_report(s1_true_all, s1_pred_all,
              target_names=["break","active"], zero_division=0, digits=3))
    else:
        s1_oa = s1_of = float("nan")
        print("Stage 1: skipped (s3-only mode)")

    if s2_true_all:
        s2_oa = accuracy_score(s2_true_all, s2_pred_all)
        s2_of = f1_score(s2_true_all, s2_pred_all, average="macro", zero_division=0)
        print(f"Stage 2: acc={s2_oa:.3f}  F1={s2_of:.3f}")
        print(classification_report(s2_true_all, s2_pred_all,
              target_names=["rally","shot"], zero_division=0, digits=3))
    else:
        s2_oa = s2_of = float("nan")
        print("Stage 2: skipped (s3-only mode)")

    if s3_true_all:
        s3_oa = accuracy_score(s3_true_all, s3_pred_all)
        s3_of = f1_score(s3_true_all, s3_pred_all, average="macro", zero_division=0,
                         labels=list(range(len(S3_CLASSES))))
        print(f"Stage 3: acc={s3_oa:.3f}  F1={s3_of:.3f}")
        print(classification_report(s3_true_all, s3_pred_all,
              target_names=S3_CLASSES, zero_division=0, digits=3,
              labels=list(range(len(S3_CLASSES)))))
    else:
        s3_oa = s3_of = float("nan")

    end_oa = accuracy_score(end_true_all, end_pred_all)
    print(f"\nEnd-to-end cascade acc={end_oa:.3f}")
    print(classification_report(end_true_all, end_pred_all, zero_division=0, digits=3))

    out_lines += [
        f"\n{'='*64}\nCV RESULTS (training rallies only)\n",
        f"Stage 1: acc={s1_oa:.3f}  F1={s1_of:.3f}\n",
        f"Stage 2: acc={s2_oa:.3f}  F1={s2_of:.3f}\n",
        f"Stage 3: acc={s3_oa:.3f}  F1={s3_of:.3f}\n",
        f"End-to-end: acc={end_oa:.3f}\n\n",
        classification_report(end_true_all, end_pred_all, zero_division=0, digits=3),
    ]

    # ── Save best CV checkpoints ───────────────────────────────────────────────
    (EXP / "models").mkdir(exist_ok=True)
    for tag, state, n_cls, names, hidden, in_ch in [
        ("merged_stage1", best_s1_state, 2,             ["break","active"], HIDDEN,    IN_CHANNELS_S1),
        ("merged_stage2", best_s2_state, 2,             ["rally","shot"],   HIDDEN,    IN_CHANNELS),
        ("merged_stage3", best_s3_state, len(S3_CLASSES), S3_CLASSES,      HIDDEN_S3, IN_CHANNELS_S3),
    ]:
        if state:
            torch.save({"state_dict": state, "num_classes": n_cls, "classes": names,
                        "in_channels": in_ch, "hidden": hidden,
                        "dilations": DILATIONS, "kernel_size": KERNEL_SIZE},
                       EXP / f"models/ms_tcn_{tag}.pt")
            print(f"Saved models/ms_tcn_{tag}.pt")

    # ══════════════════════════════════════════════════════════════════════════
    # Final model: train on ALL training frames (not per-fold)
    # This is the model used for inference on new videos.
    # ══════════════════════════════════════════════════════════════════════════
    print(f"\n{'='*64}")
    print("FINAL MODEL — training on full training set")

    # Normalisation stats: computed on first 267 channels only
    train_mean = feats[train_all, :267].mean(axis=0)   # (267,)
    train_std  = feats[train_all, :267].std(axis=0) + 1e-8

    feats_norm_base  = (feats[:, :267] - train_mean) / train_std   # (T, 267)
    shuttle_f        = feats[:, 279:284]                            # (T, 5) shuttle, un-normalised
    contact3_f       = feats[:, 284:287]                            # (T, 3) contact, un-normalised

    feats_s2_f       = np.concatenate([feats_norm_base, shuttle_f, contact3_f], axis=1)               # (T, 275)
    feats_norm_s3_f  = np.concatenate([feats_norm_base, feats[:, 267:279], shuttle_f], axis=1)         # (T, 284)
    feats_s1_f       = np.concatenate([feats_norm_base[:, :261], shuttle_f], axis=1)                   # (T, 266)

    feats_t_final    = torch.tensor(feats_s2_f,      dtype=torch.float32).unsqueeze(0).to(DEVICE)
    feats_t_final_s3 = torch.tensor(feats_norm_s3_f, dtype=torch.float32).unsqueeze(0).to(DEVICE)
    feats_t_final_s1 = torch.tensor(feats_s1_f,      dtype=torch.float32).unsqueeze(0).to(DEVICE)

    # Save normalisation stats (267-channel mean/std) for inference
    np.savez(EXP / "models/training_stats.npz", mean=train_mean, std=train_std)
    print(f"Saved models/training_stats.npz")

    s1_t = torch.tensor(s1_idx).unsqueeze(0).to(DEVICE)
    s2_t = torch.tensor(s2_idx).unsqueeze(0).to(DEVICE)
    s3_t = torch.tensor(s3_idx).unsqueeze(0).to(DEVICE)

    if s3_only:
        # Load existing S1/S2 final models from disk
        print("  Loading existing S1/S2 final models...")
        s1_ck = torch.load(EXP / "models/ms_tcn_final_stage1.pt", map_location=DEVICE)
        m1f   = MSTCN(s1_ck["in_channels"], s1_ck["hidden"], s1_ck["num_classes"],
                      s1_ck["dilations"], s1_ck["kernel_size"], DROPOUT).to(DEVICE)
        m1f.load_state_dict(s1_ck["state_dict"])
        m1f.eval()

        s2_ck = torch.load(EXP / "models/ms_tcn_final_stage2.pt", map_location=DEVICE)
        m2f   = MSTCN(s2_ck["in_channels"], s2_ck["hidden"], s2_ck["num_classes"],
                      s2_ck["dilations"], s2_ck["kernel_size"], DROPOUT).to(DEVICE)
        m2f.load_state_dict(s2_ck["state_dict"])
        m2f.eval()
        print(f"  S1/S2 loaded.  S2 in_channels={s2_ck['in_channels']}")

        # Rebuild S2 tensor to match the loaded model's channel count (may differ from IN_CHANNELS)
        s2_in_ch = s2_ck["in_channels"]
        if s2_in_ch == IN_CHANNELS:
            pass   # feats_t_final already correct
        elif s2_in_ch == 272:
            # old 272-ch S2 model — build without contact3
            _feats_s2_compat = np.concatenate([feats_norm_base, shuttle_f], axis=1)   # (T, 272)
            feats_t_final    = torch.tensor(_feats_s2_compat, dtype=torch.float32).unsqueeze(0).to(DEVICE)
            print("  Rebuilt feats_t_final as 272-ch for loaded S2 model.")

    elif s2_only:
        # Load existing S1 final model from disk
        print("  Loading existing S1 final model...")
        s1_ck = torch.load(EXP / "models/ms_tcn_final_stage1.pt", map_location=DEVICE)
        m1f   = MSTCN(s1_ck["in_channels"], s1_ck["hidden"], s1_ck["num_classes"],
                      s1_ck["dilations"], s1_ck["kernel_size"], DROPOUT).to(DEVICE)
        m1f.load_state_dict(s1_ck["state_dict"])
        m1f.eval()
        print("  S1 loaded.")

        print("  Training S2 (full set)...")
        train_active_all = [i for i in train_all if active_mask[i]]
        s2_w_all = make_weights([s2_labels[i] for i in train_active_all], ["rally", "shot"])
        m2f      = train_stage(feats_t_final, s2_t, train_active_all, 2, s2_w_all, EPOCHS, "S2-final")

        # S3: load existing final model (unchanged)
        print("  Loading existing S3 final model...")
        s3_ck = torch.load(EXP / "models/ms_tcn_final_stage3.pt", map_location=DEVICE)
        m3f   = MSTCN(s3_ck["in_channels"], s3_ck["hidden"], s3_ck["num_classes"],
                      s3_ck["dilations"], s3_ck["kernel_size"], DROPOUT).to(DEVICE)
        m3f.load_state_dict(s3_ck["state_dict"])
        m3f.eval()
        print("  S3 loaded.")

    else:
        print("  Training S1 (full set)...")
        s1_w_all = make_weights([s1_labels[i] for i in train_all], ["break", "active"])
        m1f      = train_stage(feats_t_final_s1, s1_t, train_all, 2, s1_w_all, EPOCHS, "S1-final",
                               in_channels=IN_CHANNELS_S1)

        print("  Training S2 (full set)...")
        train_active_all = [i for i in train_all if active_mask[i]]
        s2_w_all = make_weights([s2_labels[i] for i in train_active_all], ["rally", "shot"])
        m2f      = train_stage(feats_t_final, s2_t, train_active_all, 2, s2_w_all, EPOCHS, "S2-final")

    if not s2_only:
        print("  Training S3 (full set)...")
        train_shot_all = [i for i in train_all if shot_mask[i]]
        s3_w_all = make_weights([raw_labels[i] for i in train_shot_all], S3_CLASSES)
        m3f      = train_stage(feats_t_final_s3, s3_t, train_shot_all, len(S3_CLASSES),
                               s3_w_all, EPOCHS_S3, "S3-final", hidden=HIDDEN_S3,
                               in_channels=IN_CHANNELS_S3, noise_channels=S3_NOISE_CHANNELS)

    models_to_save = []
    if s2_only:
        models_to_save = [("final_stage2", m2f, 2, ["rally","shot"], HIDDEN, IN_CHANNELS)]
    elif s3_only:
        models_to_save = [("final_stage3", m3f, len(S3_CLASSES), S3_CLASSES, HIDDEN_S3, IN_CHANNELS_S3)]
    else:
        models_to_save = [
            ("final_stage1", m1f, 2,             ["break","active"], HIDDEN,    IN_CHANNELS_S1),
            ("final_stage2", m2f, 2,             ["rally","shot"],   HIDDEN,    IN_CHANNELS),
            ("final_stage3", m3f, len(S3_CLASSES), S3_CLASSES,      HIDDEN_S3, IN_CHANNELS_S3),
        ]
    for tag, model, n_cls, names, hidden, in_ch in models_to_save:
        sd = {k: v.cpu() for k, v in model.state_dict().items()}
        torch.save({"state_dict": sd, "num_classes": n_cls, "classes": names,
                    "in_channels": in_ch, "hidden": hidden,
                    "dilations": DILATIONS, "kernel_size": KERNEL_SIZE},
                   EXP / f"models/ms_tcn_{tag}.pt")
        print(f"Saved models/ms_tcn_{tag}.pt")

    # ══════════════════════════════════════════════════════════════════════════
    # Held-out test evaluation (final model, training-set normalisation)
    # ══════════════════════════════════════════════════════════════════════════
    print(f"\n{'='*64}")
    print("HELD-OUT TEST EVALUATION (7 rallies never seen during training)")

    s1_test = predict(m1f, feats_t_final_s1, test_all)
    test_active_pred = [test_all[i] for i, p in enumerate(s1_test) if p == 1]
    s2_test_map = {}
    if test_active_pred:
        s2_test_map = dict(zip(test_active_pred,
                               predict(m2f, feats_t_final, test_active_pred).tolist()))

    # Stage 1 F1
    s1_test_true = s1_idx[test_all]
    s1_test_f1   = f1_score(s1_test_true, s1_test, average="macro", zero_division=0)

    # Stage 2 F1
    test_active_gt  = [i for i in test_all if active_mask[i]]
    s2_test_preds   = [s2_test_map.get(i, 0) for i in test_active_gt]
    s2_test_true    = s2_idx[test_active_gt]
    s2_test_f1      = f1_score(s2_test_true, s2_test_preds, average="macro", zero_division=0)
    print(f"Stage 1 F1 (test): {s1_test_f1:.3f}")
    print(f"Stage 2 F1 (test): {s2_test_f1:.3f}")
    print(classification_report(s2_test_true, s2_test_preds,
                                target_names=["rally", "shot"], zero_division=0, digits=3))

    # ── S2 segment analysis: shot blob size vs GT ─────────────────────────────
    # Run S2 on the full training+test set (with GT S1 mask) and measure
    # predicted "shot" segment lengths vs GT shot durations.
    print("\n── S2 segment analysis (GT S1 mask → S2 predictions) ──")
    all_active = [i for i in range(T) if active_mask[i]]
    s2_full_map = dict(zip(all_active, predict(m2f, feats_t_final, all_active).tolist()))

    # Collect GT shot segment lengths
    gt_shot_segs = []
    i = 0
    while i < T:
        if not shot_mask[i]:
            i += 1
            continue
        j = i
        while j < T and shot_mask[j]:
            j += 1
        gt_shot_segs.append(j - i)
        i = j

    # Collect S2-predicted "shot" segment lengths (on active frames)
    pred_shot_segs = []
    i = 0
    while i < T:
        if s2_full_map.get(i, 0) != 1:   # 0=rally or break
            i += 1
            continue
        j = i
        while j < T and s2_full_map.get(j, 0) == 1:
            j += 1
        pred_shot_segs.append(j - i)
        i = j

    if gt_shot_segs:
        print(f"  GT shot segments:   n={len(gt_shot_segs):4d}  "
              f"median={int(np.median(gt_shot_segs)):3d}f  "
              f"mean={np.mean(gt_shot_segs):.1f}f  "
              f"p25={int(np.percentile(gt_shot_segs,25)):3d}  "
              f"p75={int(np.percentile(gt_shot_segs,75)):3d}")
    if pred_shot_segs:
        print(f"  S2 pred segments:   n={len(pred_shot_segs):4d}  "
              f"median={int(np.median(pred_shot_segs)):3d}f  "
              f"mean={np.mean(pred_shot_segs):.1f}f  "
              f"p25={int(np.percentile(pred_shot_segs,25)):3d}  "
              f"p75={int(np.percentile(pred_shot_segs,75)):3d}")

    if s2_only:
        # S3 not retrained — skip S3 test metrics
        out_lines += [
            f"\n{'='*64}\nHELD-OUT TEST (7 rallies, final model — S2-only retrain)\n",
            f"Stage 1 F1: {s1_test_f1:.3f}  (unchanged)\n",
            f"Stage 2 F1: {s2_test_f1:.3f}\n",
            f"Stage 3: skipped (not retrained in this run)\n",
        ]
        RESULTS_F.write_text("".join(out_lines))
        print(f"Saved results → {RESULTS_F}")
        return   # skip S3 test eval and video predictions

    # S3 test metrics (full and s3-only modes)
    test_shot_pred = [fi for fi, p in s2_test_map.items() if p == 1]
    s3_test_map = {}
    if test_shot_pred:
        s3_test_map = dict(zip(test_shot_pred,
                               predict(m3f, feats_t_final_s3, test_shot_pred).tolist()))

    test_preds_full = []
    for fi, s1p in zip(test_all, s1_test):
        if s1p == 0:
            test_preds_full.append("break")
        elif s2_test_map.get(fi, 0) == 0:
            test_preds_full.append("rally")
        else:
            test_preds_full.append(S3_CLASSES[s3_test_map.get(fi, 0)])
    test_true_full = [raw_labels[i] for i in test_all]

    test_shot_gt  = [i for i in test_all if shot_mask[i]]
    s3_test_preds = [s3_test_map.get(i, 0) for i in test_shot_gt]
    s3_test_true  = s3_idx[test_shot_gt]
    s3_test_f1    = f1_score(s3_test_true, s3_test_preds, average="macro", zero_division=0,
                             labels=list(range(len(S3_CLASSES))))

    test_end_acc = accuracy_score(test_true_full, test_preds_full)
    test_end_f1  = f1_score(test_true_full, test_preds_full, average="macro", zero_division=0)

    print(f"Stage 3 F1 (test): {s3_test_f1:.3f}")
    print(f"End-to-end acc (test): {test_end_acc:.3f}  macro-F1: {test_end_f1:.3f}")
    print(classification_report(test_true_full, test_preds_full, zero_division=0, digits=3))

    test_report = classification_report(test_true_full, test_preds_full,
                                        zero_division=0, digits=3)
    out_lines += [
        f"\n{'='*64}\nHELD-OUT TEST (7 rallies, final model)\n",
        f"Stage 1 F1: {s1_test_f1:.3f}\n",
        f"Stage 2 F1: {s2_test_f1:.3f}\n",
        f"Stage 3 F1: {s3_test_f1:.3f}\n",
        f"End-to-end acc: {test_end_acc:.3f}  macro-F1: {test_end_f1:.3f}\n\n",
        test_report,
    ]

    with open(PRED_TEST, "w") as f:
        json.dump({
            "description": "Held-out test set — 7 rallies never seen during training",
            "test_rallies": TEST_RALLIES,
            "total_frames": len(test_all),
            "frame_indices": test_all,
            "ground_truth": test_true_full,
            "predictions":  test_preds_full,
        }, f, indent=2)
    print(f"Saved test predictions → {PRED_TEST}")

    # ══════════════════════════════════════════════════════════════════════════
    # Full-video predictions (final model, for visualisation)
    # ══════════════════════════════════════════════════════════════════════════
    all_idx  = list(range(T))
    s1_full  = predict(m1f, feats_t_final_s1, all_idx)
    act_all  = [i for i, p in enumerate(s1_full) if p == 1]
    s2_map   = dict(zip(act_all, predict(m2f, feats_t_final, act_all).tolist())) if act_all else {}
    shot_all = [i for i, p in s2_map.items() if p == 1]
    s3_map   = dict(zip(shot_all, predict(m3f, feats_t_final_s3, shot_all).tolist())) if shot_all else {}

    full_preds = []
    for i in range(T):
        if s1_full[i] == 0:
            full_preds.append("break")
        elif s2_map.get(i, 0) == 0:
            full_preds.append("rally")
        else:
            full_preds.append(S3_CLASSES[s3_map.get(i, 0)])

    with open(PRED_V1, "w") as f:
        json.dump({"total_frames": T_V1, "ground_truth": lv1,
                   "predictions": full_preds[:T_V1]}, f)
    with open(PRED_V2, "w") as f:
        json.dump({"total_frames": T_V2, "ground_truth": lv2,
                   "predictions": full_preds[T_V1:T_V1+T_V2]}, f)
    with open(PRED_V3, "w") as f:
        json.dump({"total_frames": T_V3, "ground_truth": lv3,
                   "predictions": full_preds[T_V1+T_V2:]}, f)
    print(f"Saved full-video predictions → {PRED_V1}, {PRED_V2}, {PRED_V3}")

    RESULTS_F.write_text("".join(out_lines))
    print(f"Saved results → {RESULTS_F}")


if __name__ == "__main__":
    main()
