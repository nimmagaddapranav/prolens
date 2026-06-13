"""
ms_tcn_hierarchical.py — 3-stage hierarchical temporal segmentation.

Stage 1: break vs active      (all 1529 frames)
Stage 2: rally vs shot        (913 active frames only)
Stage 3: 8-class shot type    (656 shot frames only)

Evaluation: leave-one-rally-out CV (4 folds) per stage + end-to-end cascade.
"""

import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, classification_report,
                             f1_score, precision_recall_fscore_support)

sys.path.insert(0, str(Path(__file__).parent))
from ms_tcn import MSTCN, total_loss, predict

# ── Paths ─────────────────────────────────────────────────────────────────────
EXP      = Path(__file__).parent.parent
FEAT_F   = EXP / "output/IMG_3525_features.npy"
LABELS_F = EXP / "output/IMG_3525_frame_labels.json"
GT_F     = Path("/home/ubuntu/vjepa2/prolens/videoPreprocessor/ground_truth.json")
RESULTS_F= EXP / "output/ms_tcn_hierarchical_results.txt"
PRED_F   = EXP / "output/ms_tcn_hierarchical_predictions.json"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Hyper-parameters (same as flat model)
IN_CHANNELS = 230
HIDDEN      = 64
DILATIONS   = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
KERNEL_SIZE = 3
DROPOUT     = 0.3
EPOCHS      = 200
LR          = 5e-4
LAMBDA_S    = 0.15

SHOT_TYPES = ["block","clear","drop","flick_serve","lift","low_serve","net_shot","smash"]


# ── Helpers ───────────────────────────────────────────────────────────────────

def make_weights(labels_list, classes, T_total):
    counts = Counter(labels_list)
    n_cls  = len(classes)
    w = np.array([T_total / (n_cls * max(counts[c], 1)) for c in classes], dtype=np.float32)
    return torch.tensor(w).to(DEVICE)


def train_stage(feats_t, labels_t, train_idx, num_classes, class_weights, epochs,
                label_name="stage"):
    model = MSTCN(IN_CHANNELS, HIDDEN, num_classes,
                  DILATIONS, KERNEL_SIZE, DROPOUT).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)

    x = feats_t[:, train_idx, :].permute(0, 2, 1)   # [1, C, T_train]
    y = labels_t[:, train_idx]                        # [1, T_train]

    best_loss, best_state = float("inf"), None
    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        loss = total_loss(model(x), y, class_weights, LAMBDA_S)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if loss.item() < best_loss:
            best_loss = loss.item()
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if epoch % 50 == 0:
            print(f"      [{label_name}] epoch {epoch:>3}/{epochs}  loss={loss.item():.4f}")

    model.load_state_dict(best_state)
    return model


def eval_stage(model, feats_t, idx):
    """Returns predicted class indices for given frame indices."""
    return predict(model, feats_t, idx)


def build_folds(gt, raw_labels):
    segs    = gt["segments"]
    rallies = [s for s in segs if s["type"] == "rally"]
    breaks  = [s for s in segs if s["type"] == "break"]
    T = len(raw_labels)
    folds = []
    for ri, rally in enumerate(rallies):
        r_start, r_end = rally["start_frame"], rally["end_frame"]
        test_set = set(range(r_start, min(r_end + 1, T)))
        for brk in breaks:
            if brk["end_frame"] == r_start or brk["start_frame"] == r_end:
                test_set.update(range(brk["start_frame"], min(brk["end_frame"] + 1, T)))
        train_idx = [i for i in range(T) if i not in test_set]
        folds.append({
            "rally_idx":   ri + 1,
            "rally_range": (r_start, r_end),
            "test_frames": sorted(test_set),
            "train_frames": train_idx,
        })
    return folds


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print(f"Device: {DEVICE}")
    feats = np.load(FEAT_F).astype(np.float32)
    with open(LABELS_F) as f:
        raw_labels = json.load(f)["labels"]
    with open(GT_F) as f:
        gt = json.load(f)

    T = len(raw_labels)
    feats_t = torch.tensor(feats).unsqueeze(0).to(DEVICE)  # [1, T, 230]

    # ── Label mappings ────────────────────────────────────────────────────────
    # Stage 1: break=0, active=1
    S1_CLASSES = ["break", "active"]
    s1_labels  = ["break" if l == "break" else "active" for l in raw_labels]
    s1_idx     = np.array([0 if l == "break" else 1 for l in raw_labels], dtype=np.int64)

    # Stage 2: rally=0, shot=1  (only defined on active frames)
    S2_CLASSES = ["rally", "shot"]
    s2_labels  = ["rally" if l == "rally" else "shot" for l in raw_labels]
    s2_idx     = np.array([0 if l == "rally" else 1 for l in raw_labels], dtype=np.int64)
    active_mask = np.array([l != "break" for l in raw_labels])

    # Stage 3: shot type  (only defined on shot frames)
    S3_CLASSES = SHOT_TYPES
    s3_cls2idx = {c: i for i, c in enumerate(S3_CLASSES)}
    s3_idx     = np.array([s3_cls2idx.get(l, 0) for l in raw_labels], dtype=np.int64)
    shot_mask   = np.array([l in SHOT_TYPES for l in raw_labels])

    folds = build_folds(gt, raw_labels)

    # Per-stage accumulators
    s1_true_all, s1_pred_all = [], []
    s2_true_all, s2_pred_all = [], []
    s3_true_all, s3_pred_all = [], []
    end_true_all, end_pred_all = [], []

    best_s1_f1, best_s1_state = -1, None
    best_s2_f1, best_s2_state = -1, None
    best_s3_f1, best_s3_state = -1, None

    out_lines = ["MS-TCN Hierarchical Results — IMG_3525\n\n"]

    for fold in folds:
        ri         = fold["rally_idx"]
        r_start, r_end = fold["rally_range"]
        test_idx   = fold["test_frames"]
        train_idx  = fold["train_frames"]

        print(f"\n{'='*64}")
        print(f"Fold {ri}/4 — Rally {ri} (frames {r_start}–{r_end})")
        print(f"  train={len(train_idx)} frames  test={len(test_idx)} frames")
        out_lines.append(f"{'='*64}\nFold {ri}/4 — Rally {ri} (frames {r_start}–{r_end})\n")

        # ── STAGE 1: break vs active ──────────────────────────────────────────
        print(f"  Stage 1: break vs active")
        s1_labels_t = torch.tensor(s1_idx).unsqueeze(0).to(DEVICE)
        s1_train = train_idx
        s1_w = make_weights([s1_labels[i] for i in s1_train], S1_CLASSES, len(s1_train))

        t0 = time.time()
        m1 = train_stage(feats_t, s1_labels_t, s1_train, 2, s1_w, EPOCHS, "S1")
        print(f"    trained in {time.time()-t0:.1f}s")

        s1_pred = eval_stage(m1, feats_t, test_idx)     # 0=break, 1=active
        s1_true = s1_idx[test_idx]
        s1_acc  = accuracy_score(s1_true, s1_pred)
        s1_f1   = f1_score(s1_true, s1_pred, average="macro", zero_division=0)
        print(f"    acc={s1_acc:.3f}  macro-F1={s1_f1:.3f}")
        print(f"    break recall={np.mean(s1_pred[s1_true==0]==0):.3f}  "
              f"active recall={np.mean(s1_pred[s1_true==1]==1):.3f}")

        s1_true_all.extend(s1_true.tolist())
        s1_pred_all.extend(s1_pred.tolist())
        if s1_f1 > best_s1_f1: best_s1_f1 = s1_f1; best_s1_state = {k: v.cpu().clone() for k,v in m1.state_dict().items()}

        # ── STAGE 2: rally vs shot (train on GT-active, test on S1-predicted-active)
        print(f"  Stage 2: rally vs shot")
        train_active = [i for i in train_idx if active_mask[i]]
        s2_labels_t  = torch.tensor(s2_idx).unsqueeze(0).to(DEVICE)
        s2_w = make_weights([s2_labels[i] for i in train_active], S2_CLASSES, len(train_active))

        t0 = time.time()
        m2 = train_stage(feats_t, s2_labels_t, train_active, 2, s2_w, EPOCHS, "S2")
        print(f"    trained in {time.time()-t0:.1f}s")

        # Test only on GT-active frames within test set (for isolated stage eval)
        test_active_gt = [i for i in test_idx if active_mask[i]]
        s2_pred = eval_stage(m2, feats_t, test_active_gt)   # 0=rally, 1=shot
        s2_true = s2_idx[test_active_gt]
        s2_acc  = accuracy_score(s2_true, s2_pred)
        s2_f1   = f1_score(s2_true, s2_pred, average="macro", zero_division=0)
        print(f"    acc={s2_acc:.3f}  macro-F1={s2_f1:.3f}")
        print(f"    rally recall={np.mean(s2_pred[s2_true==0]==0):.3f}  "
              f"shot recall={np.mean(s2_pred[s2_true==1]==1):.3f}")

        s2_true_all.extend(s2_true.tolist())
        s2_pred_all.extend(s2_pred.tolist())
        if s2_f1 > best_s2_f1: best_s2_f1 = s2_f1; best_s2_state = {k: v.cpu().clone() for k,v in m2.state_dict().items()}

        # ── STAGE 3: shot type ────────────────────────────────────────────────
        print(f"  Stage 3: shot type ({len(S3_CLASSES)} classes)")
        train_shot = [i for i in train_idx if shot_mask[i]]
        s3_labels_t = torch.tensor(s3_idx).unsqueeze(0).to(DEVICE)
        s3_w = make_weights([raw_labels[i] for i in train_shot], S3_CLASSES, len(train_shot))

        t0 = time.time()
        m3 = train_stage(feats_t, s3_labels_t, train_shot, len(S3_CLASSES), s3_w, EPOCHS, "S3")
        print(f"    trained in {time.time()-t0:.1f}s")

        # Test only on GT-shot frames within test set (isolated stage eval)
        test_shot_gt = [i for i in test_idx if shot_mask[i]]
        if test_shot_gt:
            s3_pred = eval_stage(m3, feats_t, test_shot_gt)
            s3_true = s3_idx[test_shot_gt]
            s3_acc  = accuracy_score(s3_true, s3_pred)
            s3_f1   = f1_score(s3_true, s3_pred, average="macro", zero_division=0)
            print(f"    acc={s3_acc:.3f}  macro-F1={s3_f1:.3f}")
            print(f"    " + "  ".join(f"{S3_CLASSES[i]}:{np.mean(s3_pred[s3_true==i]==i):.2f}"
                                      for i in range(len(S3_CLASSES)) if (s3_true==i).any()))
            s3_true_all.extend(s3_true.tolist())
            s3_pred_all.extend(s3_pred.tolist())
            if s3_f1 > best_s3_f1: best_s3_f1 = s3_f1; best_s3_state = {k: v.cpu().clone() for k,v in m3.state_dict().items()}
        else:
            print(f"    (no shot frames in test set)")

        # ── END-TO-END CASCADE on test_idx ────────────────────────────────────
        print(f"  Cascade evaluation:")
        # S1 predictions for all test frames
        s1_out = eval_stage(m1, feats_t, test_idx)           # 0=break,1=active

        # S2 predictions for S1-predicted-active frames
        test_active_pred = [test_idx[i] for i, p in enumerate(s1_out) if p == 1]
        s2_out_map = {}
        if test_active_pred:
            s2_out = eval_stage(m2, feats_t, test_active_pred)  # 0=rally,1=shot
            for fi, p in zip(test_active_pred, s2_out):
                s2_out_map[fi] = p

        # S3 predictions for S2-predicted-shot frames
        test_shot_pred = [fi for fi, p in s2_out_map.items() if p == 1]
        s3_out_map = {}
        if test_shot_pred:
            s3_out = eval_stage(m3, feats_t, test_shot_pred)    # shot type idx
            for fi, p in zip(test_shot_pred, s3_out):
                s3_out_map[fi] = p

        # Assemble final predictions
        end_pred = []
        for fi in test_idx:
            if s1_out[test_idx.index(fi)] == 0:
                end_pred.append("break")
            elif fi not in s2_out_map or s2_out_map[fi] == 0:
                end_pred.append("rally")
            else:
                end_pred.append(S3_CLASSES[s3_out_map.get(fi, 0)])

        end_true = [raw_labels[i] for i in test_idx]
        end_acc  = accuracy_score(end_true, end_pred)
        end_f1   = f1_score(
            [s3_cls2idx.get(l, {"break":10,"rally":11}.get(l,0)) for l in end_true],
            [s3_cls2idx.get(l, {"break":10,"rally":11}.get(l,0)) for l in end_pred],
            average="macro", zero_division=0)
        print(f"    end-to-end: acc={end_acc:.3f}  macro-F1 (shot types only)={end_f1:.3f}")

        end_true_all.extend(end_true)
        end_pred_all.extend(end_pred)

        fold_report = (
            f"  S1 acc={s1_acc:.3f} F1={s1_f1:.3f}\n"
            f"  S2 acc={s2_acc:.3f} F1={s2_f1:.3f}\n"
            f"  S3 acc={s3_acc if test_shot_gt else float('nan'):.3f} "
            f"F1={s3_f1 if test_shot_gt else float('nan'):.3f}\n"
            f"  End-to-end acc={end_acc:.3f}\n\n"
        )
        out_lines.append(fold_report)

    # ── Overall summary ───────────────────────────────────────────────────────
    print(f"\n{'='*64}")
    print("OVERALL STAGE METRICS")

    s1_overall_acc = accuracy_score(s1_true_all, s1_pred_all)
    s1_overall_f1  = f1_score(s1_true_all, s1_pred_all, average="macro", zero_division=0)
    print(f"Stage 1 (break/active): acc={s1_overall_acc:.3f}  macro-F1={s1_overall_f1:.3f}")
    print(classification_report(s1_true_all, s1_pred_all,
          target_names=S1_CLASSES, zero_division=0, digits=3))

    s2_overall_acc = accuracy_score(s2_true_all, s2_pred_all)
    s2_overall_f1  = f1_score(s2_true_all, s2_pred_all, average="macro", zero_division=0)
    print(f"Stage 2 (rally/shot):   acc={s2_overall_acc:.3f}  macro-F1={s2_overall_f1:.3f}")
    print(classification_report(s2_true_all, s2_pred_all,
          target_names=S2_CLASSES, zero_division=0, digits=3))

    if s3_true_all:
        s3_overall_acc = accuracy_score(s3_true_all, s3_pred_all)
        s3_overall_f1  = f1_score(s3_true_all, s3_pred_all, average="macro", zero_division=0)
        print(f"Stage 3 (shot type):    acc={s3_overall_acc:.3f}  macro-F1={s3_overall_f1:.3f}")
        print(classification_report(s3_true_all, s3_pred_all,
              target_names=S3_CLASSES, zero_division=0, digits=3))

    end_overall_acc = accuracy_score(end_true_all, end_pred_all)
    print(f"\nEnd-to-end cascade acc={end_overall_acc:.3f}")
    print(classification_report(end_true_all, end_pred_all, zero_division=0, digits=3))

    out_lines += [
        f"\n{'='*64}\nOVERALL\n",
        f"Stage 1: acc={s1_overall_acc:.3f}  F1={s1_overall_f1:.3f}\n",
        f"Stage 2: acc={s2_overall_acc:.3f}  F1={s2_overall_f1:.3f}\n",
        f"Stage 3: acc={s3_overall_acc:.3f}  F1={s3_overall_f1:.3f}\n" if s3_true_all else "",
        f"End-to-end: acc={end_overall_acc:.3f}\n\n",
        classification_report(end_true_all, end_pred_all, zero_division=0, digits=3),
    ]

    # ── Save models ───────────────────────────────────────────────────────────
    EXP_MODELS = EXP / "models"
    EXP_MODELS.mkdir(exist_ok=True)
    for tag, state, n_cls in [
        ("stage1", best_s1_state, 2),
        ("stage2", best_s2_state, 2),
        ("stage3", best_s3_state, len(S3_CLASSES)),
    ]:
        if state:
            torch.save({"state_dict": state, "num_classes": n_cls,
                        "classes": S1_CLASSES if tag=="stage1" else
                                   S2_CLASSES if tag=="stage2" else S3_CLASSES,
                        "in_channels": IN_CHANNELS, "hidden": HIDDEN,
                        "dilations": DILATIONS, "kernel_size": KERNEL_SIZE},
                       EXP_MODELS / f"ms_tcn_{tag}.pt")
            print(f"Saved models/ms_tcn_{tag}.pt")

    # ── Save predictions (best-fold models — all frames) ─────────────────────
    # Use best per-stage models for full-video inference
    def load_best(state, n_cls):
        m = MSTCN(IN_CHANNELS, HIDDEN, n_cls, DILATIONS, KERNEL_SIZE, DROPOUT).to(DEVICE)
        m.load_state_dict({k: v.to(DEVICE) for k,v in state.items()})
        return m

    m1b = load_best(best_s1_state, 2)
    m2b = load_best(best_s2_state, 2)
    m3b = load_best(best_s3_state, len(S3_CLASSES))

    all_idx = list(range(T))
    s1_full = eval_stage(m1b, feats_t, all_idx)

    active_all = [i for i, p in enumerate(s1_full) if p == 1]
    s2_full_map = {}
    if active_all:
        s2_out = eval_stage(m2b, feats_t, active_all)
        s2_full_map = dict(zip(active_all, s2_out.tolist()))

    shot_all = [i for i, p in s2_full_map.items() if p == 1]
    s3_full_map = {}
    if shot_all:
        s3_out = eval_stage(m3b, feats_t, shot_all)
        s3_full_map = dict(zip(shot_all, s3_out.tolist()))

    full_preds = []
    for i in range(T):
        if s1_full[i] == 0:
            full_preds.append("break")
        elif s2_full_map.get(i, 0) == 0:
            full_preds.append("rally")
        else:
            full_preds.append(S3_CLASSES[s3_full_map.get(i, 0)])

    with open(PRED_F, "w") as f:
        json.dump({"total_frames": T, "predictions": full_preds,
                   "ground_truth": list(json.load(open(LABELS_F))["labels"])}, f)
    print(f"Saved predictions → {PRED_F}")

    RESULTS_F.write_text("".join(out_lines))
    print(f"Saved results → {RESULTS_F}")


if __name__ == "__main__":
    main()
