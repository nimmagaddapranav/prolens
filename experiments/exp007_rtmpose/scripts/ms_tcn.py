"""
ms_tcn.py — Multi-Stage Temporal Convolutional Network for badminton shot segmentation.

Input:  output/IMG_3525_features.npy  [T=1529, C=230]
Labels: output/IMG_3525_frame_labels.json

Architecture: 3-stage MS-TCN
  - Input projection: 230 → 64 (1×1 conv)
  - Stage 1 (Prediction):  10 dilated conv layers, dilations 1→512, 64 ch → num_classes
  - Stage 2 (Refinement): softmax(stage1) → 64 → same 10 layers → num_classes
  - Stage 3 (Refinement): softmax(stage2) → 64 → same 10 layers → num_classes

Training: leave-one-rally-out cross-validation (4 folds), 200 epochs, Adam lr=5e-4
Loss: class-weighted CE + 0.15 × smoothing loss (clamp at τ=4)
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

# ── Paths ─────────────────────────────────────────────────────────────────────
EXP      = Path(__file__).parent.parent
FEAT_F   = EXP / "output/IMG_3525_features.npy"
LABELS_F = EXP / "output/IMG_3525_frame_labels.json"
GT_F     = Path("/home/ubuntu/vjepa2/prolens/videoPreprocessor/ground_truth.json")
MODEL_F  = EXP / "models/ms_tcn_best.pt"
PRED_F   = EXP / "output/ms_tcn_predictions.json"
RESULTS_F= EXP / "output/ms_tcn_results.txt"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Hyper-parameters ──────────────────────────────────────────────────────────
IN_CHANNELS  = 230
HIDDEN       = 64
DILATIONS    = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
KERNEL_SIZE  = 3
DROPOUT      = 0.3
EPOCHS       = 200
LR           = 5e-4
LAMBDA_SMOOTH= 0.15
TAU          = 4.0    # smoothing loss clamp threshold


# ══════════════════════════════════════════════════════════════════════════════
# Model
# ══════════════════════════════════════════════════════════════════════════════

class DilatedResBlock(nn.Module):
    """Single dilated residual conv block: Conv → ReLU → Dropout → residual add."""
    def __init__(self, channels: int, dilation: int, kernel: int, dropout: float):
        super().__init__()
        pad = dilation * (kernel - 1) // 2  # same-length output
        self.conv    = nn.Conv1d(channels, channels, kernel,
                                 padding=pad, dilation=dilation)
        self.norm    = nn.InstanceNorm1d(channels, affine=True)
        self.drop    = nn.Dropout(dropout)

    def forward(self, x):
        return x + self.drop(F.relu(self.norm(self.conv(x))))


class SingleStage(nn.Module):
    """One MS-TCN stage: input projection + N dilated res-blocks + output projection."""
    def __init__(self, in_ch: int, hidden: int, num_classes: int,
                 dilations, kernel: int, dropout: float):
        super().__init__()
        self.input_proj  = nn.Conv1d(in_ch, hidden, 1)
        self.blocks      = nn.ModuleList([
            DilatedResBlock(hidden, d, kernel, dropout) for d in dilations
        ])
        self.output_proj = nn.Conv1d(hidden, num_classes, 1)

    def forward(self, x):
        # x: [B, in_ch, T]
        h = self.input_proj(x)
        for blk in self.blocks:
            h = blk(h)
        return self.output_proj(h)   # [B, num_classes, T]


class MSTCN(nn.Module):
    """3-stage MS-TCN."""
    def __init__(self, in_channels: int, hidden: int, num_classes: int,
                 dilations, kernel: int, dropout: float):
        super().__init__()
        self.stage1 = SingleStage(in_channels,  hidden, num_classes, dilations, kernel, dropout)
        self.stage2 = SingleStage(num_classes,  hidden, num_classes, dilations, kernel, dropout)
        self.stage3 = SingleStage(num_classes,  hidden, num_classes, dilations, kernel, dropout)

    def forward(self, x):
        # x: [B, C, T]
        out1 = self.stage1(x)
        out2 = self.stage2(F.softmax(out1, dim=1))
        out3 = self.stage3(F.softmax(out2, dim=1))
        return out1, out2, out3       # all [B, num_classes, T]


# ══════════════════════════════════════════════════════════════════════════════
# Loss
# ══════════════════════════════════════════════════════════════════════════════

def smooth_loss(logits: torch.Tensor, tau: float = TAU) -> torch.Tensor:
    """
    MSE between adjacent-frame logits, clamped at tau.
    logits: [B, C, T]
    """
    diff = logits[:, :, 1:] - logits[:, :, :-1]   # [B, C, T-1]
    return torch.mean(torch.clamp(diff ** 2, max=tau ** 2))


def total_loss(preds_list, targets: torch.Tensor,
               ce_weight: torch.Tensor, lam: float = LAMBDA_SMOOTH):
    """
    preds_list: list of [B, C, T] logits (one per stage)
    targets:    [B, T] long
    """
    loss = 0.0
    for logits in preds_list:
        # Cross-entropy: logits [B,C,T] → [B*T, C], targets [B*T]
        B, C, T = logits.shape
        ce = F.cross_entropy(
            logits.permute(0, 2, 1).reshape(-1, C),
            targets.reshape(-1),
            weight=ce_weight,
        )
        sl = smooth_loss(logits)
        loss += ce + lam * sl
    return loss / len(preds_list)


# ══════════════════════════════════════════════════════════════════════════════
# Data loading & CV fold setup
# ══════════════════════════════════════════════════════════════════════════════

def load_data():
    feats  = np.load(FEAT_F).astype(np.float32)        # [T, 230]
    with open(LABELS_F) as f:
        raw_labels = json.load(f)["labels"]
    with open(GT_F) as f:
        gt = json.load(f)
    return feats, raw_labels, gt


def build_label_map(raw_labels):
    classes = sorted(set(raw_labels))
    cls2idx = {c: i for i, c in enumerate(classes)}
    return classes, cls2idx


def build_folds(gt, raw_labels):
    """
    Leave-one-rally-out: 4 folds.
    Test = held-out rally frames + immediately surrounding break segments.
    Train = everything else.
    """
    segs = gt["segments"]
    rallies = [s for s in segs if s["type"] == "rally"]
    breaks  = [s for s in segs if s["type"] == "break"]
    T = len(raw_labels)

    folds = []
    for ri, rally in enumerate(rallies):
        r_start, r_end = rally["start_frame"], rally["end_frame"]

        # Surrounding breaks: break whose end == rally start or start == rally end
        test_frames = set(range(r_start, min(r_end + 1, T)))
        for brk in breaks:
            if brk["end_frame"] == r_start or brk["start_frame"] == r_end:
                test_frames.update(range(brk["start_frame"],
                                         min(brk["end_frame"] + 1, T)))

        train_frames = [i for i in range(T) if i not in test_frames]
        test_frames  = sorted(test_frames)
        folds.append({
            "rally_idx":    ri + 1,
            "test_frames":  test_frames,
            "train_frames": train_frames,
            "rally_range":  (r_start, r_end),
        })
    return folds


# ══════════════════════════════════════════════════════════════════════════════
# Training & evaluation
# ══════════════════════════════════════════════════════════════════════════════

def train_one_fold(feats_t: torch.Tensor, labels_t: torch.Tensor,
                   train_idx: list, num_classes: int,
                   class_weights: torch.Tensor, epochs: int):
    """Train MS-TCN on training frames, return model."""
    model = MSTCN(IN_CHANNELS, HIDDEN, num_classes,
                  DILATIONS, KERNEL_SIZE, DROPOUT).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)

    # Training sequence: [1, C, T_train]
    x_train = feats_t[:, train_idx, :].permute(0, 2, 1)   # [1, 230, T_train]
    y_train = labels_t[:, train_idx]                        # [1, T_train]

    best_loss = float("inf")
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        preds = model(x_train)
        loss = total_loss(preds, y_train, class_weights)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if loss.item() < best_loss:
            best_loss = loss.item()
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 50 == 0:
            print(f"    epoch {epoch:>3}/{epochs}  loss={loss.item():.4f}")

    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def predict(model, feats_t: torch.Tensor, idx: list) -> np.ndarray:
    model.eval()
    x = feats_t[:, idx, :].permute(0, 2, 1)   # [1, C, T_test]
    _, _, out = model(x)                        # use final stage
    return out[0].argmax(dim=0).cpu().numpy()   # [T_test]


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print(f"Device: {DEVICE}")
    print("Loading data...")
    feats, raw_labels, gt = load_data()
    classes, cls2idx = build_label_map(raw_labels)
    num_classes = len(classes)
    print(f"Classes ({num_classes}): {classes}")

    T = len(raw_labels)
    label_idx = np.array([cls2idx[l] for l in raw_labels], dtype=np.int64)

    # Class weights (inverse frequency)
    counts = Counter(raw_labels)
    weights = np.array([T / (num_classes * counts[c]) for c in classes], dtype=np.float32)
    class_weights = torch.tensor(weights).to(DEVICE)
    print("Class weights:", {c: f"{w:.2f}" for c, w in zip(classes, weights)})

    # Tensors
    feats_t  = torch.tensor(feats).unsqueeze(0).to(DEVICE)     # [1, T, 230]
    labels_t = torch.tensor(label_idx).unsqueeze(0).to(DEVICE) # [1, T]

    folds = build_folds(gt, raw_labels)

    fold_results = []
    all_true, all_pred = [], []
    best_fold_f1   = -1
    best_fold_model = None

    for fold in folds:
        ri = fold["rally_idx"]
        r_start, r_end = fold["rally_range"]
        test_idx  = fold["test_frames"]
        train_idx = fold["train_frames"]
        print(f"\n{'='*60}")
        print(f"Fold {ri}/4 — Rally {ri} (frames {r_start}–{r_end})")
        print(f"  Train: {len(train_idx)} frames | Test: {len(test_idx)} frames")

        t0 = time.time()
        model = train_one_fold(feats_t, labels_t, train_idx,
                               num_classes, class_weights, EPOCHS)
        elapsed = time.time() - t0
        print(f"  Trained in {elapsed:.1f}s")

        pred_idx = predict(model, feats_t, test_idx)
        true_idx = label_idx[test_idx]

        pred_labels = [classes[i] for i in pred_idx]
        true_labels = [classes[i] for i in true_idx]

        acc = accuracy_score(true_idx, pred_idx)
        macro_f1 = f1_score(true_idx, pred_idx, average="macro",
                            zero_division=0, labels=list(range(num_classes)))
        print(f"  Accuracy: {acc:.3f}  Macro-F1: {macro_f1:.3f}")
        print(classification_report(true_labels, pred_labels,
                                    zero_division=0, digits=3))

        fold_results.append({"fold": ri, "acc": acc, "macro_f1": macro_f1,
                              "n_test": len(test_idx)})
        all_true.extend(true_labels)
        all_pred.extend(pred_labels)

        if macro_f1 > best_fold_f1:
            best_fold_f1 = macro_f1
            best_fold_model = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # ── Overall metrics ───────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("OVERALL (aggregated across all folds)")
    overall_f1  = f1_score([cls2idx[l] for l in all_true],
                            [cls2idx[l] for l in all_pred],
                            average="macro", zero_division=0,
                            labels=list(range(num_classes)))
    overall_acc = accuracy_score(all_true, all_pred)
    print(f"Accuracy: {overall_acc:.3f}  Macro-F1: {overall_f1:.3f}")
    print(classification_report(all_true, all_pred, zero_division=0, digits=3))

    # ── Save best model ───────────────────────────────────────────────────────
    MODEL_F.parent.mkdir(exist_ok=True)
    torch.save({
        "state_dict":  best_fold_model,
        "classes":     classes,
        "in_channels": IN_CHANNELS,
        "hidden":      HIDDEN,
        "dilations":   DILATIONS,
        "kernel_size": KERNEL_SIZE,
        "dropout":     DROPOUT,
    }, MODEL_F)
    print(f"\nSaved best model → {MODEL_F}")

    # ── Full-video predictions (best fold model) ──────────────────────────────
    best_model = MSTCN(IN_CHANNELS, HIDDEN, num_classes,
                       DILATIONS, KERNEL_SIZE, DROPOUT).to(DEVICE)
    best_model.load_state_dict({k: v.to(DEVICE) for k, v in best_fold_model.items()})
    all_idx = list(range(T))
    full_pred_idx = predict(best_model, feats_t, all_idx)
    full_pred_labels = [classes[i] for i in full_pred_idx]

    with open(PRED_F, "w") as f:
        json.dump({
            "total_frames":   T,
            "classes":        classes,
            "predictions":    full_pred_labels,
            "ground_truth":   raw_labels,
        }, f)
    print(f"Saved predictions → {PRED_F}")

    # ── Results text file ─────────────────────────────────────────────────────
    lines = []
    lines.append("MS-TCN Results — IMG_3525\n")
    lines.append(f"Classes: {classes}\n\n")
    for fr in fold_results:
        lines.append(f"Fold {fr['fold']}: acc={fr['acc']:.3f}  macro_f1={fr['macro_f1']:.3f}  n_test={fr['n_test']}\n")
    lines.append(f"\nOverall: acc={overall_acc:.3f}  macro_f1={overall_f1:.3f}\n\n")
    lines.append(classification_report(all_true, all_pred, zero_division=0, digits=3))
    RESULTS_F.write_text("".join(lines))
    print(f"Saved results → {RESULTS_F}")


if __name__ == "__main__":
    main()
