"""
train_shot_tcn.py — Leave-one-out cross-validation (LOO-CV) training for ShotTCN.

Folds:
  Fold 1: Train on match2 (26 shots), Test on IMG_3525 (16 shots)
  Fold 2: Train on IMG_3525 (16 shots), Test on match2 (26 shots)

Both folds run automatically in sequence.

Saves per fold:
  runs/fold1_train_match2/best.pt        — best val-F1 checkpoint
  runs/fold1_train_match2/training_log.json
  runs/fold2_train_IMG3525/best.pt
  runs/fold2_train_IMG3525/training_log.json

Usage:
    conda run -n vjepa2 python experiments/exp006_tcn_shot_detection/train_shot_tcn.py
"""

import json
import sys
import numpy as np
from pathlib import Path

import torch
import torch.optim as optim
from scipy.signal import find_peaks

# ── Local imports ──────────────────────────────────────────────────────────────
EXP006_DIR   = Path(__file__).parent
PROLENS_ROOT = EXP006_DIR.parent.parent
sys.path.insert(0, str(EXP006_DIR))

from tcn_model import ShotTCN, focal_bce
from label_generator import generate_labels

# ── Config ─────────────────────────────────────────────────────────────────────
VIDEOS = ["IMG_3525", "match2"]

EPOCHS          = 100
PATIENCE        = 20       # early stopping on val detection-F1
LR              = 1e-3
WEIGHT_DECAY    = 1e-4
PEAK_HEIGHT     = 0.35     # minimum probability to count as a shot peak
PEAK_DISTANCE   = 20       # minimum frames between peaks
TOLERANCE       = 20       # ±frames for TP matching

# Augmentation params
AUG_SHIFT_MAX   = 5        # ±5 frames time shift
AUG_NOISE_STD   = 0.02     # Gaussian noise std
AUG_DROP_PROB   = 0.15     # probability of zeroing each feature column

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── Data loading ───────────────────────────────────────────────────────────────

def load_video_data(video: str):
    """Load features and labels for a video. Returns (features, labels, contact_frames)."""
    feat_path  = EXP006_DIR / "data" / f"{video}_features.npy"
    label_path = EXP006_DIR / "data" / f"{video}_labels.npy"

    if not feat_path.exists():
        raise FileNotFoundError(
            f"Features not found: {feat_path}\n"
            f"Run: conda run -n vjepa2 python experiments/exp006_tcn_shot_detection/"
            f"feature_extractor.py --video {video}"
        )

    features = np.load(feat_path)   # [T, 15]
    T = features.shape[0]

    # Labels: try pre-saved first, otherwise generate on the fly
    if label_path.exists():
        labels = np.load(label_path)   # [T,]
        # Load contact frames from shots_gt.json
        shots_gt_path = EXP006_DIR / "data" / f"{video}_shots_gt.json"
        if shots_gt_path.exists():
            with open(shots_gt_path) as f:
                shot_meta = json.load(f)
            contact_frames = [s["contact_frame"] for s in shot_meta]
        else:
            _, contact_frames, _ = generate_labels(video, T)
    else:
        labels, contact_frames, shot_meta = generate_labels(video, T)

    print(f"  Loaded {video}: features {features.shape}, "
          f"labels {labels.shape}, {len(contact_frames)} shots")
    return features, labels, contact_frames


# ── Augmentation ───────────────────────────────────────────────────────────────

def augment(features: np.ndarray, labels: np.ndarray, rng: np.random.Generator):
    """Apply temporal augmentation to a single training sequence."""
    feat = features.copy()
    lbl  = labels.copy()

    # Time shift: np.roll wraps around
    shift = rng.integers(-AUG_SHIFT_MAX, AUG_SHIFT_MAX + 1)
    if shift != 0:
        feat = np.roll(feat, shift, axis=0)
        lbl  = np.roll(lbl,  shift, axis=0)

    # Gaussian noise
    feat = feat + rng.normal(0.0, AUG_NOISE_STD, feat.shape)

    # Feature dropout: zero 1-2 random columns
    for col in range(feat.shape[1]):
        if rng.random() < AUG_DROP_PROB:
            feat[:, col] = 0.0

    return feat.astype(np.float32), lbl.astype(np.float32)


# ── Evaluation helper ──────────────────────────────────────────────────────────

def evaluate_detection(probs: np.ndarray, contact_frames: list[int]):
    """
    Compute detection Precision, Recall, F1 at ±TOLERANCE frame tolerance.

    Parameters
    ----------
    probs         : [T,] probability curve (after Gaussian smoothing)
    contact_frames: list of GT contact frames

    Returns
    -------
    (precision, recall, f1, tp, fp, fn)
    """
    from scipy.ndimage import gaussian_filter1d
    smoothed = gaussian_filter1d(probs, sigma=3)
    peaks, _ = find_peaks(smoothed, height=PEAK_HEIGHT, distance=PEAK_DISTANCE)
    peaks    = peaks.tolist()

    gt_used   = [False] * len(contact_frames)
    pred_used = [False] * len(peaks)

    tp = 0
    for pi, peak in enumerate(peaks):
        best_dist = TOLERANCE + 1
        best_gi   = -1
        for gi, cf in enumerate(contact_frames):
            if not gt_used[gi] and abs(peak - cf) <= TOLERANCE:
                d = abs(peak - cf)
                if d < best_dist:
                    best_dist = d
                    best_gi   = gi
        if best_gi >= 0:
            tp += 1
            gt_used[best_gi]   = True
            pred_used[pi]      = True

    fp = sum(1 for u in pred_used if not u)
    fn = sum(1 for u in gt_used   if not u)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)

    return precision, recall, f1, tp, fp, fn


# ── Training loop ──────────────────────────────────────────────────────────────

def train_fold(fold_idx: int, train_video: str, test_video: str) -> None:
    """Train one LOO-CV fold."""
    fold_name = f"fold{fold_idx}_train_{train_video}"
    run_dir   = EXP006_DIR / "runs" / fold_name
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Fold {fold_idx}: train={train_video}  test={test_video}")
    print(f"  Output: {run_dir}")
    print(f"  Device: {DEVICE}")
    print(f"{'='*60}")

    # Load data
    train_feat, train_lbl, _                = load_video_data(train_video)
    test_feat,  test_lbl,  test_contacts    = load_video_data(test_video)

    # Convert to tensors
    test_feat_t = torch.tensor(test_feat,  dtype=torch.float32).unsqueeze(0).to(DEVICE)  # [1,T,15]

    # Model, optimizer, scheduler
    model     = ShotTCN().to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    rng = np.random.default_rng(seed=42 + fold_idx)

    best_f1       = -1.0
    best_epoch    = 0
    patience_cnt  = 0
    training_log: list[dict] = []

    for epoch in range(1, EPOCHS + 1):
        # ── Training step ─────────────────────────────────────────────────────
        model.train()
        aug_feat, aug_lbl = augment(train_feat, train_lbl, rng)
        x = torch.tensor(aug_feat, dtype=torch.float32).unsqueeze(0).to(DEVICE)  # [1,T,15]
        y = torch.tensor(aug_lbl,  dtype=torch.float32).unsqueeze(0).to(DEVICE)  # [1,T]

        optimizer.zero_grad()
        pred = model(x)           # [1, T]
        loss = focal_bce(pred, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        train_loss = loss.item()

        # ── Validation (test video, no augmentation) ──────────────────────────
        model.eval()
        with torch.no_grad():
            test_pred = model(test_feat_t).squeeze(0).cpu().numpy()  # [T,]

        precision, recall, f1, tp, fp, fn = evaluate_detection(test_pred, test_contacts)

        # ── Logging ───────────────────────────────────────────────────────────
        log_entry = {
            "epoch":        epoch,
            "train_loss":   round(train_loss, 6),
            "val_f1":       round(f1,        4),
            "val_precision": round(precision, 4),
            "val_recall":   round(recall,    4),
            "val_tp":       tp,
            "val_fp":       fp,
            "val_fn":       fn,
        }
        training_log.append(log_entry)

        # ── Progress print every 10 epochs ────────────────────────────────────
        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{EPOCHS}  "
                  f"loss={train_loss:.4f}  "
                  f"F1={f1:.3f}  P={precision:.3f}  R={recall:.3f}  "
                  f"TP={tp} FP={fp} FN={fn}")

        # ── Early stopping + best model checkpoint ────────────────────────────
        if f1 > best_f1:
            best_f1      = f1
            best_epoch   = epoch
            patience_cnt = 0
            torch.save(model.state_dict(), run_dir / "best.pt")
        else:
            patience_cnt += 1
            if patience_cnt >= PATIENCE:
                print(f"\n  Early stop at epoch {epoch} "
                      f"(best F1={best_f1:.3f} at epoch {best_epoch})")
                break

    # ── Save training log ──────────────────────────────────────────────────────
    log_path = run_dir / "training_log.json"
    with open(log_path, "w") as f:
        json.dump({
            "fold":          fold_name,
            "train_video":   train_video,
            "test_video":    test_video,
            "best_epoch":    best_epoch,
            "best_val_f1":   round(best_f1, 4),
            "total_epochs":  len(training_log),
            "log":           training_log,
        }, f, indent=2)

    print(f"\n  FOLD {fold_idx} COMPLETE")
    print(f"  Best Val F1: {best_f1:.3f} at epoch {best_epoch}")
    print(f"  Saved: {run_dir / 'best.pt'}")
    print(f"  Saved: {log_path}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    print(f"\n{'#'*60}")
    print(f"  exp006 TCN Shot Detection — LOO-CV Training")
    print(f"  Videos: {VIDEOS}")
    print(f"  Epochs: {EPOCHS}, Patience: {PATIENCE}")
    print(f"  Device: {DEVICE}")
    print(f"{'#'*60}")

    # Verify all feature files exist before starting
    for video in VIDEOS:
        feat_path = EXP006_DIR / "data" / f"{video}_features.npy"
        if not feat_path.exists():
            print(f"\n[ERROR] Missing features for '{video}': {feat_path}")
            print(f"  Run first:")
            print(f"    conda run -n vjepa2 python {EXP006_DIR}/feature_extractor.py --video {video}")
            sys.exit(1)

    # Fold 1: train on VIDEOS[1]=match2, test on VIDEOS[0]=IMG_3525
    train_fold(fold_idx=1, train_video=VIDEOS[1], test_video=VIDEOS[0])

    # Fold 2: train on VIDEOS[0]=IMG_3525, test on VIDEOS[1]=match2
    train_fold(fold_idx=2, train_video=VIDEOS[0], test_video=VIDEOS[1])

    print(f"\n{'#'*60}")
    print(f"  ALL FOLDS COMPLETE")
    print(f"  Fold 1 model: {EXP006_DIR / 'runs' / 'fold1_train_match2' / 'best.pt'}")
    print(f"  Fold 2 model: {EXP006_DIR / 'runs' / 'fold2_train_IMG3525' / 'best.pt'}")
    print(f"{'#'*60}\n")


if __name__ == "__main__":
    main()
