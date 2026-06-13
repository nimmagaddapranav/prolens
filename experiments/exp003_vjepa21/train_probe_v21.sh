#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# exp003: Train ProLens shot probe with V-JEPA 2.1 encoder
#
# Identical dataset + training setup as production (shot_v1).
# Only changes vs shot_v1:
#   1. conda env:   vjepa2  →  vjepa2.1
#   2. encoder:     vitl.pt (256px)  →  vjepa2_1_vitl_dist_vitG_384.pt (384px)
#   3. output dir:  runs/shot_v1/   →  runs/shot_v21/
#   4. clip resize: train_shot_probe.py resizes to 224 internally —
#                   V-JEPA 2.1 needs 384. See note below.
#
# PREREQUISITE: checkpoint must exist at:
#   /home/ubuntu/vjepa2.1/checkpoints/vjepa2_1_vitl_dist_vitG_384.pt
#   If not: bash experiments/exp003_vjepa21/download_checkpoints.sh
#
# Run from: /home/ubuntu/vjepa2/prolens/
# ─────────────────────────────────────────────────────────────────────────────

set -e

PROLENS="/home/ubuntu/vjepa2/prolens"
CKPT="/home/ubuntu/vjepa2.1/checkpoints/vjepa2_1_vitl_dist_vitG_384.pt"
LABELS="$PROLENS/videoPreprocessor/datasets/merged/clips/labels.json"
CLIPS_DIR="$PROLENS/videoPreprocessor/datasets/merged/clips/"
OUTPUT_DIR="$PROLENS/videoPreprocessor/runs/shot_v21/"
ENCODER_PATH="$PROLENS/experiments/exp003_vjepa21/encoder_v21.py"

# ── Pre-flight checks ────────────────────────────────────────────────────────
echo "[exp003] Pre-flight checks"

if [ ! -f "$CKPT" ]; then
    echo "ERROR: V-JEPA 2.1 checkpoint not found at $CKPT"
    echo "       Run: bash $PROLENS/experiments/exp003_vjepa21/download_checkpoints.sh"
    exit 1
fi

if [ ! -f "$LABELS" ]; then
    echo "ERROR: labels.json not found at $LABELS"
    echo "       Run merge_datasets.py first (see HowToTrainVjepa.md Step 4)"
    exit 1
fi

echo "  Checkpoint : $CKPT  ($(du -sh $CKPT | cut -f1))"
echo "  Labels     : $LABELS"
echo "  Output     : $OUTPUT_DIR"
echo "  Conda env  : vjepa2.1"
echo ""

# ── Smoke test encoder first ─────────────────────────────────────────────────
echo "[exp003] Smoke-testing V-JEPA 2.1 encoder..."
conda run -n vjepa2.1 python "$ENCODER_PATH"
echo ""

# ── Train probe ──────────────────────────────────────────────────────────────
# NOTE: train_shot_probe.py needs --encoder-path and --img-size args added
# to support swapping the encoder. See exp003 README for the patch.
# For now, run with the standalone train script below.
echo "[exp003] Starting probe training with V-JEPA 2.1..."

conda run -n vjepa2.1 python \
    "$PROLENS/experiments/exp003_vjepa21/train_probe_v21.py" \
    --labels      "$LABELS" \
    --clips-dir   "$CLIPS_DIR" \
    --output-dir  "$OUTPUT_DIR" \
    --epochs      50 \
    --frames-per-clip 16 \
    --batch-size  4 \
    --encoder-ckpt "$CKPT"

echo ""
echo "[exp003] Training complete. Results at $OUTPUT_DIR"
echo "         Run compare_results.py to compare with shot_v1."
