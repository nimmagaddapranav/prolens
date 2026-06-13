#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# exp003: Download V-JEPA 2.1 checkpoints into /home/ubuntu/vjepa2.1/checkpoints/
#
# V-JEPA 2 checkpoints (already in /home/ubuntu/vjepa2/checkpoints/):
#   vitl.pt                         ← ViT-L, 256px, 300M params
#   vitg-384.pt                     ← ViT-g, 384px, 1B params
#   ssv2-vitg-384-64x2x3.pt         ← SSv2 probe
#
# V-JEPA 2.1 checkpoints (downloading to /home/ubuntu/vjepa2.1/checkpoints/):
#   vjepa2_1_vitb_dist_vitG_384.pt  ← ViT-B, 384px,  80M  (distilled from ViT-G)
#   vjepa2_1_vitl_dist_vitG_384.pt  ← ViT-L, 384px, 300M  (distilled from ViT-G) ← START HERE
#   vjepa2_1_vitg_384.pt            ← ViT-g, 384px,  1B
#   vjepa2_1_vitG_384.pt            ← ViT-G, 384px,  2B   (very large, skip for now)
#
# RECOMMENDED for exp003: ViT-L 384px (same 300M params as current vitl.pt,
# but better training objective + higher resolution → fair apples-to-apples comparison)
# ─────────────────────────────────────────────────────────────────────────────

DEST="/home/ubuntu/vjepa2.1/checkpoints"
BASE="https://dl.fbaipublicfiles.com/vjepa2"

echo "Downloading V-JEPA 2.1 checkpoints to $DEST"
echo ""

# ── ViT-L 384px (RECOMMENDED — download this first) ─────────────────────────
echo "[1/2] ViT-L 384px (300M params, ~1.2GB) — primary experiment model"
wget -c "${BASE}/vjepa2_1_vitl_dist_vitG_384.pt" -P "$DEST"

# ── ViT-B 384px (optional — faster iteration, smaller model) ────────────────
echo ""
echo "[2/2] ViT-B 384px (80M params, ~300MB) — optional, for fast ablations"
echo "      Uncomment below to download:"
# wget -c "${BASE}/vjepa2_1_vitb_dist_vitG_384.pt" -P "$DEST"

# ── NOT downloading — too large for initial experiment ──────────────────────
# wget -c "${BASE}/vjepa2_1_vitg_384.pt" -P "$DEST"   # 1B params, ~4GB
# wget -c "${BASE}/vjepa2_1_vitG_384.pt" -P "$DEST"   # 2B params, ~8GB

echo ""
echo "Done. Contents of $DEST:"
ls -lh "$DEST"
