#!/bin/bash
# setup_tracknet.sh — Setup TrackNetV3 for shuttle detection
#
# Run from phase2/ directory:
#   bash setup_tracknet.sh
#
# This will:
#   1. Clone TrackNetV3 repo
#   2. Download pretrained checkpoints
#   3. Install requirements
#   4. Verify installation

set -e

echo "═══════════════════════════════════════════════"
echo "  Setting up TrackNetV3 for shuttle detection"
echo "═══════════════════════════════════════════════"

PHASE2_DIR=$(pwd)
TRACKNET_DIR="${PHASE2_DIR}/TrackNetV3"

# Step 1: Clone repo
if [ -d "$TRACKNET_DIR" ]; then
    echo "[1/4] TrackNetV3 already cloned at ${TRACKNET_DIR}"
else
    echo "[1/4] Cloning TrackNetV3..."
    git clone https://github.com/qaz812345/TrackNetV3.git
fi

cd "$TRACKNET_DIR"

# Step 2: Install requirements
echo "[2/4] Installing requirements..."
pip install -r requirements.txt --break-system-packages 2>/dev/null || \
pip install -r requirements.txt

# Step 3: Download checkpoints
if [ -f "ckpts/TrackNet_best.pt" ] && [ -f "ckpts/InpaintNet_best.pt" ]; then
    echo "[3/4] Checkpoints already exist"
else
    echo "[3/4] Downloading pretrained checkpoints..."
    echo ""
    echo "  ┌─────────────────────────────────────────────────────────┐"
    echo "  │  AUTO-DOWNLOAD: Attempting gdown for Google Drive file  │"
    echo "  │                                                         │"
    echo "  │  If this fails, manually download from:                 │"
    echo "  │  https://drive.google.com/file/d/1CfzE87a0f6LhBp0kniSl1-89zaLCZ8cA │"
    echo "  │                                                         │"
    echo "  │  Then unzip into ${TRACKNET_DIR}/ckpts/                 │"
    echo "  └─────────────────────────────────────────────────────────┘"
    echo ""

    pip install gdown --break-system-packages 2>/dev/null || pip install gdown

    mkdir -p ckpts
    gdown "1CfzE87a0f6LhBp0kniSl1-89zaLCZ8cA" -O TrackNetV3_ckpts.zip

    if [ -f "TrackNetV3_ckpts.zip" ]; then
        unzip -o TrackNetV3_ckpts.zip
        echo "  Checkpoints extracted."
    else
        echo "  ERROR: Download failed. Please download manually."
        echo "  URL: https://drive.google.com/file/d/1CfzE87a0f6LhBp0kniSl1-89zaLCZ8cA"
        exit 1
    fi
fi

# Step 4: Verify
echo "[4/4] Verifying installation..."
cd "$PHASE2_DIR"

python3 -c "
import sys
sys.path.insert(0, '${TRACKNET_DIR}')
from model import TrackNet, InpaintNet
import torch

# Load models
tracknet = TrackNet(in_dim=3, out_dim=3)
print(f'  TrackNet: {sum(p.numel() for p in tracknet.parameters()):,} parameters')

inpaintnet = InpaintNet(in_dim=3, out_dim=3)
print(f'  InpaintNet: {sum(p.numel() for p in inpaintnet.parameters()):,} parameters')

# Check checkpoints
import os
ckpt_dir = '${TRACKNET_DIR}/ckpts'
tracknet_ckpt = os.path.join(ckpt_dir, 'TrackNet_best.pt')
inpaint_ckpt = os.path.join(ckpt_dir, 'InpaintNet_best.pt')

if os.path.exists(tracknet_ckpt):
    print(f'  TrackNet checkpoint: OK ({os.path.getsize(tracknet_ckpt) / 1e6:.1f} MB)')
else:
    print('  TrackNet checkpoint: MISSING')

if os.path.exists(inpaint_ckpt):
    print(f'  InpaintNet checkpoint: OK ({os.path.getsize(inpaint_ckpt) / 1e6:.1f} MB)')
else:
    print('  InpaintNet checkpoint: MISSING')

print()
print('  ✓ TrackNetV3 setup complete!')
"

echo ""
echo "═══════════════════════════════════════════════"
echo "  Setup complete. TrackNetV3 ready."
echo "═══════════════════════════════════════════════"
