#!/usr/bin/env bash
# setup_wasb.sh — Clone WASB-SBDT, download weights, check env compatibility
# Run from: ~/vjepa2/prolens/experiments/exp001_wasb_tracknet_ensemble/
# Do NOT run this with conda run — it manages conda itself.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WASB_DIR="$SCRIPT_DIR/WASB-SBDT"
WEIGHTS_FILE="wasb_badminton_best.pth.tar"
WEIGHTS_URL="https://github.com/nttcom/WASB-SBDT/releases/download/v1.0.0/$WEIGHTS_FILE"
OUTPUT_DIR="$SCRIPT_DIR/output"
WASB_ENV="wasb"
VJEPA_ENV="vjepa2"

echo "======================================================"
echo "  EXP-001: WASB-SBDT Setup"
echo "======================================================"

# ── 1. Create output directory ─────────────────────────────────────────────
mkdir -p "$OUTPUT_DIR"
echo "[1/5] Output directory: $OUTPUT_DIR"

# ── 2. Clone WASB-SBDT ────────────────────────────────────────────────────
if [ -d "$WASB_DIR/.git" ]; then
    echo "[2/5] WASB-SBDT already cloned — pulling latest..."
    git -C "$WASB_DIR" pull --ff-only
else
    echo "[2/5] Cloning WASB-SBDT..."
    git clone https://github.com/nttcom/WASB-SBDT.git "$WASB_DIR"
fi

# ── 3. Download pretrained weights ────────────────────────────────────────
CKPT_DIR="$WASB_DIR/checkpoints"
mkdir -p "$CKPT_DIR"

if [ -f "$CKPT_DIR/$WEIGHTS_FILE" ]; then
    echo "[3/5] Weights already present: $CKPT_DIR/$WEIGHTS_FILE"
else
    echo "[3/5] Downloading badminton weights..."
    # Try the GitHub releases URL first
    if wget -q --show-progress -O "$CKPT_DIR/$WEIGHTS_FILE" "$WEIGHTS_URL"; then
        echo "      Downloaded from GitHub releases."
    else
        echo "      GitHub releases URL failed. Trying fallback via WASB setup script..."
        # Some repos provide a download script inside their codebase
        if [ -f "$WASB_DIR/download_weights.sh" ]; then
            bash "$WASB_DIR/download_weights.sh" "$CKPT_DIR"
        elif [ -f "$WASB_DIR/scripts/download_models.sh" ]; then
            bash "$WASB_DIR/scripts/download_models.sh" "$CKPT_DIR"
        else
            echo ""
            echo "  WARNING: Could not download weights automatically."
            echo "  Please manually download '$WEIGHTS_FILE' from:"
            echo "  https://github.com/nttcom/WASB-SBDT/releases"
            echo "  and place it in: $CKPT_DIR/"
            echo ""
        fi
    fi
fi

# ── 4. Check dependency compatibility with vjepa2 env ─────────────────────
echo "[4/5] Checking dependency compatibility with '$VJEPA_ENV' env..."

VJEPA_PYTHON=$(conda run -n "$VJEPA_ENV" python --version 2>&1)
VJEPA_TORCH=$(conda run -n "$VJEPA_ENV" python -c "import torch; print(torch.__version__)" 2>&1)
VJEPA_CUDA=$(conda run -n "$VJEPA_ENV" python -c "import torch; print(torch.version.cuda)" 2>&1)

echo "      vjepa2 Python : $VJEPA_PYTHON"
echo "      vjepa2 PyTorch: $VJEPA_TORCH"
echo "      vjepa2 CUDA   : $VJEPA_CUDA"

# Parse WASB requirements
WASB_REQS="$WASB_DIR/requirements.txt"
CONFLICTS=0

if [ -f "$WASB_REQS" ]; then
    echo "      WASB requirements.txt found — checking for conflicts..."
    # Check Python version compatibility (WASB was tested on 3.8)
    PYTHON_MAJOR=$(conda run -n "$VJEPA_ENV" python -c "import sys; print(sys.version_info.major)")
    PYTHON_MINOR=$(conda run -n "$VJEPA_ENV" python -c "import sys; print(sys.version_info.minor)")
    if [ "$PYTHON_MAJOR" -eq 3 ] && [ "$PYTHON_MINOR" -ge 11 ]; then
        echo "      WARNING: vjepa2 uses Python $PYTHON_MAJOR.$PYTHON_MINOR; WASB tested on 3.8."
        echo "               Some dependencies may not install cleanly."
        CONFLICTS=1
    fi

    # Quick check: can we import key WASB deps in vjepa2?
    MISSING_DEPS=""
    while IFS= read -r line; do
        # Strip comments and version specifiers for package name
        pkg=$(echo "$line" | sed 's/#.*//' | sed 's/[>=<!=].*//' | tr -d ' ')
        [ -z "$pkg" ] && continue
        if ! conda run -n "$VJEPA_ENV" python -c "import $pkg" 2>/dev/null; then
            MISSING_DEPS="$MISSING_DEPS $pkg"
            CONFLICTS=1
        fi
    done < "$WASB_REQS"

    if [ -n "$MISSING_DEPS" ]; then
        echo "      Missing in vjepa2:$MISSING_DEPS"
    fi
else
    echo "      No requirements.txt found — assuming manual conflict check needed."
    CONFLICTS=1
fi

# ── 5. Create separate wasb env if needed ────────────────────────────────
if [ "$CONFLICTS" -ne 0 ]; then
    echo ""
    echo "[5/5] Conflicts detected. Creating separate '$WASB_ENV' conda environment..."

    if conda env list | grep -q "^$WASB_ENV "; then
        echo "      '$WASB_ENV' env already exists — skipping creation."
    else
        # WASB tested on Python 3.8; use 3.9 for broader package availability
        conda create -y -n "$WASB_ENV" python=3.9

        # Install PyTorch with CUDA 11.x (closest to WASB's tested environment)
        conda run -n "$WASB_ENV" pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 \
            --extra-index-url https://download.pytorch.org/whl/cu117

        if [ -f "$WASB_REQS" ]; then
            echo "      Installing WASB requirements into '$WASB_ENV'..."
            conda run -n "$WASB_ENV" pip install -r "$WASB_REQS" || {
                echo "      WARNING: Some requirements failed. Manual intervention may be needed."
            }
        fi

        # Install additional deps commonly needed by WASB
        conda run -n "$WASB_ENV" pip install opencv-python-headless pandas tqdm

        echo "      '$WASB_ENV' env created."
    fi

    echo ""
    echo "  NOTE: run_wasb_inference.py will automatically use 'conda run -n $WASB_ENV'"
    echo "        because a conflict was detected. Set WASB_USE_SEPARATE_ENV=1 to force this."
    echo "        Set WASB_USE_SEPARATE_ENV=0 to force using vjepa2."
    echo ""
    # Write a flag file so run_wasb_inference.py can detect this
    echo "$WASB_ENV" > "$SCRIPT_DIR/.wasb_env"
else
    echo ""
    echo "[5/5] No conflicts — WASB can run inside '$VJEPA_ENV' env."
    echo "$VJEPA_ENV" > "$SCRIPT_DIR/.wasb_env"
fi

echo ""
echo "======================================================"
echo "  Setup complete."
echo "  Active WASB env: $(cat "$SCRIPT_DIR/.wasb_env")"
echo "  Weights:         $CKPT_DIR/$WEIGHTS_FILE"
echo "======================================================"
echo ""
echo "Next step:"
echo "  conda run -n $(cat "$SCRIPT_DIR/.wasb_env") python run_wasb_inference.py \\"
echo "      --video ~/vjepa2/prolens/IMG_3525.mp4 \\"
echo "      --output output/wasb_detections.csv"
