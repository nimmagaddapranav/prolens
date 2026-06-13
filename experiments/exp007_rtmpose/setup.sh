#!/bin/bash
# setup.sh — Install RTMPose dependencies and download RTMPose-l Body8 256x192 ONNX model
#
# Run from: ~/vjepa2/prolens/
# Usage:    bash experiments/exp007_rtmpose/setup.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS_DIR="$SCRIPT_DIR/models"
mkdir -p "$MODELS_DIR"

echo "============================================================"
echo "  exp007 RTMPose Setup"
echo "============================================================"

# ─── Step 1: Install onnxruntime-gpu ─────────────────────────────
echo ""
echo "[1/3] Installing onnxruntime-gpu + rtmlib + nvidia cuda libs ..."
/home/ubuntu/miniconda3/envs/vjepa2/bin/pip install \
    "onnxruntime-gpu==1.19.2" \
    rtmlib \
    nvidia-cufft-cu12 \
    nvidia-curand-cu12 \
    --quiet

# Write conda activation hook so LD_LIBRARY_PATH is set automatically
ACTIVATE_DIR="/home/ubuntu/miniconda3/envs/vjepa2/etc/conda/activate.d"
mkdir -p "$ACTIVATE_DIR"
cat > "$ACTIVATE_DIR/onnxruntime_cuda_libs.sh" << 'HOOKEOF'
#!/bin/bash
_NVIDIA_BASE="${CONDA_PREFIX}/lib/python3.12/site-packages/nvidia"
if [ -d "$_NVIDIA_BASE" ]; then
    _CUDA_LIBS=$(find "$_NVIDIA_BASE" -maxdepth 2 -name "lib" -type d | tr '\n' ':')
    export LD_LIBRARY_PATH="${_CUDA_LIBS}${LD_LIBRARY_PATH}"
fi
HOOKEOF
chmod +x "$ACTIVATE_DIR/onnxruntime_cuda_libs.sh"
echo "  Conda activation hook written (auto-sets LD_LIBRARY_PATH on activate)"

# Apply immediately for this session
NVIDIA_BASE="/home/ubuntu/miniconda3/envs/vjepa2/lib/python3.12/site-packages/nvidia"
export LD_LIBRARY_PATH="$(find $NVIDIA_BASE -maxdepth 2 -name "lib" -type d | tr '\n' ':')${LD_LIBRARY_PATH}"

echo "  Verifying onnxruntime-gpu ..."
/home/ubuntu/miniconda3/envs/vjepa2/bin/python -c "
import onnxruntime as ort
providers = ort.get_available_providers()
print(f'  onnxruntime {ort.__version__}')
print(f'  Providers: {providers}')
if 'CUDAExecutionProvider' in providers:
    print('  GPU: OK')
else:
    print('  WARNING: CUDAExecutionProvider not available — will run on CPU')
"

# ─── Step 2: Download RTMPose-l Body8 17kpt 256x192 ONNX ─────────
echo ""
echo "[2/3] Downloading RTMPose-l Body8 256x192 ONNX model ..."

POSE_MODEL="$MODELS_DIR/rtmpose-l_body8_256x192.onnx"

if [ -f "$POSE_MODEL" ]; then
    echo "  Already downloaded: $POSE_MODEL"
else
    # OpenMMLab CDN — RTMPose-l Body8 256x192
    POSE_URL="https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-l_simcc-body7_pt-body7_420e-256x192-4dba18fc_20230504.zip"
    ZIP_PATH="$MODELS_DIR/rtmpose-l_body8.zip"

    echo "  Downloading from OpenMMLab CDN ..."
    wget -q --show-progress -O "$ZIP_PATH" "$POSE_URL"

    echo "  Extracting ..."
    cd "$MODELS_DIR"
    unzip -q "$ZIP_PATH"

    # Find and rename the ONNX file
    ONNX_FOUND=$(find "$MODELS_DIR" -name "*.onnx" | head -1)
    if [ -n "$ONNX_FOUND" ]; then
        mv "$ONNX_FOUND" "$POSE_MODEL"
        echo "  Saved: $POSE_MODEL"
    else
        echo "  ERROR: No .onnx file found in zip. Contents:"
        ls -la "$MODELS_DIR/"
        exit 1
    fi

    # Cleanup zip and any extracted subdirs
    rm -f "$ZIP_PATH"
    find "$MODELS_DIR" -mindepth 1 -maxdepth 1 -type d -exec rm -rf {} + 2>/dev/null || true
fi

# ─── Step 3: Verify model loads ──────────────────────────────────
echo ""
echo "[3/3] Verifying model loads ..."
/home/ubuntu/miniconda3/envs/vjepa2/bin/python -c "
import onnxruntime as ort
import numpy as np

model_path = '${POSE_MODEL}'
providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
sess = ort.InferenceSession(model_path, providers=providers)

inp  = sess.get_inputs()[0]
outs = sess.get_outputs()
print(f'  Model: {model_path.split(\"/\")[-1]}')
print(f'  Input:  {inp.name}  shape={inp.shape}  dtype={inp.type}')
for o in outs:
    print(f'  Output: {o.name}  shape={o.shape}  dtype={o.type}')

# Dummy forward pass
dummy = np.zeros((1, 3, 256, 192), dtype=np.float32)
results = sess.run(None, {inp.name: dummy})
print(f'  Forward pass: OK  output shapes={[r.shape for r in results]}')
print(f'  Active provider: {sess.get_providers()[0]}')
"

echo ""
echo "============================================================"
echo "  Setup complete."
echo "  Model: $POSE_MODEL"
echo ""
echo "  Next:"
echo "    conda run -n vjepa2 python experiments/exp007_rtmpose/test_rtmpose.py \\"
echo "        --video IMG_3525.mp4 \\"
echo "        --tracks phase1/output/IMG_3525_tracks_players.json \\"
echo "        --n-frames 100"
echo "============================================================"
