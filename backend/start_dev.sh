#!/bin/bash
# ProLens Backend — Dev Mode
# Run: bash start_dev.sh

set -e

echo "🏸 ProLens.ai — Dev Mode"
echo "━━━━━━━━━━━━━━━━━━━━━━━━"

# Create required directories
mkdir -p /home/ubuntu/vjepa2/prolens/{uploads,results,models}

# Check conda env
if [[ "$CONDA_DEFAULT_ENV" != "vjepa2" ]]; then
    echo "⚠️  Activating vjepa2 conda env..."
    eval "$(conda shell.bash hook)"
    conda activate vjepa2
fi

# Install deps if needed
pip show fastapi > /dev/null 2>&1 || pip install -r requirements.txt

echo ""
echo "Starting FastAPI on port 8000..."
echo "Health check: http://$(curl -s http://169.254.169.254/latest/meta-data/public-ipv4 2>/dev/null || echo 'your-ip'):8000/api/health"
echo "Press Ctrl+C to stop"
echo ""

uvicorn main:app --host 0.0.0.0 --port 8000 --reload
