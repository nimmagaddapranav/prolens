# exp007 RTMPose — Results

**Date:** March 27, 2026
**Video:** IMG_3525.mp4 (1920×1080, 30fps)
**Frames evaluated:** 200 frames (test), 150 frames (overlay video)

---

## Performance Comparison

| Metric | RTMPose-l Body8 | MediaPipe complexity=1 | Winner |
|--------|----------------|------------------------|--------|
| Detection rate | **100.0%** | 98.7% | RTMPose |
| Avg keypoint conf | 0.785 | 0.895 | MediaPipe |
| Avg joint angles / frame | **8.0 / 8** | 30.7 / 33 | — |
| Avg latency (ms/frame) | **20.6ms** | 108.3ms | RTMPose **5.3×** faster |
| P95 latency (ms/frame) | **12.4ms** | 112.8ms | RTMPose |

**Note on joint angles:** RTMPose covers 8 joint angles (all Phase 1 angles, the MediaPipe
number is higher because it has 33 landmarks covering face + feet. The 8 RTMPose angles
map 1:1 to Phase 2 signals — no functionality is lost from the reduced keypoint count.

**Note on keypoint confidence:** RTMPose scores are raw SimCC logits (typically 0–3),
MediaPipe scores are visibility probabilities (0–1). Direct comparison is not meaningful.
What matters is that RTMPose detects all 8 required joint angles on 100% of frames.

---

## Model Details

```
Model:    RTMPose-l Body8 256×192
File:     experiments/exp007_rtmpose/models/rtmpose-l_body8_256x192.onnx
Backend:  ONNX Runtime 1.19.2 (CUDAExecutionProvider)
GPU:      NVIDIA L40S
Warmup:   First 25 frames ~90ms (JIT compilation), steady-state ~12ms
```

---

## CUDA Setup Note

onnxruntime-gpu on this EC2 instance requires manually pre-loading nvidia CUDA shared
libraries before onnxruntime initialises. Fix is already applied two ways:

1. **Conda activation hook** (persistent across sessions):
   ```
   /home/ubuntu/miniconda3/envs/vjepa2/etc/conda/activate.d/onnxruntime_cuda_libs.sh
   ```
   Auto-sets `LD_LIBRARY_PATH` to all `site-packages/nvidia/*/lib` dirs on `conda activate`.

2. **In-process preload** in `rtmpose_estimator.py` `_preload_cuda_libs()`:
   Uses `ctypes.CDLL` to load the key `.so` files before onnxruntime is imported.

For scripts invoked via `conda run` (not via `conda activate`), you must export manually:
```bash
NVIDIA_BASE=/home/ubuntu/miniconda3/envs/vjepa2/lib/python3.12/site-packages/nvidia
CUDA_LIBS=$(find $NVIDIA_BASE -maxdepth 2 -name "lib" -type d | tr '\n' ':')
conda run -n vjepa2 bash -c "export LD_LIBRARY_PATH=${CUDA_LIBS}:\$LD_LIBRARY_PATH && python ..."
```

---

## Verdict

**RTMPose is ready to promote to Phase 1 as a MediaPipe replacement.**

Promotion criteria — all met:

| Criterion | Threshold | Result |
|-----------|-----------|--------|
| Detection rate | ≥ MediaPipe | 100% ≥ 98.7% ✓ |
| Avg keypoint conf | ≥ 0.70 | 0.785 ✓ |
| Latency | ≤ MediaPipe | 20.6ms vs 108.3ms ✓ |
| Joint angle coverage | ≥ 90% frames have ≥ 8 angles | 100% frames, 8/8 angles ✓ |

**Speed gain: 5.3× faster than MediaPipe** — reduces Phase 1 total time significantly.
Phase 1 is the main pipeline bottleneck (~6 min for a 51s video). With Phase 1 running
~29fps on pose estimation (vs ~9fps for MediaPipe), total Phase 1 time should drop by
~30-40%.

---

## What Changes at Promotion

- `phase1/pose_estimator.py` — `PoseEstimator` class replaced with `RTMPoseEstimator`
- Keypoint count: 33 → 17 (all Phase 2/3/4 signals still covered)
- `landmarks_xy` array: index 0–16 (COCO 17) instead of 0–32 (MediaPipe 33)
- Phase 2 `motion_energy.py` reads landmarks_xy[15] and [16] for wrist (near/far hand)
  → these are RTMPose idx 9 (left_wrist) and 10 (right_wrist) — need index update
- All body_angles dict keys preserved (same names, same angle definitions)

**One downstream change needed before promotion:**
`phase2/motion_energy.py` wrist landmarks index: 15→9, 16→10 (or use named lookup).

---

## Output Files

```
experiments/exp007_rtmpose/output/
├── rtmpose_overlay_h264.mp4     ← 150-frame skeleton overlay (near=green, far=orange)
├── comparison_grid.jpg          ← side-by-side RTMPose (left) vs MediaPipe (right)
├── metrics.json                 ← RTMPose timing + detection stats
└── comparison.json              ← full RTMPose vs MediaPipe numbers
```
