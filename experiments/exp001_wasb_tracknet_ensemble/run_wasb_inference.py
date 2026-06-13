"""
run_wasb_inference.py — Direct WASB-SBDT inference on a badminton video.

Bypasses Hydra/dataset boilerplate entirely. Constructs the config manually,
loads the HRNet model, processes video frames 3-at-a-time, and writes CSV:
    frame_idx, x, y, confidence, visible

Usage:
    conda run -n wasb python run_wasb_inference.py \
        --video ~/vjepa2/prolens/IMG_3525.mp4 \
        --output output/wasb_detections.csv

    # Optional overrides:
    --weights  WASB-SBDT/checkpoints/wasb_badminton_best.pth.tar
    --score-threshold 0.5
    --max-disp 300
"""

import argparse
import csv
import sys
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
import torch
import torch.nn as nn
from omegaconf import OmegaConf

SCRIPT_DIR   = Path(__file__).parent.resolve()
WASB_SRC_DIR = SCRIPT_DIR / "WASB-SBDT" / "src"
DEFAULT_WEIGHTS = SCRIPT_DIR / "WASB-SBDT" / "checkpoints" / "wasb_badminton_best.pth.tar"

# Model input resolution (from wasb.yaml)
INP_W, INP_H = 512, 288
FRAMES_IN    = 3          # stacked consecutive frames
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


# ─── Minimal WASB config ─────────────────────────────────────────────────────

def build_cfg(weights_path: Path, score_threshold: float, max_disp: int) -> OmegaConf:
    cfg_dict = {
        "model": {
            "name": "hrnet",
            "frames_in": FRAMES_IN,
            "frames_out": FRAMES_IN,
            "inp_width":  INP_W,
            "inp_height": INP_H,
            "out_height": INP_H,
            "out_width":  INP_W,
            "rgb_diff":   False,
            "out_scales": [0],
            "MODEL": {
                "EXTRA": {
                    "FINAL_CONV_KERNEL": 1,
                    "PRETRAINED_LAYERS": ["*"],
                    "STEM": {"INPLANES": 64, "STRIDES": [1, 1]},
                    "STAGE1": {"NUM_MODULES": 1, "NUM_BRANCHES": 1, "BLOCK": "BOTTLENECK",
                               "NUM_BLOCKS": [1], "NUM_CHANNELS": [32], "FUSE_METHOD": "SUM"},
                    "STAGE2": {"NUM_MODULES": 1, "NUM_BRANCHES": 2, "BLOCK": "BASIC",
                               "NUM_BLOCKS": [2, 2], "NUM_CHANNELS": [16, 32], "FUSE_METHOD": "SUM"},
                    "STAGE3": {"NUM_MODULES": 1, "NUM_BRANCHES": 3, "BLOCK": "BASIC",
                               "NUM_BLOCKS": [2, 2, 2], "NUM_CHANNELS": [16, 32, 64], "FUSE_METHOD": "SUM"},
                    "STAGE4": {"NUM_MODULES": 1, "NUM_BRANCHES": 4, "BLOCK": "BASIC",
                               "NUM_BLOCKS": [2, 2, 2, 2], "NUM_CHANNELS": [16, 32, 64, 128], "FUSE_METHOD": "SUM"},
                    "DECONV": {"NUM_DECONVS": 0, "KERNEL_SIZE": [], "NUM_BASIC_BLOCKS": 2},
                },
                "INIT_WEIGHTS": False,
            },
        },
        "detector": {
            "name": "tracknetv2",
            "model_path": str(weights_path),
            "step": 3,
            "postprocessor": {
                "name": "tracknetv2",
                "score_threshold": score_threshold,
                "scales": [0],
                "blob_det_method": "concomp",
                "use_hm_weight": True,
            },
        },
        "tracker": {
            "name": "online",
            "max_disp": max_disp,
        },
        "runner": {
            "device": "cuda",
            "gpus": [0],
        },
        "dataloader": {
            "heatmap": {"sigmas": [2.5]},
        },
        "transform": {
            "test": {
                "color_jitter": {"p": 0.0, "brightness": 0.0, "contrast": 0.0,
                                 "saturation": 0.0, "hue": 0.0},
                "horizontal_flip": {"p": 0.0},
                "crop": {"p": 0.0, "max_rescale": 0.125},
            }
        },
    }
    return OmegaConf.create(cfg_dict)


# ─── Image preprocessing ─────────────────────────────────────────────────────

def preprocess_frame(bgr: np.ndarray, inp_w: int, inp_h: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Resize frame via affine warp to (inp_w, inp_h), return:
      - warped BGR uint8 frame
      - affine_mat_inv (2x3) for mapping heatmap coords back to original
    """
    h, w = bgr.shape[:2]
    # Center-crop style affine (matches WASB's get_transform)
    c = np.array([w / 2.0, h / 2.0], dtype=np.float32)
    s = float(max(h, w))

    # Forward transform (original → input)
    src_w = s
    dst_w, dst_h = inp_w, inp_h
    src_dir = np.array([0, src_w * -0.5], dtype=np.float32)
    dst_dir = np.array([0, dst_w * -0.5], dtype=np.float32)

    src = np.zeros((3, 2), dtype=np.float32)
    dst = np.zeros((3, 2), dtype=np.float32)
    src[0] = c
    src[1] = c + src_dir
    dst[0] = np.array([dst_w * 0.5, dst_h * 0.5], dtype=np.float32)
    dst[1] = dst[0] + dst_dir
    # 3rd point
    src[2] = _get_3rd_point(src[0], src[1])
    dst[2] = _get_3rd_point(dst[0], dst[1])

    trans_fwd = cv2.getAffineTransform(src[:3].astype(np.float32),
                                        dst[:3].astype(np.float32))
    trans_inv = cv2.getAffineTransform(dst[:3].astype(np.float32),
                                        src[:3].astype(np.float32))

    warped = cv2.warpAffine(bgr, trans_fwd, (inp_w, inp_h), flags=cv2.INTER_LINEAR)
    return warped, trans_inv


def _get_3rd_point(a, b):
    direct = a - b
    return b + np.array([-direct[1], direct[0]], dtype=np.float32)


def frame_to_tensor(bgr: np.ndarray) -> torch.Tensor:
    """BGR uint8 HxWxC → normalised float CxHxW tensor."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std  = np.array(IMAGENET_STD,  dtype=np.float32).reshape(1, 1, 3)
    rgb  = (rgb - mean) / std
    return torch.from_numpy(rgb.transpose(2, 0, 1))  # CxHxW


def affine_transform_pt(xy: np.ndarray, mat: np.ndarray) -> np.ndarray:
    """Apply 2x3 affine matrix to a 2D point."""
    pt = np.array([xy[0], xy[1], 1.0], dtype=np.float32)
    return mat @ pt  # (2,)


# ─── Postprocessor (mirrors WASB's TracknetV2Postprocessor) ──────────────────

def detect_blob_concomp(hm: np.ndarray, score_threshold: float, use_hm_weight: bool):
    xys, scores = [], []
    if hm.max() > score_threshold:
        _, hm_th = cv2.threshold(hm, score_threshold, 1, cv2.THRESH_BINARY)
        n_labels, labels = cv2.connectedComponents(hm_th.astype(np.uint8))
        for m in range(1, n_labels):
            ys, xs = np.where(labels == m)
            ws = hm[ys, xs]
            if use_hm_weight:
                score = ws.sum()
                x = np.sum(xs * ws) / ws.sum()
                y = np.sum(ys * ws) / ws.sum()
            else:
                score = len(xs)
                x = xs.mean()
                y = ys.mean()
            xys.append(np.array([x, y], dtype=np.float32))
            scores.append(float(score))
    return xys, scores


# ─── Online tracker (mirrors WASB's OnlineTracker) ───────────────────────────

class OnlineTracker:
    def __init__(self, max_disp: int):
        self._max_disp = max_disp
        self._fid = 0
        self._xy_dict: dict[int, np.ndarray] = {}
        self._visi_dict: dict[int, bool] = {}

    def update(self, dets: list[dict]) -> dict:
        # Filter by max_disp from last visible
        if self._fid > 0 and self._visi_dict.get(self._fid - 1):
            last_xy = self._xy_dict[self._fid - 1]
            dets = [d for d in dets if np.linalg.norm(d["xy"] - last_xy) < self._max_disp]

        x, y, visi, score = -np.inf, -np.inf, False, -np.inf
        if dets:
            best = max(dets, key=lambda d: d["score"])
            x, y = best["xy"][0], best["xy"][1]
            visi  = True
            score = best["score"]

        self._xy_dict[self._fid]   = np.array([x, y])
        self._visi_dict[self._fid] = visi
        self._fid += 1
        return {"x": x, "y": y, "visi": visi, "score": score}

    def reset(self):
        self._fid = 0
        self._xy_dict.clear()
        self._visi_dict.clear()


# ─── Model loading ───────────────────────────────────────────────────────────

def load_model(weights_path: Path, cfg) -> nn.Module:
    from models import build_model
    model = build_model(cfg)
    print(f"  Loading weights: {weights_path}  ({weights_path.stat().st_size / 1e6:.1f} MB)")
    ckpt = torch.load(str(weights_path), map_location="cpu")
    state_dict = ckpt.get("model_state_dict", ckpt)
    # Strip DataParallel prefix if present
    state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)
    model = model.cuda()
    model.eval()
    return model


# ─── Main inference loop ─────────────────────────────────────────────────────

@torch.no_grad()
def run_inference(video_path: Path, weights_path: Path, output_csv: Path,
                  score_threshold: float, max_disp: int) -> None:

    # Setup paths
    sys.path.insert(0, str(WASB_SRC_DIR))

    cfg     = build_cfg(weights_path, score_threshold, max_disp)
    model   = load_model(weights_path, cfg)
    tracker = OnlineTracker(max_disp)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"  Video: {video_path.name}  frames={total_frames}  res={orig_w}x{orig_h}")
    print(f"  Model input: {INP_W}x{INP_H}  frames_in={FRAMES_IN}")

    # Read all frames (WASB needs 3-frame windows)
    print("  Reading frames...")
    all_frames = []  # list of (warped_bgr, trans_inv)
    idx = 0
    while True:
        ret, bgr = cap.read()
        if not ret:
            break
        warped, trans_inv = preprocess_frame(bgr, INP_W, INP_H)
        all_frames.append((warped, trans_inv))
        idx += 1
        if idx % 500 == 0:
            print(f"  Read {idx}/{total_frames}...", end="\r")
    cap.release()
    n = len(all_frames)
    print(f"  Read {n} frames.  Running WASB inference...")

    rows = []
    # For frames 0..n-1, use a 3-frame sliding window.
    # Frames 0 and 1 can't form a full window — pad with first frame.
    for fi in range(n):
        f0 = max(fi - 2, 0)
        f1 = max(fi - 1, 0)
        f2 = fi

        frames_bgr  = [all_frames[f0][0], all_frames[f1][0], all_frames[f2][0]]
        trans_inv   = all_frames[f2][1]  # use last frame's inv transform

        # Stack 3 frames → tensor (9, H, W)
        tensors = [frame_to_tensor(f) for f in frames_bgr]
        imgs_t  = torch.cat(tensors, dim=0).unsqueeze(0).cuda()  # (1, 9, H, W)

        # Affine mats tensor — shape (1, 1, 2, 3) as expected by postprocessor
        trans_inv_t = torch.from_numpy(trans_inv).unsqueeze(0).unsqueeze(0)  # (1, 1, 2, 3)
        # Postprocessor wants dict: affine_mats[scale] → (B, frames_out, 2, 3)
        # We have 1 scale (0), frames_out=3 but we only decode last frame
        trans_t = trans_inv_t.expand(1, FRAMES_IN, 2, 3)  # (1, 3, 2, 3)
        affine_mats = {0: trans_t}

        # Model forward
        preds = model(imgs_t)

        # Decode last output frame (index 2 = current frame fi)
        hm_raw = preds[0]    # (1, frames_out, H, W)
        hm = torch.sigmoid(hm_raw[0, -1]).cpu().numpy()  # (H, W) for fi

        # Detect blobs
        xys, scores = detect_blob_concomp(hm, score_threshold, use_hm_weight=True)

        # Map heatmap coords back to original image coords
        dets = []
        for xy, score in zip(xys, scores):
            xy_orig = affine_transform_pt(xy, trans_inv)
            dets.append({"xy": xy_orig, "score": score})

        # Track
        result = tracker.update(dets)

        visible = 1 if result["visi"] else 0
        x = round(float(result["x"]), 2) if visible else -1.0
        y = round(float(result["y"]), 2) if visible else -1.0
        rows.append({
            "frame_idx":  fi,
            "x":          x,
            "y":          y,
            "confidence": round(float(result["score"]) if visible else 0.0, 6),
            "visible":    visible,
        })

        if fi % 300 == 0:
            print(f"  {fi}/{n} frames ({fi/n:.0%})...", end="\r")

    # Write CSV
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["frame_idx", "x", "y", "confidence", "visible"])
        writer.writeheader()
        writer.writerows(rows)

    detected = sum(1 for r in rows if r["visible"])
    print(f"\n  Done. {n} frames | detected={detected} | rate={detected/n:.1%}")
    print(f"  Saved: {output_csv}")


# ─── Entry point ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="WASB-SBDT direct inference on video")
    parser.add_argument("--video",   required=True,  type=Path)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--output",  type=Path,
                        default=SCRIPT_DIR / "output" / "wasb_detections.csv")
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument("--max-disp",        type=int,   default=300)
    args = parser.parse_args()

    if not args.video.exists():
        sys.exit(f"ERROR: video not found: {args.video}")
    if not args.weights.exists():
        sys.exit(f"ERROR: weights not found: {args.weights}  (run setup_wasb.sh)")
    if args.weights.stat().st_size < 1000:
        sys.exit(f"ERROR: weights file appears empty ({args.weights.stat().st_size} bytes). "
                 "Re-run setup_wasb.sh to download real weights.")

    print(f"\n{'='*55}")
    print(f"  WASB-SBDT Direct Inference")
    print(f"{'='*55}")
    run_inference(args.video, args.weights, args.output,
                  args.score_threshold, args.max_disp)


if __name__ == "__main__":
    main()
