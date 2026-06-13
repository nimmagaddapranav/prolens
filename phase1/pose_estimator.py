"""
pose_estimator.py — RTMPose-l Body8 17-keypoint pose estimator (GPU, ONNX).

Replaces the former MediaPipe implementation. Drop-in for run_tracking.py.

Keypoints (COCO 17):
  0  nose         1  left_eye      2  right_eye
  3  left_ear     4  right_ear     5  left_shoulder
  6  right_shoulder 7 left_elbow  8  right_elbow
  9  left_wrist   10 right_wrist  11 left_hip
  12 right_hip    13 left_knee    14 right_knee
  15 left_ankle   16 right_ankle
"""

from __future__ import annotations

import ctypes
import os
import numpy as np
import cv2
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


def _preload_cuda_libs() -> None:
    """
    Pre-load nvidia CUDA shared libraries so onnxruntime CUDAExecutionProvider
    can find them on AWS EC2 instances (where LD_LIBRARY_PATH is not set).
    """
    import sysconfig
    sp = sysconfig.get_paths()["purelib"]
    nvidia_base = Path(sp) / "nvidia"
    if not nvidia_base.exists():
        return

    lib_dirs = sorted(str(p) for p in nvidia_base.glob("*/lib") if p.is_dir())
    if lib_dirs:
        existing = os.environ.get("LD_LIBRARY_PATH", "")
        os.environ["LD_LIBRARY_PATH"] = ":".join(lib_dirs) + (":" + existing if existing else "")

    _PRELOAD = [
        "libcudart.so.12",
        "libcublasLt.so.12",
        "libcublas.so.12",
        "libcurand.so.10",
        "libcudnn.so.9",
    ]
    for name in _PRELOAD:
        for lib_dir in lib_dirs:
            candidate = Path(lib_dir) / name
            if candidate.exists():
                try:
                    ctypes.CDLL(str(candidate))
                except OSError:
                    pass
                break


# Run before onnxruntime is imported so the CUDA provider loads correctly.
_preload_cuda_libs()

# ─── COCO 17 keypoint indices ─────────────────────────────────────
KP = {
    "nose":            0,
    "left_eye":        1,
    "right_eye":       2,
    "left_ear":        3,
    "right_ear":       4,
    "left_shoulder":   5,
    "right_shoulder":  6,
    "left_elbow":      7,
    "right_elbow":     8,
    "left_wrist":      9,
    "right_wrist":     10,
    "left_hip":        11,
    "right_hip":       12,
    "left_knee":       13,
    "right_knee":      14,
    "left_ankle":      15,
    "right_ankle":     16,
}
KP_NAMES = list(KP.keys())  # index → name

# Skeleton edges for visualization [start_idx, end_idx]
SKELETON = [
    [15, 13], [13, 11], [16, 14], [14, 12],  # legs
    [11, 12],                                  # hips
    [5, 11], [6, 12],                          # torso sides
    [5, 6],                                    # shoulders
    [5, 7], [7, 9],                            # left arm
    [6, 8], [8, 10],                           # right arm
    [1, 2], [0, 1], [0, 2],                   # face
    [1, 3], [2, 4],                            # ears
    [0, 5], [0, 6],                            # neck
]

# Joint angles: (point_a, vertex_b, point_c) → angle at b
JOINT_ANGLE_DEFS = {
    "left_elbow":     ("left_shoulder",  "left_elbow",    "left_wrist"),
    "right_elbow":    ("right_shoulder", "right_elbow",   "right_wrist"),
    "left_shoulder":  ("left_hip",       "left_shoulder", "left_elbow"),
    "right_shoulder": ("right_hip",      "right_shoulder","right_elbow"),
    "left_hip":       ("left_shoulder",  "left_hip",      "left_knee"),
    "right_hip":      ("right_shoulder", "right_hip",     "right_knee"),
    "left_knee":      ("left_hip",       "left_knee",     "left_ankle"),
    "right_knee":     ("right_hip",      "right_knee",    "right_ankle"),
}

# Normalization constants (ImageNet mean/std for ONNX models)
_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
_STD  = np.array([58.395,  57.12,  57.375], dtype=np.float32)

# RTMPose SimCC output grid size
_SIMCC_SPLIT_RATIO = 2.0  # SimCC bins = input_size * split_ratio


@dataclass
class RTMPoseResult:
    """Pose estimation result for one player, one frame."""

    track_id: int
    keypoints: Optional[np.ndarray] = None   # (17, 2) pixel coords in full frame
    scores: Optional[np.ndarray] = None       # (17,)  per-keypoint confidence
    joint_angles: dict = field(default_factory=dict)
    body_angles: dict = field(default_factory=dict)
    confidence: float = 0.0                   # mean keypoint score
    valid: bool = False

    @property
    def landmarks_global(self) -> np.ndarray:
        """(17, 3) array [x, y, score] — compatibility with visualizer."""
        if not self.valid or self.keypoints is None:
            return np.zeros((17, 3), dtype=np.float32)
        return np.column_stack([self.keypoints, self.scores])

    def to_compact_dict(self) -> dict:
        """Compact JSON format — mirrors the old PoseResult.to_compact_dict()."""
        if not self.valid:
            return {"track_id": self.track_id, "valid": False}

        lm_xy = [[round(float(self.keypoints[i, 0]), 1),
                   round(float(self.keypoints[i, 1]), 1)]
                  for i in range(17)]
        lm_vis = [round(float(self.scores[i]), 3) for i in range(17)]

        return {
            "track_id": self.track_id,
            "valid": True,
            "confidence": round(self.confidence, 3),
            "landmarks_xy": lm_xy,
            "landmarks_vis": lm_vis,
            "keypoint_names": KP_NAMES,
            "joint_angles": {k: round(v, 1) for k, v in self.joint_angles.items()},
            "body_angles":  {k: round(v, 1) for k, v in self.body_angles.items()},
        }

    def to_dict(self) -> dict:
        """Full JSON format."""
        if not self.valid:
            return {"track_id": self.track_id, "valid": False}

        landmarks = [
            {
                "name": KP_NAMES[i],
                "x": round(float(self.keypoints[i, 0]), 1),
                "y": round(float(self.keypoints[i, 1]), 1),
                "visibility": round(float(self.scores[i]), 3),
            }
            for i in range(17)
        ]
        return {
            "track_id": self.track_id,
            "valid": True,
            "confidence": round(self.confidence, 3),
            "landmarks": landmarks,
            "joint_angles": {k: round(v, 1) for k, v in self.joint_angles.items()},
            "body_angles":  {k: round(v, 1) for k, v in self.body_angles.items()},
        }


class RTMPoseEstimator:
    """
    RTMPose-l Body8 17-keypoint estimator using ONNX Runtime (GPU).

    Top-down mode: receives player bounding boxes from Phase 1 tracker,
    crops + resizes each to 256×192, runs ONNX inference, decodes SimCC
    output to pixel coordinates.
    """

    INPUT_H = 256
    INPUT_W = 192

    def __init__(self, model_path: str, device: str = "cuda", conf_thresh: float = 0.3):
        """
        Args:
            model_path:  path to rtmpose-l_body8_256x192.onnx
            device:      'cuda' or 'cpu'
            conf_thresh: minimum SimCC logit to include keypoint in angle computation
        """
        import onnxruntime as ort

        self.conf_thresh = conf_thresh

        providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                     if device == "cuda" else ["CPUExecutionProvider"])

        self.sess = ort.InferenceSession(model_path, providers=providers)
        self._input_name = self.sess.get_inputs()[0].name
        self._out_names  = [o.name for o in self.sess.get_outputs()]
        active = self.sess.get_providers()[0]

        print(f"[RTMPose] Loaded {Path(model_path).name}")
        print(f"[RTMPose] Provider: {active}  |  Input: {self.INPUT_H}×{self.INPUT_W}")

    def estimate(self, frame: np.ndarray, players: list) -> list[RTMPoseResult]:
        """
        Run RTMPose on each player bbox.

        Args:
            frame:   full BGR frame (H, W, 3)
            players: list of objects with .bbox [x1,y1,x2,y2] and .track_id

        Returns:
            list of RTMPoseResult, one per player (same order)
        """
        results = []
        h, w = frame.shape[:2]

        for player in players:
            bbox = player.bbox

            # Expand bbox 10% to avoid cropping limbs
            bw = bbox[2] - bbox[0]
            bh = bbox[3] - bbox[1]
            pad = 0.10
            x1 = max(0, int(bbox[0] - bw * pad))
            y1 = max(0, int(bbox[1] - bh * pad))
            x2 = min(w, int(bbox[2] + bw * pad))
            y2 = min(h, int(bbox[3] + bh * pad))

            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                results.append(RTMPoseResult(track_id=player.track_id))
                continue

            inp, scale, pad_top, pad_left = self._preprocess(crop)
            outs = self.sess.run(self._out_names, {self._input_name: inp})
            kpts_crop, scores = self._decode_simcc(outs)
            kpts_frame = self._to_frame_coords(kpts_crop, scale, pad_top, pad_left, x1, y1)

            joint_angles = self._compute_joint_angles(kpts_frame, scores)
            body_angles  = self._compute_body_angles(kpts_frame, scores)
            mean_conf    = float(np.mean(scores))

            results.append(RTMPoseResult(
                track_id=player.track_id,
                keypoints=kpts_frame,
                scores=scores,
                joint_angles=joint_angles,
                body_angles=body_angles,
                confidence=mean_conf,
                valid=True,
            ))

        return results

    def close(self) -> None:
        """No-op — ONNX Runtime sessions are closed by GC. Matches MediaPipe API."""
        pass

    # ─── Preprocessing ────────────────────────────────────────────

    def _preprocess(self, crop: np.ndarray):
        crop_h, crop_w = crop.shape[:2]
        scale  = min(self.INPUT_H / crop_h, self.INPUT_W / crop_w)
        new_h  = int(crop_h * scale)
        new_w  = int(crop_w * scale)

        resized = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        canvas   = np.full((self.INPUT_H, self.INPUT_W, 3), 128, dtype=np.uint8)
        pad_top  = (self.INPUT_H - new_h) // 2
        pad_left = (self.INPUT_W - new_w) // 2
        canvas[pad_top:pad_top + new_h, pad_left:pad_left + new_w] = resized

        img  = canvas.astype(np.float32)
        img  = (img - _MEAN) / _STD
        blob = img.transpose(2, 0, 1)[np.newaxis]
        return blob, scale, pad_top, pad_left

    # ─── SimCC Decoding ───────────────────────────────────────────

    def _decode_simcc(self, outs):
        simcc_x = outs[0][0]  # (17, W_bins=384)
        simcc_y = outs[1][0]  # (17, H_bins=512)

        x_idx   = np.argmax(simcc_x, axis=1).astype(np.float32)
        y_idx   = np.argmax(simcc_y, axis=1).astype(np.float32)
        x_score = simcc_x.max(axis=1)
        y_score = simcc_y.max(axis=1)
        scores  = (x_score + y_score) / 2.0

        x_px = x_idx / _SIMCC_SPLIT_RATIO
        y_px = y_idx / _SIMCC_SPLIT_RATIO

        keypoints = np.stack([x_px, y_px], axis=1)
        return keypoints, scores

    # ─── Coordinate mapping ───────────────────────────────────────

    @staticmethod
    def _to_frame_coords(kpts, scale, pad_top, pad_left, x1, y1):
        out = kpts.copy()
        out[:, 0] = (out[:, 0] - pad_left) / scale + x1
        out[:, 1] = (out[:, 1] - pad_top)  / scale + y1
        return out

    # ─── Angle computation ────────────────────────────────────────

    def _compute_joint_angles(self, kpts: np.ndarray, scores: np.ndarray) -> dict:
        angles = {}
        for name, (a_name, b_name, c_name) in JOINT_ANGLE_DEFS.items():
            a_i, b_i, c_i = KP[a_name], KP[b_name], KP[c_name]
            if min(scores[a_i], scores[b_i], scores[c_i]) < self.conf_thresh:
                continue
            angles[name] = self._angle_at(kpts[a_i], kpts[b_i], kpts[c_i])
        return angles

    def _compute_body_angles(self, kpts: np.ndarray, scores: np.ndarray) -> dict:
        angles = {}

        ls  = kpts[KP["left_shoulder"]]
        rs  = kpts[KP["right_shoulder"]]
        lh  = kpts[KP["left_hip"]]
        rh  = kpts[KP["right_hip"]]
        le  = kpts[KP["left_elbow"]]
        re  = kpts[KP["right_elbow"]]
        lk  = kpts[KP["left_knee"]]
        rk  = kpts[KP["right_knee"]]
        nos = kpts[KP["nose"]]

        mid_shoulder = (ls + rs) / 2
        mid_hip      = (lh + rh) / 2

        torso_kps = ["left_shoulder", "right_shoulder", "left_hip", "right_hip"]
        torso_vis = min(scores[KP[k]] for k in torso_kps)

        if torso_vis >= self.conf_thresh:
            angles["torso_lean"] = self._signed_angle_to_vertical(mid_shoulder, mid_hip)

            knee_vis = min(scores[KP["left_knee"]], scores[KP["right_knee"]])
            if knee_vis >= self.conf_thresh:
                mid_knee = (lk + rk) / 2
                angles["trunk_flexion"] = self._angle_at(mid_shoulder, mid_hip, mid_knee)

        for side, (sho, elb, hip) in [
            ("left",  (ls, le, lh)),
            ("right", (rs, re, rh)),
        ]:
            sho_k = f"{side}_shoulder"
            elb_k = f"{side}_elbow"
            hip_k = f"{side}_hip"
            if min(scores[KP[sho_k]], scores[KP[elb_k]], scores[KP[hip_k]]) >= self.conf_thresh:
                angles[f"{side}_arm_elevation"] = self._angle_at(hip, sho, elb)

        if min(scores[KP["nose"]], torso_vis) >= self.conf_thresh:
            angles["head_tilt"] = self._signed_angle_to_vertical(mid_shoulder, nos)

        knee_vis = min(scores[KP["left_knee"]], scores[KP["right_knee"]])
        if knee_vis >= self.conf_thresh and torso_vis >= self.conf_thresh:
            angles["leg_spread"] = self._angle_at(lk, mid_hip, rk)

        if min(scores[KP["left_shoulder"]], scores[KP["right_shoulder"]]) >= self.conf_thresh:
            shoulder_vec = rs - ls
            cos_a = shoulder_vec[0] / (np.linalg.norm(shoulder_vec) + 1e-8)
            angles["shoulder_tilt"] = float(np.degrees(np.arccos(np.clip(cos_a, -1, 1))))

        return angles

    @staticmethod
    def _angle_at(a, b, c) -> float:
        ba = a - b
        bc = c - b
        cos_a = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
        return float(np.degrees(np.arccos(np.clip(cos_a, -1, 1))))

    @staticmethod
    def _signed_angle_to_vertical(a, b) -> float:
        vec = b - a
        cos_a = vec[1] / (np.linalg.norm(vec) + 1e-8)
        angle = np.degrees(np.arccos(np.clip(cos_a, -1, 1)))
        return float(-angle if vec[0] < 0 else angle)

    @staticmethod
    def draw_skeleton(
        frame: np.ndarray,
        result: "RTMPoseResult",
        color_kpt=(0, 255, 0),
        color_skel=(255, 170, 0),
        kpt_radius: int = 5,
        skel_thickness: int = 2,
        conf_thresh: float = 0.3,
    ) -> np.ndarray:
        """Draw 17-keypoint skeleton on frame (in-place)."""
        if not result.valid:
            return frame
        kpts   = result.keypoints
        scores = result.scores
        for a, b in SKELETON:
            if scores[a] >= conf_thresh and scores[b] >= conf_thresh:
                pt1 = (int(kpts[a, 0]), int(kpts[a, 1]))
                pt2 = (int(kpts[b, 0]), int(kpts[b, 1]))
                cv2.line(frame, pt1, pt2, color_skel, skel_thickness)
        for i in range(17):
            if scores[i] >= conf_thresh:
                cv2.circle(frame, (int(kpts[i, 0]), int(kpts[i, 1])), kpt_radius, color_kpt, -1)
        return frame


# ─── Backward-compatibility aliases ───────────────────────────────
# visualizer.py and dashboard_visualizer.py import LM and JOINT_ANGLES.
# run_tracking.py uses PoseEstimator(...).
LM            = KP                # name → COCO 17 index (was MediaPipe 33)
JOINT_ANGLES  = JOINT_ANGLE_DEFS  # same (a, vertex, c) 3-tuple structure
PoseEstimator = RTMPoseEstimator  # class alias
