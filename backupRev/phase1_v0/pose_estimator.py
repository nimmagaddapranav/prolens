"""
pose_estimator.py — MediaPipe pose estimation + joint/body angle computation.

For each tracked player crop, extracts 33 landmarks and computes:
- 14 joint angles (both sides: shoulder, elbow, wrist, hip, knee, ankle, plus neck)
- Body angles (torso lean, trunk flexion, arm elevation)
- Raw landmarks in both crop-local and frame-global coordinates

All angles in degrees. Designed to feed into:
- Motion energy (angular velocity between frames)
- Rally segmentation (pose change magnitude)
- Shot classification (arm/racket angle at impact)
- Coaching feedback (form analysis)
"""

import cv2
import numpy as np
import mediapipe as mp
from dataclasses import dataclass, field
from typing import Optional


# ─── MediaPipe landmark indices ───────────────────────────────────
# Reference: https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker
LM = {
    "nose": 0,
    "left_eye_inner": 1,
    "left_eye": 2,
    "left_eye_outer": 3,
    "right_eye_inner": 4,
    "right_eye": 5,
    "right_eye_outer": 6,
    "left_ear": 7,
    "right_ear": 8,
    "mouth_left": 9,
    "mouth_right": 10,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_pinky": 17,
    "right_pinky": 18,
    "left_index": 19,
    "right_index": 20,
    "left_thumb": 21,
    "right_thumb": 22,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
    "left_heel": 29,
    "right_heel": 30,
    "left_foot_index": 31,
    "right_foot_index": 32,
}

# ─── Joint angle definitions ──────────────────────────────────────
# Each entry: (landmark_a, landmark_b_vertex, landmark_c)
# Angle is measured at landmark_b (the vertex)
JOINT_ANGLES = {
    # Arms
    "left_elbow": ("left_shoulder", "left_elbow", "left_wrist"),
    "right_elbow": ("right_shoulder", "right_elbow", "right_wrist"),
    "left_shoulder": ("left_hip", "left_shoulder", "left_elbow"),
    "right_shoulder": ("right_hip", "right_shoulder", "right_elbow"),
    "left_wrist": ("left_elbow", "left_wrist", "left_index"),
    "right_wrist": ("right_elbow", "right_wrist", "right_index"),
    # Legs
    "left_hip": ("left_shoulder", "left_hip", "left_knee"),
    "right_hip": ("right_shoulder", "right_hip", "right_knee"),
    "left_knee": ("left_hip", "left_knee", "left_ankle"),
    "right_knee": ("right_hip", "right_knee", "right_ankle"),
    "left_ankle": ("left_knee", "left_ankle", "left_foot_index"),
    "right_ankle": ("right_knee", "right_ankle", "right_foot_index"),
}


@dataclass
class PoseResult:
    """Pose estimation result for a single player in a single frame."""

    track_id: int
    landmarks_local: Optional[np.ndarray] = None   # (33, 3) in crop coords [x, y, visibility]
    landmarks_global: Optional[np.ndarray] = None   # (33, 3) in full frame coords
    joint_angles: dict = field(default_factory=dict)  # name → degrees
    body_angles: dict = field(default_factory=dict)   # name → degrees
    confidence: float = 0.0                           # pose detection confidence
    valid: bool = False                               # whether pose was detected

    def to_dict(self) -> dict:
        """Serialize for JSON output."""
        if not self.valid:
            return {"track_id": self.track_id, "valid": False}

        return {
            "track_id": self.track_id,
            "valid": True,
            "confidence": round(self.confidence, 3),
            "landmarks": [
                {
                    "name": name,
                    "x": round(float(self.landmarks_global[idx, 0]), 1),
                    "y": round(float(self.landmarks_global[idx, 1]), 1),
                    "visibility": round(float(self.landmarks_global[idx, 2]), 3),
                }
                for name, idx in LM.items()
            ],
            "joint_angles": {
                k: round(v, 1) for k, v in self.joint_angles.items()
            },
            "body_angles": {
                k: round(v, 1) for k, v in self.body_angles.items()
            },
        }

    def to_compact_dict(self) -> dict:
        """Compact serialization — landmarks as flat list, no names."""
        if not self.valid:
            return {"track_id": self.track_id, "valid": False}

        return {
            "track_id": self.track_id,
            "valid": True,
            "confidence": round(self.confidence, 3),
            "landmarks_xy": [
                [round(float(self.landmarks_global[i, 0]), 1),
                 round(float(self.landmarks_global[i, 1]), 1)]
                for i in range(33)
            ],
            "landmarks_vis": [
                round(float(self.landmarks_global[i, 2]), 3)
                for i in range(33)
            ],
            "joint_angles": {
                k: round(v, 1) for k, v in self.joint_angles.items()
            },
            "body_angles": {
                k: round(v, 1) for k, v in self.body_angles.items()
            },
        }


class PoseEstimator:
    """
    MediaPipe Pose estimator for badminton player analysis.

    Processes cropped player images from bounding boxes and returns
    full skeleton with computed joint and body angles.
    """

    def __init__(
        self,
        model_complexity: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        static_image_mode: bool = True,
        pad_ratio: float = 0.15,
    ):
        """
        Args:
            model_complexity: 0 (lite), 1 (full), 2 (heavy). 1 is best tradeoff.
            min_detection_confidence: minimum confidence to accept a pose
            min_tracking_confidence: for video mode (we use static mode per crop)
            static_image_mode: True since we process independent crops
            pad_ratio: padding around bounding box before cropping (avoids cut limbs)
        """
        self.pad_ratio = pad_ratio

        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=static_image_mode,
            model_complexity=model_complexity,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            enable_segmentation=False,
        )
        print(
            f"[Pose] MediaPipe Pose initialized "
            f"(complexity={model_complexity}, "
            f"det_conf={min_detection_confidence})"
        )

    def estimate(
        self,
        frame: np.ndarray,
        players: list,
    ) -> list[PoseResult]:
        """
        Run pose estimation on each tracked player.

        Args:
            frame: full BGR frame
            players: list of PlayerTrack objects from tracker

        Returns:
            list of PoseResult, one per player
        """
        results = []
        h, w = frame.shape[:2]

        for player in players:
            bbox = player.bbox  # [x1, y1, x2, y2]

            # Pad the bounding box to avoid cutting off limbs
            bw = bbox[2] - bbox[0]
            bh = bbox[3] - bbox[1]
            pad_x = bw * self.pad_ratio
            pad_y = bh * self.pad_ratio

            x1 = max(0, int(bbox[0] - pad_x))
            y1 = max(0, int(bbox[1] - pad_y))
            x2 = min(w, int(bbox[2] + pad_x))
            y2 = min(h, int(bbox[3] + pad_y))

            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                results.append(PoseResult(track_id=player.track_id))
                continue

            # MediaPipe expects RGB
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            mp_result = self.pose.process(crop_rgb)

            if not mp_result.pose_landmarks:
                results.append(PoseResult(track_id=player.track_id))
                continue

            # Extract landmarks
            landmarks = mp_result.pose_landmarks.landmark
            crop_h, crop_w = crop.shape[:2]

            # Local coordinates (in crop space, pixel units)
            lm_local = np.array(
                [[lm.x * crop_w, lm.y * crop_h, lm.visibility] for lm in landmarks],
                dtype=np.float32,
            )

            # Global coordinates (in full frame space)
            lm_global = lm_local.copy()
            lm_global[:, 0] += x1  # shift x to frame coords
            lm_global[:, 1] += y1  # shift y to frame coords

            # Compute angles
            joint_angles = self._compute_joint_angles(lm_global)
            body_angles = self._compute_body_angles(lm_global)

            # Average visibility as confidence proxy
            avg_vis = np.mean(lm_global[:, 2])

            results.append(
                PoseResult(
                    track_id=player.track_id,
                    landmarks_local=lm_local,
                    landmarks_global=lm_global,
                    joint_angles=joint_angles,
                    body_angles=body_angles,
                    confidence=float(avg_vis),
                    valid=True,
                )
            )

        return results

    @staticmethod
    def _angle_between(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        """
        Compute the angle at vertex b, formed by rays ba and bc.

        Args:
            a, b, c: 2D points (x, y)

        Returns:
            Angle in degrees [0, 180]
        """
        ba = a - b
        bc = c - b

        cos_angle = np.dot(ba, bc) / (
            np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8
        )
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        return float(np.degrees(np.arccos(cos_angle)))

    @staticmethod
    def _signed_angle_to_vertical(a: np.ndarray, b: np.ndarray) -> float:
        """
        Compute the signed angle of vector (a→b) relative to vertical (downward).
        Positive = leaning right, Negative = leaning left.

        Useful for torso lean angle.
        """
        vec = b - a
        # Vertical reference (pointing down in image coords)
        vertical = np.array([0, 1])
        cos_a = np.dot(vec, vertical) / (np.linalg.norm(vec) + 1e-8)
        cos_a = np.clip(cos_a, -1.0, 1.0)
        angle = np.degrees(np.arccos(cos_a))
        # Sign: positive if leaning right (vec[0] > 0)
        if vec[0] < 0:
            angle = -angle
        return float(angle)

    def _compute_joint_angles(self, lm: np.ndarray) -> dict:
        """Compute all defined joint angles from landmarks."""
        angles = {}
        for name, (a_name, b_name, c_name) in JOINT_ANGLES.items():
            a_idx = LM[a_name]
            b_idx = LM[b_name]
            c_idx = LM[c_name]

            # Check visibility — skip if any point is poorly visible
            min_vis = min(lm[a_idx, 2], lm[b_idx, 2], lm[c_idx, 2])
            if min_vis < 0.3:
                continue

            a = lm[a_idx, :2]
            b = lm[b_idx, :2]
            c = lm[c_idx, :2]

            angles[name] = self._angle_between(a, b, c)

        return angles

    def _compute_body_angles(self, lm: np.ndarray) -> dict:
        """
        Compute higher-level body angles useful for badminton analysis.

        Returns:
            torso_lean: lateral lean angle (0 = upright, +ve = right, -ve = left)
            trunk_flexion: forward/backward bend at hips
            left_arm_elevation: angle of left arm relative to torso
            right_arm_elevation: angle of right arm relative to torso
            head_tilt: head position relative to shoulders
            leg_spread: angle between the two legs (wider = deeper lunge)
        """
        angles = {}

        ls = lm[LM["left_shoulder"], :2]
        rs = lm[LM["right_shoulder"], :2]
        lh = lm[LM["left_hip"], :2]
        rh = lm[LM["right_hip"], :2]
        le = lm[LM["left_elbow"], :2]
        re = lm[LM["right_elbow"], :2]
        lk = lm[LM["left_knee"], :2]
        rk = lm[LM["right_knee"], :2]
        nose = lm[LM["nose"], :2]

        # Midpoints
        mid_shoulder = (ls + rs) / 2
        mid_hip = (lh + rh) / 2

        # Visibility checks
        torso_vis = min(
            lm[LM["left_shoulder"], 2], lm[LM["right_shoulder"], 2],
            lm[LM["left_hip"], 2], lm[LM["right_hip"], 2],
        )

        if torso_vis > 0.3:
            # Torso lean: angle of shoulder-midpoint → hip-midpoint vs vertical
            angles["torso_lean"] = self._signed_angle_to_vertical(
                mid_shoulder, mid_hip
            )

            # Trunk flexion: angle at hip midpoint
            # (mid_shoulder — mid_hip — mid_knee)
            mid_knee = (lk + rk) / 2
            knee_vis = min(lm[LM["left_knee"], 2], lm[LM["right_knee"], 2])
            if knee_vis > 0.3:
                angles["trunk_flexion"] = self._angle_between(
                    mid_shoulder, mid_hip, mid_knee
                )

        # Arm elevation: angle of (hip → shoulder → elbow) on each side
        if min(lm[LM["left_shoulder"], 2], lm[LM["left_elbow"], 2], lm[LM["left_hip"], 2]) > 0.3:
            angles["left_arm_elevation"] = self._angle_between(lh, ls, le)

        if min(lm[LM["right_shoulder"], 2], lm[LM["right_elbow"], 2], lm[LM["right_hip"], 2]) > 0.3:
            angles["right_arm_elevation"] = self._angle_between(rh, rs, re)

        # Head tilt: angle of midpoint-shoulder → nose vs vertical
        if min(lm[LM["nose"], 2], torso_vis) > 0.3:
            angles["head_tilt"] = self._signed_angle_to_vertical(
                mid_shoulder, nose
            )

        # Leg spread: angle at hip midpoint between knees
        knee_vis = min(lm[LM["left_knee"], 2], lm[LM["right_knee"], 2])
        if knee_vis > 0.3 and torso_vis > 0.3:
            angles["leg_spread"] = self._angle_between(lk, mid_hip, rk)

        # Shoulder line angle: tilt of the shoulder line from horizontal
        # 0 = perfectly level, positive = right shoulder higher
        if min(lm[LM["left_shoulder"], 2], lm[LM["right_shoulder"], 2]) > 0.3:
            shoulder_vec = rs - ls
            horizontal = np.array([1, 0])
            cos_a = np.dot(shoulder_vec, horizontal) / (
                np.linalg.norm(shoulder_vec) + 1e-8
            )
            angles["shoulder_tilt"] = float(
                np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0)))
            )

        return angles

    def close(self):
        """Release MediaPipe resources."""
        self.pose.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
