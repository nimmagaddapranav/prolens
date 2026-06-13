"""
detector.py — RT-DETR person detector for badminton player detection.

Uses RT-DETR-L from ultralytics (real-time DETR, no NMS needed).
Filters to person class only (COCO class 0).
"""

import numpy as np
from pathlib import Path
from typing import Optional


class RTDETRDetector:
    """
    RT-DETR-L person detector.

    Why RT-DETR over YOLO for this use case:
    - Transformer-based: better at detecting partially occluded players
    - No NMS post-processing: cleaner detections, fewer duplicates
    - RT-DETR-L hits ~60+ FPS on L40S at 640px — plenty for offline analysis
    """

    PERSON_CLASS_ID = 0  # COCO class index for 'person'

    def __init__(
        self,
        model_size: str = "l",
        conf_threshold: float = 0.5,
        img_size: int = 640,
        device: str = "cuda:0",
    ):
        """
        Args:
            model_size: 'l' (recommended) or 'x' for RT-DETR variant
            conf_threshold: minimum confidence for detections
            img_size: inference resolution (640 is the sweet spot)
            device: 'cuda:0' for GPU
        """
        from ultralytics import RTDETR

        model_name = f"rtdetr-{model_size}.pt"
        print(f"[Detector] Loading RT-DETR-{model_size.upper()} ...")
        self.model = RTDETR(model_name)
        self.model.to(device)

        self.conf_threshold = conf_threshold
        self.img_size = img_size
        self.device = device

        # Warm up
        print(f"[Detector] Warming up on {device} @ {img_size}px ...")
        import torch

        dummy = torch.zeros(1, 3, img_size, img_size).to(device)
        self.model.predict(dummy, verbose=False)
        print("[Detector] Ready.")

    def detect(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Run person detection on a single frame.

        Args:
            frame: BGR image (H, W, 3) from cv2

        Returns:
            boxes: (N, 4) float32 array of [x1, y1, x2, y2] in pixel coords
            confidences: (N,) float32 array of confidence scores
        """
        results = self.model.predict(
            frame,
            conf=self.conf_threshold,
            imgsz=self.img_size,
            classes=[self.PERSON_CLASS_ID],
            verbose=False,
        )

        result = results[0]

        if result.boxes is None or len(result.boxes) == 0:
            return np.empty((0, 4), dtype=np.float32), np.empty(
                (0,), dtype=np.float32
            )

        boxes = result.boxes.xyxy.cpu().numpy().astype(np.float32)
        confs = result.boxes.conf.cpu().numpy().astype(np.float32)

        return boxes, confs

    def detect_batch(
        self, frames: list[np.ndarray]
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """
        Batch detection for higher throughput.
        Useful if you want to process multiple frames at once.
        """
        results = self.model.predict(
            frames,
            conf=self.conf_threshold,
            imgsz=self.img_size,
            classes=[self.PERSON_CLASS_ID],
            verbose=False,
        )

        outputs = []
        for result in results:
            if result.boxes is None or len(result.boxes) == 0:
                outputs.append(
                    (
                        np.empty((0, 4), dtype=np.float32),
                        np.empty((0,), dtype=np.float32),
                    )
                )
            else:
                boxes = result.boxes.xyxy.cpu().numpy().astype(np.float32)
                confs = result.boxes.conf.cpu().numpy().astype(np.float32)
                outputs.append((boxes, confs))

        return outputs
