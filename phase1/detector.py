"""
detector.py — RT-DETR person detector for badminton player detection.

Uses RT-DETR-X (largest variant) for maximum accuracy on far-side players.
Filters to person class only (COCO class 0).

TensorRT engine (FP16) is used when available — 4× faster than FP32 PyTorch.
Export once with:
    from ultralytics import RTDETR
    RTDETR('rtdetr-x.pt').export(format='engine', half=True, imgsz=640, device=0)
"""

import numpy as np
from pathlib import Path

# Directory containing this file — engine lives alongside the .pt weights
_MODEL_DIR = Path(__file__).parent


class RTDETRDetector:
    """
    RT-DETR-X person detector.

    Loads TensorRT FP16 engine if available (rtdetr-x.engine), falls back
    to FP32 PyTorch weights (rtdetr-x.pt).
    Benchmark on L40S @ 640px: FP32=32ms/frame, TRT FP16=7.6ms/frame (4.2×).
    """

    PERSON_CLASS_ID = 0  # COCO class index for 'person'

    def __init__(
        self,
        model_size: str = "x",
        conf_threshold: float = 0.5,
        img_size: int = 640,
        device: str = "cuda:0",
    ):
        from ultralytics import RTDETR

        engine_path = _MODEL_DIR / f"rtdetr-{model_size}.engine"
        pt_path     = _MODEL_DIR / f"rtdetr-{model_size}.pt"

        if engine_path.exists():
            model_path = str(engine_path)
            print(f"[Detector] Loading RT-DETR-{model_size.upper()} TensorRT FP16 engine ...")
        else:
            model_path = f"rtdetr-{model_size}.pt"
            print(f"[Detector] Loading RT-DETR-{model_size.upper()} FP32 (no engine found at {engine_path}) ...")

        self.model = RTDETR(model_path)
        if not engine_path.exists():
            self.model.to(device)

        self.conf_threshold = conf_threshold
        self.img_size = img_size
        self.device = device

        # Warm up
        print(f"[Detector] Warming up ...")
        import torch
        dummy = torch.zeros(1, 3, img_size, img_size).to(device)
        self.model.predict(dummy, verbose=False)
        print("[Detector] Ready.")

    def detect(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Run person detection on a single frame.

        Returns:
            boxes: (N, 4) [x1, y1, x2, y2]
            confidences: (N,) scores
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
            return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)

        boxes = result.boxes.xyxy.cpu().numpy().astype(np.float32)
        confs = result.boxes.conf.cpu().numpy().astype(np.float32)
        return boxes, confs
