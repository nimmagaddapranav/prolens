"""
shuttle_tracker.py — RT-DETR + ByteTrack shuttle tracking for Phase 1.

Runs alongside player detection but with different parameters:
  - COCO class 32 (sports ball) instead of class 0 (person)
  - Lower confidence threshold (shuttle is harder to detect)
  - Smaller blob size expectations
  - Court airspace filtering (reject adjacent court shuttles)

Outputs shuttle tracks with persistent IDs that the user can select
via the PlayerSelector UI.
"""

import cv2
import numpy as np
from typing import Optional
from dataclasses import dataclass


@dataclass
class ShuttleTrack:
    """A tracked shuttle detection in a single frame."""
    track_id: int
    bbox: np.ndarray          # [x1, y1, x2, y2]
    center: np.ndarray        # [cx, cy]
    confidence: float
    area: float               # bbox area (small = more likely shuttle)


class ShuttleTracker:
    """
    RT-DETR sports ball detector + ByteTrack for shuttle tracking.

    Uses the same RT-DETR model as player detection but filters for
    COCO class 32 (sports ball). ByteTrack gives persistent IDs.

    The user then picks which track ID is the actual shuttle.
    """

    SPORTS_BALL_CLASS = 32  # COCO class for "sports ball"

    def __init__(
        self,
        court_geometry,
        model_size: str = "l",
        conf_threshold: float = 0.15,  # lower than players — shuttle is harder
        img_size: int = 640,
        device: str = "cuda:0",
        # ByteTrack params tuned for small fast objects
        track_high_thresh: float = 0.15,
        track_low_thresh: float = 0.05,
        match_thresh: float = 0.7,
        track_buffer: int = 90,  # 3 sec at 30fps — shuttle can disappear longer
        frame_rate: int = 30,
    ):
        from ultralytics import RTDETR
        from argparse import Namespace
        from ultralytics.trackers.byte_tracker import BYTETracker

        self.court = court_geometry
        self.conf_threshold = conf_threshold
        self.img_size = img_size
        self.device = device

        # Reuse the RT-DETR model (don't load a second copy)
        # This will be set externally via set_model()
        self.model = None
        self._own_model = False

        # ByteTrack for shuttle
        args = Namespace(
            track_high_thresh=track_high_thresh,
            track_low_thresh=track_low_thresh,
            new_track_thresh=track_high_thresh,
            match_thresh=match_thresh,
            track_buffer=track_buffer,
            fuse_score=True,
            mot20=False,
        )
        self.tracker = BYTETracker(args, frame_rate=frame_rate)

        # Build airspace polygon for court filtering
        self.airspace_polygon = self._build_airspace_polygon()

        print(f"[ShuttleTracker] Initialized (conf≥{conf_threshold}, "
              f"class={self.SPORTS_BALL_CLASS} 'sports_ball')")

    def set_model(self, model):
        """Share RT-DETR model with player detector (avoid loading twice)."""
        self.model = model
        print(f"[ShuttleTracker] Sharing RT-DETR model with player detector")

    def load_own_model(self, model_size: str = "l"):
        """Load a separate RT-DETR model if not sharing."""
        from ultralytics import RTDETR

        print(f"[ShuttleTracker] Loading own RT-DETR-{model_size.upper()}...")
        self.model = RTDETR(f"rtdetr-{model_size}.pt")
        self.model.to(self.device)
        self._own_model = True

    def _build_airspace_polygon(self) -> np.ndarray:
        """
        Build expanded court polygon for shuttle airspace filtering.
        Shuttle can be above the court (lower y in frame), so we
        expand the court polygon upward.
        """
        court_poly = self.court.court_polygon.copy()

        # Find bounds
        ys = court_poly[:, 1]
        top_y = np.min(ys)
        bottom_y = np.max(ys)
        court_h = bottom_y - top_y

        # Expand upward by 50% of court height (shuttle flies high)
        expanded = court_poly.copy()
        for i in range(len(expanded)):
            top_ratio = 1.0 - (expanded[i, 1] - top_y) / max(court_h, 1)
            expansion = 0.5 * court_h * max(top_ratio, 0.3)
            expanded[i, 1] -= expansion

        # Also expand horizontally 15%
        centroid = expanded.mean(axis=0)
        expanded = centroid + 1.15 * (expanded - centroid)

        return expanded.astype(np.float32)

    def _point_in_polygon(self, point: np.ndarray, polygon: np.ndarray) -> bool:
        x, y = point
        n = len(polygon)
        inside = False
        j = n - 1
        for i in range(n):
            xi, yi = polygon[i]
            xj, yj = polygon[j]
            if ((yi > y) != (yj > y)) and (
                x < (xj - xi) * (y - yi) / (yj - yi) + xi
            ):
                inside = not inside
            j = i
        return inside

    def _is_in_airspace(self, center: np.ndarray) -> bool:
        """Check if shuttle center is within court airspace."""
        return self._point_in_polygon(center, self.airspace_polygon)

    def detect_and_track(
        self, frame: np.ndarray,
    ) -> list[ShuttleTrack]:
        """
        Detect sports balls and track them.

        Args:
            frame: BGR image

        Returns:
            List of ShuttleTrack objects with persistent IDs
        """
        if self.model is None:
            raise RuntimeError("Call set_model() or load_own_model() first")

        h, w = frame.shape[:2]

        # Detect sports ball class
        results = self.model.predict(
            frame,
            conf=self.conf_threshold,
            imgsz=self.img_size,
            classes=[self.SPORTS_BALL_CLASS],
            verbose=False,
        )

        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            # Still update tracker with empty detections
            from ultralytics.engine.results import Boxes as UBoxes
            empty = UBoxes(boxes=np.empty((0, 6)), orig_shape=(h, w))
            self.tracker.update(empty)
            return []

        boxes = result.boxes.xyxy.cpu().numpy().astype(np.float32)
        confs = result.boxes.conf.cpu().numpy().astype(np.float32)

        # Court airspace filter
        centers = np.column_stack([
            (boxes[:, 0] + boxes[:, 2]) / 2,
            (boxes[:, 1] + boxes[:, 3]) / 2,
        ])

        mask = np.array([
            self._is_in_airspace(c) for c in centers
        ], dtype=bool)

        boxes = boxes[mask]
        confs = confs[mask]

        if len(boxes) == 0:
            from ultralytics.engine.results import Boxes as UBoxes
            empty = UBoxes(boxes=np.empty((0, 6)), orig_shape=(h, w))
            self.tracker.update(empty)
            return []

        # ByteTrack
        from ultralytics.engine.results import Boxes as UBoxes

        det_array = np.zeros((len(boxes), 6), dtype=np.float32)
        det_array[:, :4] = boxes
        det_array[:, 4] = confs
        det_array[:, 5] = self.SPORTS_BALL_CLASS

        uboxes = UBoxes(boxes=det_array, orig_shape=(h, w))
        tracked = self.tracker.update(uboxes)

        # Build results
        shuttles = []
        if len(tracked) == 0:
            return []

        for row in tracked:
            x1, y1, x2, y2 = row[0], row[1], row[2], row[3]
            tid = int(row[4])
            conf = float(row[5])

            bbox = np.array([x1, y1, x2, y2], dtype=np.float32)
            center = np.array([(x1 + x2) / 2, (y1 + y2) / 2], dtype=np.float32)
            area = (x2 - x1) * (y2 - y1)

            shuttles.append(ShuttleTrack(
                track_id=tid,
                bbox=bbox,
                center=center,
                confidence=conf,
                area=area,
            ))

        return shuttles
