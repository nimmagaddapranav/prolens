"""
base.py — Abstract base class for court detection methods.

Every method must:
  1. Accept a frame (or video path)
  2. Return CourtDetectionResult with keypoints + confidence
  3. Provide debug visualizations
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional
import numpy as np


@dataclass
class CourtKeypoints:
    """Detected court keypoints in pixel coordinates.
    
    Minimum: 4 corners (near_left, near_right, far_left, far_right)
    Optional: internal points (service lines, net, center line intersections)
    
    All coordinates are (x, y) in pixel space.
    """
    # 4 corners of the doubles court (required)
    near_left: Optional[np.ndarray] = None      # bottom-left in image
    near_right: Optional[np.ndarray] = None     # bottom-right in image
    far_left: Optional[np.ndarray] = None       # top-left in image
    far_right: Optional[np.ndarray] = None      # top-right in image
    
    # Net intersections with sidelines (optional but valuable)
    net_left: Optional[np.ndarray] = None
    net_right: Optional[np.ndarray] = None
    
    # Service line intersections (optional)
    short_svc_near_left: Optional[np.ndarray] = None
    short_svc_near_right: Optional[np.ndarray] = None
    short_svc_far_left: Optional[np.ndarray] = None
    short_svc_far_right: Optional[np.ndarray] = None
    
    # Center line endpoints (optional)
    center_near: Optional[np.ndarray] = None    # center × short svc near
    center_far: Optional[np.ndarray] = None     # center × short svc far
    
    # Additional detected points (name → pixel coords)
    extra: dict = field(default_factory=dict)
    
    @property
    def corners(self) -> Optional[np.ndarray]:
        """Return 4 corners as (4, 2) array, or None if incomplete."""
        pts = [self.near_left, self.near_right, self.far_left, self.far_right]
        if any(p is None for p in pts):
            return None
        return np.array(pts, dtype=np.float64)
    
    @property
    def has_minimum(self) -> bool:
        """True if at least 4 corners are detected."""
        return self.corners is not None
    
    def all_points(self) -> dict:
        """Return all non-None points as {name: (x, y)} dict."""
        result = {}
        for name in ['near_left', 'near_right', 'far_left', 'far_right',
                      'net_left', 'net_right',
                      'short_svc_near_left', 'short_svc_near_right',
                      'short_svc_far_left', 'short_svc_far_right',
                      'center_near', 'center_far']:
            val = getattr(self, name)
            if val is not None:
                result[name] = val
        result.update(self.extra)
        return result
    
    def point_count(self) -> int:
        return len(self.all_points())


@dataclass
class CourtDetectionResult:
    """Result from a court detection method."""
    method_name: str
    keypoints: CourtKeypoints
    confidence: float                  # 0.0 to 1.0
    reprojection_error: float = -1.0   # pixels, -1 = not computed
    homography_p2c: Optional[np.ndarray] = None  # pixel → court
    homography_c2p: Optional[np.ndarray] = None  # court → pixel
    debug_images: dict = field(default_factory=dict)  # name → np.ndarray
    metadata: dict = field(default_factory=dict)       # method-specific info
    
    @property
    def success(self) -> bool:
        return self.keypoints.has_minimum and self.confidence > 0.0


class CourtDetectorBase(ABC):
    """Abstract base class for court detection methods."""
    
    def __init__(self, config: dict = None):
        self.config = config or {}
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable method name."""
        pass
    
    @abstractmethod
    def detect(self, frame: np.ndarray, debug: bool = False) -> CourtDetectionResult:
        """
        Detect court keypoints in a single frame.
        
        Args:
            frame: BGR image (H, W, 3) uint8
            debug: if True, populate debug_images in result
            
        Returns:
            CourtDetectionResult with keypoints and confidence
        """
        pass
    
    def detect_from_video(self, video_path: str, n_avg: int = 50,
                          debug: bool = False) -> CourtDetectionResult:
        """
        Detect court from video using temporal averaging.
        Default implementation averages N frames. Methods can override.
        """
        from .frame_extraction import temporal_average
        avg_frame = temporal_average(video_path, n_frames=n_avg)
        return self.detect(avg_frame, debug=debug)
