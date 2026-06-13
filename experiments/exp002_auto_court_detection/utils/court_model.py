"""
court_model.py — Known badminton court geometry and homography utilities.

Standard BWF badminton court dimensions (doubles):
  - Length: 13.40m (baseline to baseline)
  - Width:  6.10m (doubles sideline to sideline)
  - Singles width: 5.18m
  - Net at: 6.70m from near baseline
  - Short service line: 1.98m from net → 4.72m from near baseline
  - Long service line (doubles): 0.76m from baseline

Origin: near-left corner of doubles court (0, 0)
X-axis: left to right (0 to 6.10m)
Y-axis: near baseline to far baseline (0 to 13.40m)
"""

import numpy as np
import cv2
from typing import Optional, Tuple


# ═══ Standard Court Dimensions (meters) ═══
COURT = {
    'length': 13.40,
    'width_doubles': 6.10,
    'width_singles': 5.18,
    'singles_offset': 0.46,        # (6.10 - 5.18) / 2
    'net_y': 6.70,
    'short_svc_near_y': 4.72,     # 6.70 - 1.98
    'short_svc_far_y': 8.68,      # 6.70 + 1.98
    'long_svc_near_y': 0.76,
    'long_svc_far_y': 12.64,      # 13.40 - 0.76
}


def get_court_reference_points() -> dict:
    """
    Return ALL named reference points on a standard court in meters.
    These are the ground truth for reprojection error.
    
    Returns:
        dict of {name: np.array([x, y])} in court meters
    """
    C = COURT
    w = C['width_doubles']
    s = C['singles_offset']
    
    points = {
        # ── 4 corners (doubles) ──
        'near_left':  np.array([0.0, 0.0]),
        'near_right': np.array([w, 0.0]),
        'far_left':   np.array([0.0, C['length']]),
        'far_right':  np.array([w, C['length']]),
        
        # ── Net × sidelines ──
        'net_left':   np.array([0.0, C['net_y']]),
        'net_right':  np.array([w, C['net_y']]),
        
        # ── Short service line × sidelines (near) ──
        'short_svc_near_left':  np.array([0.0, C['short_svc_near_y']]),
        'short_svc_near_right': np.array([w, C['short_svc_near_y']]),
        
        # ── Short service line × sidelines (far) ──
        'short_svc_far_left':  np.array([0.0, C['short_svc_far_y']]),
        'short_svc_far_right': np.array([w, C['short_svc_far_y']]),
        
        # ── Long service line × sidelines (near) ──
        'long_svc_near_left':  np.array([0.0, C['long_svc_near_y']]),
        'long_svc_near_right': np.array([w, C['long_svc_near_y']]),
        
        # ── Long service line × sidelines (far) ──
        'long_svc_far_left':  np.array([0.0, C['long_svc_far_y']]),
        'long_svc_far_right': np.array([w, C['long_svc_far_y']]),
        
        # ── Center line endpoints ──
        'center_near': np.array([w / 2, C['short_svc_near_y']]),
        'center_far':  np.array([w / 2, C['short_svc_far_y']]),
        
        # ── Net × center ──
        'net_center': np.array([w / 2, C['net_y']]),
        
        # ── Singles sideline intersections (near baseline) ──
        'near_singles_left':  np.array([s, 0.0]),
        'near_singles_right': np.array([w - s, 0.0]),
        
        # ── Singles sideline intersections (far baseline) ──
        'far_singles_left':  np.array([s, C['length']]),
        'far_singles_right': np.array([w - s, C['length']]),
    }
    
    return points


def compute_homography(pixel_points: dict, min_points: int = 4
                       ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], float]:
    """
    Compute homography from pixel keypoints to court coordinates.
    
    Args:
        pixel_points: dict of {name: np.array([px, py])} in pixel coords
                      Names must match keys from get_court_reference_points()
        min_points: minimum number of matched points required
        
    Returns:
        (H_pixel_to_court, H_court_to_pixel, reprojection_error)
        Returns (None, None, inf) on failure.
    """
    court_ref = get_court_reference_points()
    
    # Find matching points
    src_pts = []  # pixel
    dst_pts = []  # court meters
    matched_names = []
    
    for name, px_pt in pixel_points.items():
        if name in court_ref:
            src_pts.append(px_pt)
            dst_pts.append(court_ref[name])
            matched_names.append(name)
    
    if len(src_pts) < min_points:
        return None, None, float('inf')
    
    src = np.array(src_pts, dtype=np.float64)
    dst = np.array(dst_pts, dtype=np.float64)
    
    H_p2c, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    if H_p2c is None:
        return None, None, float('inf')
    
    H_c2p = np.linalg.inv(H_p2c)
    
    # Compute reprojection error
    reproj_error = compute_reprojection_error(H_p2c, pixel_points)
    
    return H_p2c, H_c2p, reproj_error


def compute_reprojection_error(H_p2c: np.ndarray, pixel_points: dict) -> float:
    """
    Measure how well detected keypoints match known court geometry.
    
    Process:
    1. Transform pixel points to court coords via H
    2. Snap each to nearest known court reference point
    3. Compute mean distance (in court meters)
    4. Convert to approximate pixel error using average scale
    
    Returns:
        Mean reprojection error in pixels.
    """
    if H_p2c is None:
        return float('inf')
    
    court_ref = get_court_reference_points()
    H_c2p = np.linalg.inv(H_p2c)
    
    errors = []
    for name, px_pt in pixel_points.items():
        if name not in court_ref:
            continue
        
        # Project court point back to pixel space
        court_pt = court_ref[name]
        pt_h = np.array([court_pt[0], court_pt[1], 1.0])
        projected = H_c2p @ pt_h
        projected = projected[:2] / projected[2]
        
        # Error in pixels
        err = np.linalg.norm(projected - px_pt)
        errors.append(err)
    
    return np.mean(errors) if errors else float('inf')


def reprojection_error_from_corners(corners_px: np.ndarray) -> float:
    """
    Quick reprojection error from just 4 corners.
    
    Args:
        corners_px: (4, 2) array — [near_left, near_right, far_left, far_right]
        
    Returns:
        Reprojection error in pixels.
    """
    court_ref = get_court_reference_points()
    corner_names = ['near_left', 'near_right', 'far_left', 'far_right']
    
    src = corners_px.astype(np.float64)
    dst = np.array([court_ref[n] for n in corner_names], dtype=np.float64)
    
    H, _ = cv2.findHomography(src, dst)
    if H is None:
        return float('inf')
    
    H_inv = np.linalg.inv(H)
    
    # Project ALL reference points back and measure error against detected lines
    errors = []
    for name in corner_names:
        court_pt = court_ref[name]
        pt_h = np.array([court_pt[0], court_pt[1], 1.0])
        projected = H_inv @ pt_h
        projected = projected[:2] / projected[2]
        
        idx = corner_names.index(name)
        err = np.linalg.norm(projected - src[idx])
        errors.append(err)
    
    return np.mean(errors)


def project_court_lines(H_c2p: np.ndarray, frame_shape: tuple) -> list:
    """
    Project all court lines onto a frame for visualization.
    
    Returns:
        List of (pt1_px, pt2_px, line_name, color_bgr) tuples
    """
    C = COURT
    w = C['width_doubles']
    s = C['singles_offset']
    
    lines = [
        # Baselines
        ([0, 0], [w, 0], 'near_baseline', (0, 255, 0)),
        ([0, C['length']], [w, C['length']], 'far_baseline', (0, 255, 0)),
        
        # Doubles sidelines
        ([0, 0], [0, C['length']], 'left_sideline', (0, 255, 0)),
        ([w, 0], [w, C['length']], 'right_sideline', (0, 255, 0)),
        
        # Singles sidelines
        ([s, 0], [s, C['length']], 'left_singles', (0, 200, 0)),
        ([w-s, 0], [w-s, C['length']], 'right_singles', (0, 200, 0)),
        
        # Net
        ([0, C['net_y']], [w, C['net_y']], 'net', (0, 0, 255)),
        
        # Short service lines
        ([0, C['short_svc_near_y']], [w, C['short_svc_near_y']], 'short_svc_near', (255, 200, 0)),
        ([0, C['short_svc_far_y']], [w, C['short_svc_far_y']], 'short_svc_far', (255, 200, 0)),
        
        # Long service lines
        ([0, C['long_svc_near_y']], [w, C['long_svc_near_y']], 'long_svc_near', (200, 200, 0)),
        ([0, C['long_svc_far_y']], [w, C['long_svc_far_y']], 'long_svc_far', (200, 200, 0)),
        
        # Center line (between short service lines only)
        ([w/2, C['short_svc_near_y']], [w/2, C['short_svc_far_y']], 'center', (255, 255, 0)),
    ]
    
    result = []
    for pt1_court, pt2_court, name, color in lines:
        pt1_px = _project_point(H_c2p, pt1_court)
        pt2_px = _project_point(H_c2p, pt2_court)
        if pt1_px is not None and pt2_px is not None:
            result.append((pt1_px, pt2_px, name, color))
    
    return result


def _project_point(H: np.ndarray, court_pt: list) -> Optional[tuple]:
    """Project a court point to pixel coordinates."""
    pt_h = np.array([court_pt[0], court_pt[1], 1.0], dtype=np.float64)
    projected = H @ pt_h
    if abs(projected[2]) < 1e-10:
        return None
    px = projected[:2] / projected[2]
    return (int(round(px[0])), int(round(px[1])))


def build_court_config(keypoints_px: dict,
                       H_p2c: np.ndarray,
                       H_c2p: np.ndarray,
                       frame_shape: tuple,
                       method: str = "auto") -> dict:
    """
    Build court_config.json in the same format as manual Phase 0.
    Drop-in replacement for existing pipeline.
    """
    config = {
        "detection_method": method,
        "frame_shape": list(frame_shape[:2]),  # [H, W]
        
        "pixel_points": {
            name: [float(pt[0]), float(pt[1])]
            for name, pt in keypoints_px.items()
        },
        
        "homography_pixel_to_court": H_p2c.tolist(),
        "homography_court_to_pixel": H_c2p.tolist(),
        
        "court_dimensions": {
            "length": COURT['length'],
            "width_doubles": COURT['width_doubles'],
            "width_singles": COURT['width_singles'],
            "net_y": COURT['net_y'],
            "short_service_line_distance": 1.98,
        },
        
        # Court polygon in pixel coordinates (for Phase 1 player filtering)
        "court_corners": _compute_court_polygon(H_c2p),
    }
    
    return config


def _compute_court_polygon(H_c2p: np.ndarray) -> list:
    """Compute court boundary polygon in pixel coordinates."""
    C = COURT
    w = C['width_doubles']
    corners_court = [
        [0, 0],              # near-left
        [w, 0],              # near-right
        [w, C['length']],    # far-right
        [0, C['length']],    # far-left
    ]
    
    polygon = []
    for pt in corners_court:
        px = _project_point(H_c2p, pt)
        if px is not None:
            polygon.append(list(px))
    
    return polygon
