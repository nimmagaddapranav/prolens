"""
classical_cv.py — Method 1: Classical Computer Vision Court Detection.

Pipeline:
  1. White line extraction (HSV filtering for white on green/blue)
  2. Edge detection + Hough line transform
  3. Line merging and classification (horizontal/vertical families)
  4. Intersection computation
  5. RANSAC court model fitting using known geometry
  6. Homography computation + keypoint extraction

Designed for indoor badminton courts with:
  - White lines on green/blue surface
  - End-view or corner-view camera
  - Multiple adjacent courts possible
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional
from itertools import combinations

from .base import CourtDetectorBase, CourtDetectionResult, CourtKeypoints
from ..utils.court_model import (
    COURT, get_court_reference_points, compute_homography,
    reprojection_error_from_corners
)


class ClassicalCVDetector(CourtDetectorBase):
    """Court detection using Hough lines + geometric fitting."""
    
    @property
    def name(self) -> str:
        return "classical_cv"
    
    def __init__(self, config: dict = None):
        super().__init__(config)
        
        # ── Configurable parameters ──
        c = self.config
        
        # White line extraction (HSV)
        self.white_sat_max = c.get('white_sat_max', 60)       # max saturation for "white"
        self.white_val_min = c.get('white_val_min', 180)      # min value for "white"
        
        # Alternative: adaptive white extraction
        self.use_adaptive = c.get('use_adaptive', True)
        
        # Hough parameters
        self.hough_rho = c.get('hough_rho', 1)
        self.hough_theta = np.pi / 180
        self.hough_threshold = c.get('hough_threshold', 80)
        self.hough_min_length = c.get('hough_min_length', 50)
        self.hough_max_gap = c.get('hough_max_gap', 15)
        
        # Line merging
        self.merge_angle_thresh = c.get('merge_angle_thresh', 5.0)    # degrees
        self.merge_dist_thresh = c.get('merge_dist_thresh', 20.0)     # pixels
        
        # RANSAC
        self.ransac_iterations = c.get('ransac_iterations', 2000)
        self.ransac_reproj_thresh = c.get('ransac_reproj_thresh', 15.0)
        
        # Canny
        self.canny_low = c.get('canny_low', 50)
        self.canny_high = c.get('canny_high', 150)
    
    def detect(self, frame: np.ndarray, debug: bool = False) -> CourtDetectionResult:
        """Full detection pipeline."""
        h, w = frame.shape[:2]
        debug_imgs = {}
        
        # ── Step 1: Extract white lines ──
        white_mask = self._extract_white_lines(frame)
        if debug:
            debug_imgs['01_white_mask'] = cv2.cvtColor(white_mask, cv2.COLOR_GRAY2BGR)
        
        # ── Step 2: Edge detection + Hough lines ──
        edges = cv2.Canny(white_mask, self.canny_low, self.canny_high)
        
        # Dilate edges slightly to connect gaps
        kernel = np.ones((3, 3), np.uint8)
        edges = cv2.dilate(edges, kernel, iterations=1)
        
        if debug:
            debug_imgs['02_edges'] = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        
        raw_lines = cv2.HoughLinesP(
            edges,
            rho=self.hough_rho,
            theta=self.hough_theta,
            threshold=self.hough_threshold,
            minLineLength=self.hough_min_length,
            maxLineGap=self.hough_max_gap
        )
        
        if raw_lines is None or len(raw_lines) == 0:
            return self._fail_result("No lines detected", debug_imgs)
        
        lines = raw_lines.reshape(-1, 4)  # (N, 4) — x1, y1, x2, y2
        
        if debug:
            img = frame.copy()
            for x1, y1, x2, y2 in lines:
                cv2.line(img, (x1, y1), (x2, y2), (0, 0, 255), 1)
            debug_imgs['03_raw_hough'] = img
        
        # ── Step 3: Merge collinear segments ──
        merged = self._merge_lines(lines)
        
        if debug:
            img = frame.copy()
            for x1, y1, x2, y2 in merged:
                cv2.line(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            debug_imgs['04_merged_lines'] = img
        
        # ── Step 4: Classify into families ──
        h_lines, v_lines = self._classify_lines(merged, frame_shape=(h, w))
        
        if debug:
            img = frame.copy()
            for x1, y1, x2, y2 in h_lines:
                cv2.line(img, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 2)
            for x1, y1, x2, y2 in v_lines:
                cv2.line(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 2)
            cv2.putText(img, f"H:{len(h_lines)} V:{len(v_lines)}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            debug_imgs['05_classified'] = img
        
        if len(h_lines) < 2 or len(v_lines) < 2:
            return self._fail_result(
                f"Not enough line families: H={len(h_lines)}, V={len(v_lines)}",
                debug_imgs
            )
        
        # ── Step 5: Find intersections ──
        intersections = self._find_intersections(h_lines, v_lines, (h, w))
        
        if debug:
            img = frame.copy()
            for pt in intersections:
                cv2.circle(img, (int(pt[0]), int(pt[1])), 5, (0, 0, 255), -1)
            debug_imgs['06_intersections'] = img
        
        if len(intersections) < 4:
            return self._fail_result(
                f"Only {len(intersections)} intersections found (need 4+)",
                debug_imgs
            )
        
        # ── Step 6: RANSAC court fitting ──
        best_corners, best_error, best_mapping = self._ransac_court_fit(
            intersections, (h, w)
        )
        
        if best_corners is None:
            return self._fail_result("RANSAC failed to find valid court", debug_imgs)
        
        if debug:
            img = frame.copy()
            colors = [(0, 255, 0), (0, 255, 255), (255, 0, 0), (255, 0, 255)]
            labels = ['NL', 'NR', 'FL', 'FR']
            for i, (pt, color, label) in enumerate(zip(best_corners, colors, labels)):
                cv2.circle(img, (int(pt[0]), int(pt[1])), 10, color, -1)
                cv2.putText(img, label, (int(pt[0])+15, int(pt[1])),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            # Draw court outline
            pts = best_corners[[0, 1, 3, 2]].astype(int)  # NL→NR→FR→FL
            cv2.polylines(img, [pts], True, (0, 255, 0), 2)
            cv2.putText(img, f"Reproj err: {best_error:.1f}px", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            debug_imgs['07_ransac_result'] = img
        
        # ── Step 7: Build keypoints + homography ──
        keypoints = CourtKeypoints(
            near_left=best_corners[0],
            near_right=best_corners[1],
            far_left=best_corners[2],
            far_right=best_corners[3],
        )
        
        # Try to find additional keypoints (net, service lines)
        keypoints = self._refine_keypoints(keypoints, h_lines, v_lines, (h, w))
        
        # Compute homography
        pixel_points = keypoints.all_points()
        H_p2c, H_c2p, reproj_err = compute_homography(pixel_points)
        
        if debug and H_c2p is not None:
            from ..utils.court_model import project_court_lines
            img = frame.copy()
            for pt1, pt2, line_name, color in project_court_lines(H_c2p, frame.shape):
                cv2.line(img, pt1, pt2, color, 2)
            for name, pt in pixel_points.items():
                cv2.circle(img, (int(pt[0]), int(pt[1])), 6, (0, 0, 255), -1)
                cv2.putText(img, name[:8], (int(pt[0])+8, int(pt[1])-8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            debug_imgs['08_final_overlay'] = img
        
        # Confidence: inverse of reprojection error, clamped
        confidence = max(0.0, min(1.0, 1.0 - reproj_err / 50.0))
        
        return CourtDetectionResult(
            method_name=self.name,
            keypoints=keypoints,
            confidence=confidence,
            reprojection_error=reproj_err,
            homography_p2c=H_p2c,
            homography_c2p=H_c2p,
            debug_images=debug_imgs,
            metadata={
                'n_raw_lines': len(lines),
                'n_merged_lines': len(merged),
                'n_h_lines': len(h_lines),
                'n_v_lines': len(v_lines),
                'n_intersections': len(intersections),
                'ransac_error': best_error,
            }
        )
    
    # ═══════════════════════════════════════════════
    # STEP 1: White Line Extraction
    # ═══════════════════════════════════════════════
    
    def _extract_white_lines(self, frame: np.ndarray) -> np.ndarray:
        """Extract white court lines from frame using color filtering."""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        if self.use_adaptive:
            return self._adaptive_white_extraction(frame, hsv)
        
        # Simple HSV threshold: white = low saturation + high value
        mask = cv2.inRange(
            hsv,
            (0, 0, self.white_val_min),
            (180, self.white_sat_max, 255)
        )
        
        # Morphological cleanup
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        
        return mask
    
    def _adaptive_white_extraction(self, frame: np.ndarray,
                                    hsv: np.ndarray) -> np.ndarray:
        """
        Adaptive white line extraction — handles varying lighting.
        
        Strategy:
        1. Detect court surface color (dominant green/blue region)
        2. Lines are significantly brighter than surrounding court surface
        3. Use local contrast rather than absolute thresholds
        """
        h_chan, s_chan, v_chan = cv2.split(hsv)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Method A: White pixels (low saturation, high value)
        white_mask = cv2.inRange(hsv, (0, 0, 160), (180, 70, 255))
        
        # Method B: Local brightness peaks (lines are brighter than surroundings)
        blurred = cv2.GaussianBlur(gray, (21, 21), 0)
        local_bright = cv2.subtract(gray, blurred)
        _, bright_mask = cv2.threshold(local_bright, 25, 255, cv2.THRESH_BINARY)
        
        # Method C: Green court detection → lines are NOT green
        # Green court surface: Hue 35-85, reasonable saturation
        green_mask = cv2.inRange(hsv, (35, 40, 50), (85, 255, 255))
        # Blue court surface: Hue 90-130
        blue_mask = cv2.inRange(hsv, (90, 40, 50), (130, 255, 255))
        court_surface = cv2.bitwise_or(green_mask, blue_mask)
        
        # Dilate court surface slightly — lines adjacent to court are candidates
        kernel_big = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        court_dilated = cv2.dilate(court_surface, kernel_big, iterations=2)
        
        # Lines = white AND locally bright AND near court surface
        combined = cv2.bitwise_and(white_mask, bright_mask)
        combined = cv2.bitwise_and(combined, court_dilated)
        
        # Also keep strong white pixels even without local brightness check
        strong_white = cv2.inRange(hsv, (0, 0, 200), (180, 40, 255))
        strong_white = cv2.bitwise_and(strong_white, court_dilated)
        combined = cv2.bitwise_or(combined, strong_white)
        
        # Cleanup
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel, iterations=2)
        combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel, iterations=1)
        
        return combined
    
    # ═══════════════════════════════════════════════
    # STEP 3: Line Merging
    # ═══════════════════════════════════════════════
    
    def _merge_lines(self, lines: np.ndarray) -> np.ndarray:
        """
        Merge collinear line segments that are close together.
        
        Two lines are merged if:
        1. Their angles differ by < merge_angle_thresh degrees
        2. Their perpendicular distance < merge_dist_thresh pixels
        """
        if len(lines) == 0:
            return lines
        
        # Compute angle and midpoint for each line
        angles = []
        midpoints = []
        lengths = []
        
        for x1, y1, x2, y2 in lines:
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180
            angles.append(angle)
            midpoints.append(((x1 + x2) / 2, (y1 + y2) / 2))
            lengths.append(np.sqrt((x2-x1)**2 + (y2-y1)**2))
        
        angles = np.array(angles)
        midpoints = np.array(midpoints)
        lengths = np.array(lengths)
        
        # Greedy merging
        used = np.zeros(len(lines), dtype=bool)
        merged = []
        
        # Sort by length (merge shorter into longer)
        order = np.argsort(-lengths)
        
        for i in order:
            if used[i]:
                continue
            
            group = [i]
            used[i] = True
            
            for j in order:
                if used[j]:
                    continue
                
                # Check angle similarity
                angle_diff = abs(angles[i] - angles[j])
                angle_diff = min(angle_diff, 180 - angle_diff)
                
                if angle_diff > self.merge_angle_thresh:
                    continue
                
                # Check perpendicular distance
                perp_dist = self._perpendicular_distance(
                    lines[i], midpoints[j]
                )
                
                if perp_dist < self.merge_dist_thresh:
                    group.append(j)
                    used[j] = True
            
            # Merge group: take endpoints of the combined segment
            merged_line = self._merge_segment_group(lines[group])
            merged.append(merged_line)
        
        return np.array(merged)
    
    def _perpendicular_distance(self, line: np.ndarray, point: np.ndarray) -> float:
        """Distance from a point to the infinite line defined by the segment."""
        x1, y1, x2, y2 = line
        dx, dy = x2 - x1, y2 - y1
        length = np.sqrt(dx*dx + dy*dy)
        if length < 1e-6:
            return np.sqrt((point[0]-x1)**2 + (point[1]-y1)**2)
        return abs(dy * point[0] - dx * point[1] + x2*y1 - y2*x1) / length
    
    def _merge_segment_group(self, segments: np.ndarray) -> np.ndarray:
        """Merge a group of collinear segments into one long segment."""
        # Collect all endpoints
        pts = []
        for x1, y1, x2, y2 in segments:
            pts.extend([(x1, y1), (x2, y2)])
        pts = np.array(pts)
        
        # Fit a line through all points
        # Find the two points that are farthest apart
        if len(pts) <= 2:
            return segments[0]
        
        # Project all points onto the dominant direction
        mean = pts.mean(axis=0)
        centered = pts - mean
        # SVD to find principal direction
        _, _, Vt = np.linalg.svd(centered, full_matrices=False)
        direction = Vt[0]
        
        projections = centered @ direction
        min_idx = np.argmin(projections)
        max_idx = np.argmax(projections)
        
        p1 = pts[min_idx]
        p2 = pts[max_idx]
        
        return np.array([p1[0], p1[1], p2[0], p2[1]])
    
    # ═══════════════════════════════════════════════
    # STEP 4: Line Classification
    # ═══════════════════════════════════════════════
    
    def _classify_lines(self, lines: np.ndarray,
                        frame_shape: tuple) -> Tuple[np.ndarray, np.ndarray]:
        """
        Classify merged lines into horizontal-ish and vertical-ish families.
        
        For perspective end-view:
        - "Horizontal" = lines roughly parallel to baselines (large angle range)
        - "Vertical" = lines converging toward far vanishing point (sidelines)
        
        Uses angle-based clustering with adaptive thresholds.
        """
        angles = []
        for x1, y1, x2, y2 in lines:
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180
            angles.append(angle)
        angles = np.array(angles)
        
        # For end-view camera:
        # - Baselines / service lines: nearly horizontal (angle near 0° or 180°)
        # - Sidelines / center line: steep, converging upward (angle 60°-120°)
        
        # Adaptive: find the two dominant angle clusters
        # Simple approach: split at 45° and 135°
        h_mask = (angles < 45) | (angles > 135)
        v_mask = (angles >= 45) & (angles <= 135)
        
        h_lines = lines[h_mask]
        v_lines = lines[v_mask]
        
        # Filter by minimum length (relative to frame)
        min_h_length = frame_shape[1] * 0.05  # 5% of frame width
        min_v_length = frame_shape[0] * 0.03  # 3% of frame height
        
        h_lines = np.array([l for l in h_lines if self._line_length(l) > min_h_length])
        v_lines = np.array([l for l in v_lines if self._line_length(l) > min_v_length])
        
        if len(h_lines) == 0:
            h_lines = np.empty((0, 4))
        if len(v_lines) == 0:
            v_lines = np.empty((0, 4))
        
        return h_lines, v_lines
    
    def _line_length(self, line: np.ndarray) -> float:
        x1, y1, x2, y2 = line
        return np.sqrt((x2-x1)**2 + (y2-y1)**2)
    
    # ═══════════════════════════════════════════════
    # STEP 5: Intersection Finding
    # ═══════════════════════════════════════════════
    
    def _find_intersections(self, h_lines: np.ndarray, v_lines: np.ndarray,
                            frame_shape: tuple) -> np.ndarray:
        """Find intersections between horizontal and vertical line families."""
        h, w = frame_shape
        margin = 50  # allow slightly outside frame
        
        intersections = []
        
        for h_line in h_lines:
            for v_line in v_lines:
                pt = self._line_intersection(h_line, v_line)
                if pt is None:
                    continue
                
                # Filter: must be within frame (with margin)
                if (-margin <= pt[0] <= w + margin and
                    -margin <= pt[1] <= h + margin):
                    intersections.append(pt)
        
        if not intersections:
            return np.empty((0, 2))
        
        return np.array(intersections)
    
    def _line_intersection(self, line1: np.ndarray,
                           line2: np.ndarray) -> Optional[np.ndarray]:
        """Find intersection point of two line segments (extended to infinite lines)."""
        x1, y1, x2, y2 = line1
        x3, y3, x4, y4 = line2
        
        denom = (x1-x2)*(y3-y4) - (y1-y2)*(x3-x4)
        if abs(denom) < 1e-6:
            return None  # parallel
        
        t = ((x1-x3)*(y3-y4) - (y1-y3)*(x3-x4)) / denom
        
        px = x1 + t * (x2 - x1)
        py = y1 + t * (y2 - y1)
        
        return np.array([px, py])
    
    # ═══════════════════════════════════════════════
    # STEP 6: RANSAC Court Fitting
    # ═══════════════════════════════════════════════
    
    def _ransac_court_fit(self, intersections: np.ndarray,
                          frame_shape: tuple
                          ) -> Tuple[Optional[np.ndarray], float, Optional[dict]]:
        """
        RANSAC: find 4 intersection points that best match court geometry.
        
        For each random 4-point sample:
        1. Try all 3 possible corner assignments (rotations)
        2. Compute homography → known court dimensions
        3. Score by reprojection error
        4. Keep best
        
        Returns:
            (corners_4x2, reprojection_error, corner_mapping)
            corners order: [near_left, near_right, far_left, far_right]
        """
        n_pts = len(intersections)
        if n_pts < 4:
            return None, float('inf'), None
        
        best_corners = None
        best_error = float('inf')
        best_mapping = None
        
        court_ref = get_court_reference_points()
        corner_names = ['near_left', 'near_right', 'far_left', 'far_right']
        court_corners = np.array([court_ref[n] for n in corner_names])
        
        n_iter = min(self.ransac_iterations, max(100, int(
            # C(n, 4) combinations, but capped
            n_pts * (n_pts-1) * (n_pts-2) * (n_pts-3) / 24
        )))
        
        for _ in range(n_iter):
            # Random 4-point sample
            idx = np.random.choice(n_pts, 4, replace=False)
            sample = intersections[idx]
            
            # Try different corner assignments
            # The 4 points need to be assigned to NL, NR, FL, FR
            # Key constraint: near corners have LARGER y (bottom of image)
            #                 far corners have SMALLER y (top of image)
            
            # Sort by y: top 2 are "far", bottom 2 are "near"
            sorted_by_y = sample[np.argsort(sample[:, 1])]
            far_pair = sorted_by_y[:2]
            near_pair = sorted_by_y[2:]
            
            # Within each pair, left has smaller x
            far_sorted = far_pair[np.argsort(far_pair[:, 0])]
            near_sorted = near_pair[np.argsort(near_pair[:, 0])]
            
            # Assignment: NL, NR, FL, FR
            candidate = np.array([
                near_sorted[0],   # near_left
                near_sorted[1],   # near_right
                far_sorted[0],    # far_left
                far_sorted[1],    # far_right
            ])
            
            # Validate: court should be a convex quadrilateral
            if not self._is_valid_quadrilateral(candidate, frame_shape):
                continue
            
            # Compute homography and error
            H, mask = cv2.findHomography(
                candidate.astype(np.float64),
                court_corners,
                cv2.RANSAC, 5.0
            )
            
            if H is None:
                continue
            
            # Check aspect ratio sanity
            if not self._check_aspect_ratio(candidate):
                continue
            
            error = reprojection_error_from_corners(candidate)
            
            if error < best_error:
                best_error = error
                best_corners = candidate
                best_mapping = {
                    corner_names[i]: candidate[i] for i in range(4)
                }
        
        return best_corners, best_error, best_mapping
    
    def _is_valid_quadrilateral(self, corners: np.ndarray,
                                frame_shape: tuple) -> bool:
        """Check if 4 corners form a valid convex quadrilateral."""
        # Order: NL, NR, FL, FR → polygon NL→NR→FR→FL
        poly = corners[[0, 1, 3, 2]]
        
        # Check convexity
        n = len(poly)
        signs = []
        for i in range(n):
            p1 = poly[i]
            p2 = poly[(i+1) % n]
            p3 = poly[(i+2) % n]
            cross = (p2[0]-p1[0]) * (p3[1]-p2[1]) - (p2[1]-p1[1]) * (p3[0]-p2[0])
            signs.append(np.sign(cross))
        
        if not (all(s >= 0 for s in signs) or all(s <= 0 for s in signs)):
            return False
        
        # Check minimum area (at least 1% of frame)
        area = cv2.contourArea(poly.astype(np.float32))
        frame_area = frame_shape[0] * frame_shape[1]
        if area < frame_area * 0.01:
            return False
        
        # Near side should be wider than far side (perspective)
        near_width = np.linalg.norm(corners[1] - corners[0])
        far_width = np.linalg.norm(corners[3] - corners[2])
        if far_width > near_width * 1.5:  # far shouldn't be much wider
            return False
        
        return True
    
    def _check_aspect_ratio(self, corners: np.ndarray) -> bool:
        """
        Verify the detected quadrilateral has reasonable aspect ratio
        when warped to a rectangle (should be ~6.1:13.4 ≈ 0.455).
        """
        near_width = np.linalg.norm(corners[1] - corners[0])
        far_width = np.linalg.norm(corners[3] - corners[2])
        left_height = np.linalg.norm(corners[2] - corners[0])
        right_height = np.linalg.norm(corners[3] - corners[1])
        
        avg_width = (near_width + far_width) / 2
        avg_height = (left_height + right_height) / 2
        
        if avg_height < 1 or avg_width < 1:
            return False
        
        # Expected ratio width/height ≈ 6.1/13.4 ≈ 0.455
        # Allow wide range due to perspective
        ratio = avg_width / avg_height
        return 0.1 < ratio < 2.0  # very loose for extreme perspectives
    
    # ═══════════════════════════════════════════════
    # STEP 7: Keypoint Refinement
    # ═══════════════════════════════════════════════
    
    def _refine_keypoints(self, keypoints: CourtKeypoints,
                          h_lines: np.ndarray, v_lines: np.ndarray,
                          frame_shape: tuple) -> CourtKeypoints:
        """
        Try to find additional keypoints beyond 4 corners.
        
        Uses the initial homography to predict where internal lines
        (net, service lines) should be, then finds the closest detected
        line to each prediction.
        """
        if not keypoints.has_minimum:
            return keypoints
        
        corners = keypoints.corners
        court_ref = get_court_reference_points()
        corner_names = ['near_left', 'near_right', 'far_left', 'far_right']
        
        # Compute initial homography from 4 corners
        src = corners.astype(np.float64)
        dst = np.array([court_ref[n] for n in corner_names], dtype=np.float64)
        H_p2c, _ = cv2.findHomography(src, dst)
        if H_p2c is None:
            return keypoints
        H_c2p = np.linalg.inv(H_p2c)
        
        # For each internal reference point, project to pixel space
        # and find nearest intersection
        all_intersections = self._find_intersections(h_lines, v_lines, frame_shape)
        
        internal_points = [
            'net_left', 'net_right',
            'short_svc_near_left', 'short_svc_near_right',
            'short_svc_far_left', 'short_svc_far_right',
            'center_near', 'center_far',
        ]
        
        for name in internal_points:
            court_pt = court_ref[name]
            # Project to pixel space
            pt_h = np.array([court_pt[0], court_pt[1], 1.0])
            projected = H_c2p @ pt_h
            expected_px = projected[:2] / projected[2]
            
            # Find nearest detected intersection
            if len(all_intersections) > 0:
                dists = np.linalg.norm(all_intersections - expected_px, axis=1)
                min_idx = np.argmin(dists)
                min_dist = dists[min_idx]
                
                # Accept if within 30 pixels of expected position
                if min_dist < 30:
                    detected_pt = all_intersections[min_idx]
                    if hasattr(keypoints, name):
                        setattr(keypoints, name, detected_pt)
        
        return keypoints
    
    # ═══════════════════════════════════════════════
    # Helpers
    # ═══════════════════════════════════════════════
    
    def _fail_result(self, reason: str, debug_imgs: dict) -> CourtDetectionResult:
        """Return a failed detection result."""
        return CourtDetectionResult(
            method_name=self.name,
            keypoints=CourtKeypoints(),
            confidence=0.0,
            debug_images=debug_imgs,
            metadata={'failure_reason': reason}
        )
