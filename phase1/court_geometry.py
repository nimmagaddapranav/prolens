"""
court_geometry.py — Court-aware spatial filtering for player detection.

Loads Phase 0's court_config.json which provides:
- Homography matrices (pixel ↔ real-world court coordinates)
- Named pixel landmarks (service line centers, corners, etc.)
- Service box pixel coordinates
- Court dimensions in meters

Uses the homography to project the full court boundary from
real-world coordinates → pixel coordinates, giving a precise
court polygon for filtering detections.
"""

import json
import numpy as np
from pathlib import Path
from typing import Optional


class CourtGeometry:
    """Manages court boundaries and player spatial classification."""

    def __init__(self, config_path: str):
        self.config = self._load_config(config_path)

        # Court dimensions (meters)
        self.dims = self.config["court_dimensions"]

        # Homography: court (meters) → pixel
        self.H_court_to_pixel = np.array(
            self.config["homography_court_to_pixel"], dtype=np.float64
        )
        # Homography: pixel → court (meters)
        self.H_pixel_to_court = np.array(
            self.config["homography_pixel_to_court"], dtype=np.float64
        )

        # Frame size
        self.frame_w = self.config["frame_size"]["width"]
        self.frame_h = self.config["frame_size"]["height"]

        # Build court polygon in pixel space using homography
        self.court_polygon = self._build_court_polygon()
        self.singles_polygon = self._build_singles_polygon()

        # Expanded polygon for filtering (margin for players at edges)
        self.expanded_polygon = self._expand_polygon(
            self.court_polygon, margin_ratio=0.15
        )

        # Net line in pixel space (for near/far split)
        self.net_y_court = self.dims["net"]  # 6.7m
        self._compute_net_line_pixels()

        # Print diagnostics
        self._print_info()

    def _load_config(self, path: str) -> dict:
        config_path = Path(path)
        if not config_path.exists():
            raise FileNotFoundError(f"Court config not found: {path}")
        with open(config_path) as f:
            return json.load(f)

    def _court_to_pixel(self, court_points: np.ndarray) -> np.ndarray:
        """
        Project points from court coordinates (meters) to pixel coordinates
        using the homography matrix.

        Args:
            court_points: (N, 2) array of [x_meters, y_meters]

        Returns:
            (N, 2) array of [x_pixel, y_pixel]
        """
        N = len(court_points)
        # Homogeneous coordinates
        pts_h = np.column_stack([court_points, np.ones(N)])
        # Apply homography
        projected = (self.H_court_to_pixel @ pts_h.T).T
        # Normalize by w
        projected = projected[:, :2] / projected[:, 2:3]
        return projected.astype(np.float32)

    def _pixel_to_court(self, pixel_points: np.ndarray) -> np.ndarray:
        """
        Project points from pixel coordinates to court coordinates (meters).

        Args:
            pixel_points: (N, 2) array of [x_pixel, y_pixel]

        Returns:
            (N, 2) array of [x_meters, y_meters]
        """
        N = len(pixel_points)
        pts_h = np.column_stack([pixel_points, np.ones(N)])
        projected = (self.H_pixel_to_court @ pts_h.T).T
        projected = projected[:, :2] / projected[:, 2:3]
        return projected.astype(np.float64)

    def _build_court_polygon(self) -> np.ndarray:
        """
        Project the full doubles court boundary to pixel space.
        Court coords: (0,0) = near-left corner, y runs lengthwise.
        """
        w = self.dims["width_doubles"]  # 6.1
        l = self.dims["length"]  # 13.4

        # Four corners of the doubles court
        court_corners = np.array(
            [
                [0, 0],       # near-left
                [w, 0],       # near-right
                [w, l],       # far-right
                [0, l],       # far-left
            ],
            dtype=np.float64,
        )
        return self._court_to_pixel(court_corners)

    def _build_singles_polygon(self) -> np.ndarray:
        """Project the singles sideline boundary to pixel space."""
        offset = self.dims["singles_offset"]  # 0.46
        sw = self.dims["width_doubles"] - offset  # 5.64
        l = self.dims["length"]

        corners = np.array(
            [
                [offset, 0],
                [sw, 0],
                [sw, l],
                [offset, l],
            ],
            dtype=np.float64,
        )
        return self._court_to_pixel(corners)

    def _compute_net_line_pixels(self):
        """
        Project net line (y=6.7m) to pixel space.
        We project two points on the net and take the average y as the split.
        """
        net_points_court = np.array(
            [[0, self.net_y_court], [self.dims["width_doubles"], self.net_y_court]],
            dtype=np.float64,
        )
        net_points_pixel = self._court_to_pixel(net_points_court)
        self.net_line_pixels = net_points_pixel  # two endpoints for drawing
        self.net_y_pixel = np.mean(net_points_pixel[:, 1])

        # Also compute midline_y as alias (used by tracker)
        self.midline_y = self.net_y_pixel

    def _expand_polygon(
        self, polygon: np.ndarray, margin_ratio: float = 0.15
    ) -> np.ndarray:
        """
        Asymmetric polygon expansion for end-view badminton camera.

        - Near side (bottom of frame, high y): EXPAND outward
          → players can be close to camera, need margin
        - Sidelines: EXPAND outward
          → players step outside lines during lunges
        - Far side (top of frame, low y): SHRINK inward
          → bystanders sit just behind far baseline, must reject them

        Polygon vertex order: [near-left, near-right, far-right, far-left]
        """
        # Identify which vertices are far (low y in pixels = top of frame)
        ys = polygon[:, 1]
        median_y = np.median(ys)

        expanded = polygon.copy()
        centroid = polygon.mean(axis=0)

        for i in range(len(polygon)):
            direction = polygon[i] - centroid

            if polygon[i, 1] < median_y:
                # Far side vertex (low y = top of frame)
                # NO expansion — keep exactly at court boundary
                # This rejects bystanders sitting just behind the baseline
                expanded[i] = polygon[i].copy()
            else:
                # Near side / sideline vertex
                # EXPAND: push 15% outward for player margin
                expanded[i] = centroid + (1 + margin_ratio) * direction

        return expanded.astype(np.float32)

    @staticmethod
    def _point_in_polygon(point: np.ndarray, polygon: np.ndarray) -> bool:
        """Ray-casting point-in-polygon test."""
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

    def is_on_court(self, foot_point: np.ndarray) -> bool:
        """
        Check if a player's foot point is within the court boundary.

        Uses the asymmetric expanded polygon:
          - Near side: expanded 15% (player margin)
          - Far side: shrunk 5% (reject bystanders behind baseline)
        """
        return self._point_in_polygon(foot_point, self.expanded_polygon)

    def classify_player_side(self, foot_point: np.ndarray) -> str:
        """
        Classify player as 'near' or 'far' using the homography.

        Instead of a simple pixel y-threshold, we project the foot point
        into real-world court coordinates and check against the net position.
        This is more robust because the homography accounts for perspective
        distortion — a pixel-based threshold would be inaccurate for
        the trapezoid-shaped court in end-view.
        """
        court_pos = self._pixel_to_court(foot_point.reshape(1, 2))[0]
        if court_pos[1] < self.net_y_court:
            return "near"
        return "far"

    def get_court_position_meters(self, foot_point: np.ndarray) -> np.ndarray:
        """
        Get a player's position in real-world court coordinates (meters).
        Useful for downstream analysis (movement speed, court coverage, etc.)
        """
        return self._pixel_to_court(foot_point.reshape(1, 2))[0]

    def filter_detections(
        self,
        boxes: np.ndarray,
        confidences: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Filter detections to only those on the court."""
        if len(boxes) == 0:
            return (
                np.empty((0, 4)),
                np.empty((0,)),
                np.empty((0, 2)),
            )

        foot_points = np.column_stack(
            [(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]]
        )

        mask = np.array(
            [self.is_on_court(fp) for fp in foot_points], dtype=bool
        )

        return boxes[mask], confidences[mask], foot_points[mask]

    def get_court_mask(self, frame_shape: tuple) -> np.ndarray:
        """Generate binary mask of the court area for visualization."""
        import cv2

        mask = np.zeros(frame_shape[:2], dtype=np.uint8)
        pts = self.expanded_polygon.astype(np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(mask, [pts], 255)
        return mask

    def _print_info(self):
        """Print diagnostic info about the loaded court geometry."""
        print(f"[Court] Loaded court config")
        print(f"[Court] Frame: {self.frame_w}x{self.frame_h}")
        print(f"[Court] Court: {self.dims['length']}m x {self.dims['width_doubles']}m")
        print(f"[Court] Doubles polygon (px): {self.court_polygon.astype(int).tolist()}")
        print(f"[Court] Singles polygon (px): {self.singles_polygon.astype(int).tolist()}")
        print(f"[Court] Net line y (px): {self.net_y_pixel:.0f}")
        print(f"[Court] Expanded polygon (px): {self.expanded_polygon.astype(int).tolist()}")

        # Sanity check: project known pixel_points back to court coords
        if "pixel_points" in self.config:
            print(f"[Court] Verification — round-trip pixel → court:")
            for name, px in list(self.config["pixel_points"].items())[:4]:
                court_pos = self._pixel_to_court(np.array([px]))[0]
                print(f"  {name}: px={px} → court=({court_pos[0]:.2f}, {court_pos[1]:.2f})m")
