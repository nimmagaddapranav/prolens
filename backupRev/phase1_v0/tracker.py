"""
tracker.py — ByteTrack multi-object tracker + player role assignment.

ByteTrack is ideal for badminton because:
- Two-stage association: high-conf + low-conf matching handles
  moments when a player is partially occluded (e.g., lunging)
- No appearance model needed: with only 2 players on court,
  motion prediction via Kalman filter is sufficient
- Very fast: negligible overhead vs detection
"""

import numpy as np
from collections import defaultdict
from typing import Optional
from dataclasses import dataclass, field


@dataclass
class PlayerTrack:
    """Represents a tracked player across frames."""

    track_id: int
    bbox: np.ndarray  # [x1, y1, x2, y2]
    confidence: float
    foot_point: np.ndarray  # [cx, y2]
    role: str = ""  # 'near' or 'far'


@dataclass
class TrackHistory:
    """Accumulates track data for stable role assignment."""

    side_votes: dict = field(default_factory=lambda: {"near": 0, "far": 0})
    last_seen_frame: int = 0
    assigned_role: Optional[str] = None


class PlayerTracker:
    """
    ByteTrack tracker with badminton-specific player assignment.

    Handles the key challenge: reliably assigning track IDs to
    'near-side' and 'far-side' players throughout the match.
    """

    def __init__(
        self,
        track_high_thresh: float = 0.4,
        track_low_thresh: float = 0.1,
        match_thresh: float = 0.8,
        track_buffer: int = 60,
        frame_rate: int = 30,
    ):
        """
        Args:
            track_high_thresh: confidence threshold for first association
            track_low_thresh: confidence threshold for second association
            match_thresh: IoU threshold for matching
            track_buffer: frames to keep lost tracks alive (2 sec default)
            frame_rate: video FPS (affects track_buffer interpretation)
        """
        from argparse import Namespace
        from ultralytics.trackers.byte_tracker import BYTETracker

        args = Namespace(
            track_high_thresh=track_high_thresh,
            track_low_thresh=track_low_thresh,
            new_track_thresh=track_high_thresh,  # same as high thresh
            match_thresh=match_thresh,
            track_buffer=track_buffer,
            fuse_score=True,
            mot20=False,
        )

        self.tracker = BYTETracker(args, frame_rate=frame_rate)
        self.frame_shape = None  # set on first update
        self.track_histories: dict[int, TrackHistory] = defaultdict(
            TrackHistory
        )
        self.frame_idx = 0

    def update(
        self,
        boxes: np.ndarray,
        confidences: np.ndarray,
        foot_points: np.ndarray,
        court_geometry,
        frame_shape: tuple,
    ) -> list[PlayerTrack]:
        """
        Update tracker with new detections and return tracked players.

        Args:
            boxes: (N, 4) filtered detections [x1, y1, x2, y2]
            confidences: (N,) confidence scores
            foot_points: (N, 2) foot points [cx, y2]
            court_geometry: CourtGeometry instance for side classification
            frame_shape: (H, W, C) for tracker internal scaling

        Returns:
            List of PlayerTrack objects with assigned roles
        """
        self.frame_idx += 1
        h, w = frame_shape[:2]

        if len(boxes) == 0:
            # Still need to call tracker to update internal state
            from ultralytics.engine.results import Boxes as UBoxes

            empty_det = UBoxes(
                boxes=np.empty((0, 6)),
                orig_shape=(h, w),
            )
            self.tracker.update(empty_det)
            return []

        # Build ultralytics Boxes object: [x1, y1, x2, y2, conf, cls]
        from ultralytics.engine.results import Boxes as UBoxes

        det_array = np.zeros((len(boxes), 6), dtype=np.float32)
        det_array[:, :4] = boxes
        det_array[:, 4] = confidences
        det_array[:, 5] = 0  # class = person

        uboxes = UBoxes(boxes=det_array, orig_shape=(h, w))

        # Run tracker — returns numpy array (N, 8):
        # columns: [x1, y1, x2, y2, track_id, score, cls, idx]
        tracked = self.tracker.update(uboxes)

        # Build PlayerTrack results
        players = []

        if len(tracked) == 0:
            return []

        for row in tracked:
            x1, y1, x2, y2 = row[0], row[1], row[2], row[3]
            tid = int(row[4])
            conf = float(row[5])

            bbox = np.array([x1, y1, x2, y2], dtype=np.float32)

            # Compute foot point from tracked bbox
            fp = np.array([(x1 + x2) / 2, y2], dtype=np.float32)

            # Classify side
            side = court_geometry.classify_player_side(fp)

            # Update vote history for stable assignment
            hist = self.track_histories[tid]
            hist.side_votes[side] += 1
            hist.last_seen_frame = self.frame_idx

            # Use majority vote for stable role
            stable_side = max(
                hist.side_votes, key=hist.side_votes.get
            )
            hist.assigned_role = stable_side

            players.append(
                PlayerTrack(
                    track_id=tid,
                    bbox=np.array(bbox, dtype=np.float32),
                    confidence=float(conf),
                    foot_point=fp.astype(np.float32),
                    role=stable_side,
                )
            )

        # Resolve role conflicts: if two tracks claim same side,
        # the one with higher vote ratio wins, other gets reassigned
        players = self._resolve_role_conflicts(players)

        return players

    def _resolve_role_conflicts(
        self, players: list[PlayerTrack]
    ) -> list[PlayerTrack]:
        """
        Ensure at most one player per role (near/far).
        In singles badminton, there's exactly one player per side.
        """
        if len(players) <= 1:
            return players

        # Group by role
        by_role: dict[str, list[PlayerTrack]] = defaultdict(list)
        for p in players:
            by_role[p.role].append(p)

        resolved = []
        assigned_roles = set()

        # For each role, keep the track with the strongest vote history
        for role in ["near", "far"]:
            candidates = by_role.get(role, [])
            if not candidates:
                continue

            # Sort by vote confidence for this role
            candidates.sort(
                key=lambda p: self.track_histories[p.track_id].side_votes[
                    role
                ],
                reverse=True,
            )

            # Winner keeps the role
            winner = candidates[0]
            resolved.append(winner)
            assigned_roles.add(role)

            # Losers get the other role if available
            other_role = "far" if role == "near" else "near"
            for loser in candidates[1:]:
                if other_role not in assigned_roles:
                    loser.role = other_role
                    resolved.append(loser)
                    assigned_roles.add(other_role)
                else:
                    # More than 2 players detected — spectator/umpire leak
                    # Keep as extra but mark role as 'unknown'
                    loser.role = "unknown"
                    resolved.append(loser)

        return resolved

    def cleanup_stale_tracks(self, max_age: int = 300):
        """Remove track histories not seen in max_age frames."""
        stale = [
            tid
            for tid, hist in self.track_histories.items()
            if self.frame_idx - hist.last_seen_frame > max_age
        ]
        for tid in stale:
            del self.track_histories[tid]
