"""
tracker.py — BoT-SORT tracker + shirt-color re-ID for badminton.

BoT-SORT advantages over ByteTrack:
  - Camera motion compensation (GMC) — handles camera shake/pan
  - Better Kalman filter (XYWH instead of XYXY) — smoother predictions
  - Proximity threshold — better spatial association

Plus our shirt-color re-ID for when BoT-SORT still loses a track
(occlusion with coach/bystander on court).
"""

import cv2
import numpy as np
from collections import defaultdict, deque
from typing import Optional
from dataclasses import dataclass, field


@dataclass
class PlayerTrack:
    """Represents a tracked player across frames."""
    track_id: int
    bbox: np.ndarray
    confidence: float
    foot_point: np.ndarray
    role: str = ""


@dataclass
class TrackHistory:
    """Track state with appearance model."""
    side_votes: dict = field(default_factory=lambda: {"near": 0, "far": 0})
    last_seen_frame: int = 0
    frames_seen: int = 0
    assigned_role: Optional[str] = None
    last_bbox: Optional[np.ndarray] = None
    last_foot_point: Optional[np.ndarray] = None
    color_hist: Optional[np.ndarray] = None
    color_update_count: int = 0
    foot_history: deque = field(default_factory=lambda: deque(maxlen=90))


class PlayerTracker:
    """
    BoT-SORT + shirt-color re-ID tracker.

    BoT-SORT handles most tracking. Shirt color re-ID catches
    the remaining edge cases (coach occlusion on court).
    """

    def __init__(
        self,
        track_high_thresh: float = 0.3,
        track_low_thresh: float = 0.05,
        match_thresh: float = 0.7,
        track_buffer: int = 300,
        frame_rate: int = 30,
        proximity_thresh: float = 0.5,
        appearance_thresh: float = 0.25,
        color_match_thresh: float = 0.5,
        # Spatial proximity re-ID: fallback when color re-ID can't run
        # (bbox too small for color histogram). A new track is matched to a
        # lost player of the same side if its foot point is within
        # proximity_reid_dist pixels of the lost player's last known foot point.
        proximity_reid_dist: float = 80.0,  # pixels
        proximity_reid_max_gap: int = 90,   # frames — don't bridge gaps longer than this
        # Spectator filter: exclude stationary people near court boundaries
        # (coaches, line judges, umpires sitting at/behind the baselines).
        # A detection is marked "unknown" if BOTH:
        #   (a) its court_y is within boundary_margin of a baseline, AND
        #   (b) its median foot-point displacement over the last mobility_window
        #       frames is below mobility_threshold pixels.
        # Players inside the court are never filtered by this rule.
        boundary_margin: float = 1.5,    # metres from near/far baseline
        mobility_threshold: float = 20.0, # pixels — below this = stationary
        mobility_window: int = 90,        # rolling window length (frames)
        mobility_min_frames: int = 60,    # history needed before filter activates
    ):
        from argparse import Namespace

        args = Namespace(
            track_high_thresh=track_high_thresh,
            track_low_thresh=track_low_thresh,
            new_track_thresh=track_high_thresh,
            match_thresh=match_thresh,
            track_buffer=track_buffer,
            fuse_score=True,
            mot20=False,
            # BoT-SORT specific
            proximity_thresh=proximity_thresh,
            appearance_thresh=appearance_thresh,
            gmc_method="sparseOptFlow",  # optical flow for camera motion
            with_reid=False,   # using our own color re-ID instead
            model="auto",
        )

        # Try BoT-SORT first, fall back to ByteTrack
        try:
            from ultralytics.trackers.bot_sort import BOTSORT
            self.tracker = BOTSORT(args, frame_rate=frame_rate)
            self.tracker_type = "BOTSORT"
            print(f"[Tracker] BoT-SORT (buffer={track_buffer}, "
                  f"proximity={proximity_thresh}, gmc=sparseOptFlow)")
        except Exception as e:
            print(f"[Tracker] BoT-SORT failed ({e}), falling back to ByteTrack")
            from ultralytics.trackers.byte_tracker import BYTETracker
            self.tracker = BYTETracker(args, frame_rate=frame_rate)
            self.tracker_type = "ByteTrack"
            print(f"[Tracker] ByteTrack (buffer={track_buffer})")

        self.track_histories: dict[int, TrackHistory] = defaultdict(TrackHistory)
        self.frame_idx = 0
        self.color_match_thresh = color_match_thresh

        # Spatial proximity re-ID parameters
        self.proximity_reid_dist    = proximity_reid_dist
        self.proximity_reid_max_gap = proximity_reid_max_gap

        # Spectator filter parameters
        self.boundary_margin    = boundary_margin
        self.mobility_threshold = mobility_threshold
        self.mobility_window    = mobility_window
        self.mobility_min_frames = mobility_min_frames

        # foot_history maxlen must match mobility_window; use a factory that
        # captures the value so all new TrackHistory objects use the right size.
        self._foot_history_factory = lambda: deque(maxlen=self.mobility_window)

        # Re-ID state
        self.id_remap: dict[int, int] = {}
        self.lost_players: dict[str, tuple[int, TrackHistory]] = {}
        self.current_frame: Optional[np.ndarray] = None

    def update(
        self,
        boxes: np.ndarray,
        confidences: np.ndarray,
        foot_points: np.ndarray,
        court_geometry,
        frame_shape: tuple,
        frame: np.ndarray = None,
    ) -> list[PlayerTrack]:
        """Update tracker with BoT-SORT + color re-ID."""
        self.frame_idx += 1
        self.current_frame = frame
        h, w = frame_shape[:2]

        from ultralytics.engine.results import Boxes as UBoxes

        if len(boxes) == 0:
            empty = UBoxes(boxes=np.empty((0, 6)), orig_shape=(h, w))
            if self.tracker_type == "BOTSORT" and frame is not None:
                self.tracker.update(empty, frame)
            else:
                self.tracker.update(empty)
            self._update_lost_players()
            return []

        det_array = np.zeros((len(boxes), 6), dtype=np.float32)
        det_array[:, :4] = boxes
        det_array[:, 4] = confidences
        det_array[:, 5] = 0

        uboxes = UBoxes(boxes=det_array, orig_shape=(h, w))

        # BoT-SORT accepts frame for GMC; ByteTrack doesn't
        if self.tracker_type == "BOTSORT" and frame is not None:
            tracked = self.tracker.update(uboxes, frame)
        else:
            tracked = self.tracker.update(uboxes)

        if len(tracked) == 0:
            self._update_lost_players()
            return []

        players = []
        for row in tracked:
            x1, y1, x2, y2 = row[0], row[1], row[2], row[3]
            raw_tid = int(row[4])
            conf = float(row[5])

            bbox = np.array([x1, y1, x2, y2], dtype=np.float32)
            fp = np.array([(x1 + x2) / 2, y2], dtype=np.float32)
            side = court_geometry.classify_player_side(fp)

            # Color re-ID for new tracks
            if raw_tid not in self.id_remap:
                merged_id = self._try_color_reid(raw_tid, side, bbox)
                if merged_id is not None:
                    self.id_remap[raw_tid] = merged_id
                else:
                    self.id_remap[raw_tid] = raw_tid

            tid = self.id_remap[raw_tid]

            # Update history
            hist = self.track_histories[tid]
            # Ensure foot_history uses the configured window size
            if not isinstance(hist.foot_history, deque) or hist.foot_history.maxlen != self.mobility_window:
                old = list(hist.foot_history)
                hist.foot_history = deque(old, maxlen=self.mobility_window)
            hist.side_votes[side] += 1
            hist.last_seen_frame = self.frame_idx
            hist.frames_seen += 1
            hist.last_bbox = bbox.copy()
            hist.last_foot_point = fp.copy()
            hist.foot_history.append((float(fp[0]), float(fp[1])))

            # Update shirt color periodically
            if frame is not None and hist.frames_seen % 5 == 1:
                new_hist = self._extract_color(frame, bbox)
                if new_hist is not None:
                    if hist.color_hist is None:
                        hist.color_hist = new_hist
                    else:
                        hist.color_hist = 0.7 * hist.color_hist + 0.3 * new_hist
                    hist.color_update_count += 1

            stable_side = max(hist.side_votes, key=hist.side_votes.get)

            # Spectator filter: boundary zone + low mobility → unknown
            if self._is_stationary_spectator(hist, court_geometry, fp):
                if stable_side != "unknown" and hist.frames_seen % 300 == 0:
                    print(f"  [Spectator] Track {tid}: stationary in boundary zone"
                          f" → role overridden to unknown")
                stable_side = "unknown"

            hist.assigned_role = stable_side

            players.append(PlayerTrack(
                track_id=tid,
                bbox=bbox,
                confidence=conf,
                foot_point=fp,
                role=stable_side,
            ))

        players = self._resolve_role_conflicts(players)
        self._update_lost_players()
        return players

    # ─── Shirt Color ──────────────────────────────────────────────

    def _extract_color(self, frame: np.ndarray, bbox: np.ndarray) -> Optional[np.ndarray]:
        """Extract HSV histogram from upper 40% of bbox (shirt region)."""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        bh = y2 - y1
        if bh < 20 or x2 - x1 < 10:
            return None

        shirt = frame[y1:y1 + int(bh * 0.4), x1:x2]
        if shirt.size == 0:
            return None

        hsv = cv2.cvtColor(shirt, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
        return hist.flatten()

    def _compare_color(self, h1: np.ndarray, h2: np.ndarray) -> float:
        """Compare two color histograms. Returns -1 to +1."""
        if h1 is None or h2 is None:
            return 0.0
        return float(cv2.compareHist(
            h1.reshape(-1).astype(np.float32),
            h2.reshape(-1).astype(np.float32),
            cv2.HISTCMP_CORREL,
        ))

    # ─── Re-ID ────────────────────────────────────────────────────

    def _try_color_reid(self, new_raw_id: int, side: str, bbox: np.ndarray) -> Optional[int]:
        """Match new track to lost player by shirt color, with spatial proximity fallback.

        Priority:
          1. Color histogram match (reliable, used when bbox is large enough)
          2. Spatial proximity (fallback for small bboxes where color fails)
        """
        if side not in self.lost_players:
            return None

        lost_tid, lost_hist = self.lost_players[side]

        # Guard: don't bridge gaps longer than the configured maximum
        gap = self.frame_idx - lost_hist.last_seen_frame
        if gap > self.proximity_reid_max_gap:
            return None

        # ── Path 1: color histogram match ──────────────────────────
        if (lost_hist.color_hist is not None
                and lost_hist.color_update_count >= 3
                and self.current_frame is not None):
            new_color = self._extract_color(self.current_frame, bbox)
            if new_color is not None:
                similarity = self._compare_color(lost_hist.color_hist, new_color)
                if similarity >= self.color_match_thresh:
                    print(f"  [Re-ID] Frame {self.frame_idx}: color match! "
                          f"new track → ID {lost_tid} ({side}, sim={similarity:.2f})")
                    self.track_histories[lost_tid] = lost_hist
                    del self.lost_players[side]
                    return lost_tid
                # Color model exists but similarity is too low → don't try proximity
                # (two different people on the same side — color is the stronger signal)
                return None

        # ── Path 2: spatial proximity fallback ─────────────────────
        # Used when the lost track has no reliable color model yet
        # (bbox was too small, or the track disappeared before 3 updates).
        if lost_hist.last_foot_point is not None:
            x1, y1, x2, y2 = bbox
            new_fp = np.array([(x1 + x2) / 2, y2], dtype=np.float32)
            dist = float(np.linalg.norm(new_fp - lost_hist.last_foot_point))
            if dist <= self.proximity_reid_dist:
                print(f"  [Re-ID] Frame {self.frame_idx}: proximity match! "
                      f"new track → ID {lost_tid} ({side}, dist={dist:.1f}px, gap={gap}f)")
                self.track_histories[lost_tid] = lost_hist
                del self.lost_players[side]
                return lost_tid

        return None

    def _update_lost_players(self):
        """Move disappeared tracks with color data to lost pool."""
        active_tids = set()
        for mapped_id in self.id_remap.values():
            hist = self.track_histories.get(mapped_id)
            if hist and hist.last_seen_frame == self.frame_idx:
                active_tids.add(mapped_id)

        for tid, hist in list(self.track_histories.items()):
            if tid in active_tids:
                continue
            if hist.assigned_role is None or hist.assigned_role == "unknown":
                continue
            # Accept tracks into the lost pool even without a color model;
            # the proximity fallback in _try_color_reid will use them.
            # Minimum 5 frames seen to avoid noise detections.
            if hist.frames_seen < 5 or hist.last_foot_point is None:
                continue

            frames_missing = self.frame_idx - hist.last_seen_frame
            role = hist.assigned_role

            if frames_missing >= 15:
                if role not in self.lost_players:
                    self.lost_players[role] = (tid, hist)
                else:
                    existing_tid, existing_hist = self.lost_players[role]
                    # Prefer the track with a color model; otherwise pick by frames_seen
                    has_color = hist.color_hist is not None and hist.color_update_count >= 3
                    existing_has_color = (existing_hist.color_hist is not None
                                          and existing_hist.color_update_count >= 3)
                    if has_color and not existing_has_color:
                        self.lost_players[role] = (tid, hist)
                    elif not has_color and existing_has_color:
                        pass  # keep existing (it has color)
                    elif hist.frames_seen > existing_hist.frames_seen:
                        self.lost_players[role] = (tid, hist)

        for role in list(self.lost_players.keys()):
            _, hist = self.lost_players[role]
            if self.frame_idx - hist.last_seen_frame > 300:
                del self.lost_players[role]

    # ─── Spectator Filter ─────────────────────────────────────────

    def _is_stationary_spectator(
        self, hist: TrackHistory, court_geometry, fp: np.ndarray
    ) -> bool:
        """
        Return True if this track looks like a stationary spectator
        (coach, line judge, umpire) rather than a playing player.

        Requires BOTH conditions to be true:
          1. The foot point is within boundary_margin metres of the near
             or far baseline — spectators always sit at the court edges,
             never in the middle.
          2. The median foot-point displacement over the last
             mobility_window frames is below mobility_threshold pixels —
             spectators barely move.

        Players mid-court are immune (condition 1 fails).
        Players at the baseline who just served/moved satisfy condition 2
        because their recent history still includes the movement.
        """
        if len(hist.foot_history) < self.mobility_min_frames:
            return False

        # Condition 1: boundary zone check
        court_pos = court_geometry._pixel_to_court(fp.reshape(1, 2))[0]
        court_y   = float(court_pos[1])
        court_len = float(court_geometry.dims["length"])  # 13.4 m
        in_boundary_zone = (
            court_y < self.boundary_margin or
            court_y > court_len - self.boundary_margin
        )
        if not in_boundary_zone:
            return False

        # Condition 2: mobility check
        positions  = np.array(hist.foot_history, dtype=np.float32)
        median_pos = np.median(positions, axis=0)
        displacements = np.linalg.norm(positions - median_pos, axis=1)
        return float(np.median(displacements)) < self.mobility_threshold

    # ─── Role Conflicts ───────────────────────────────────────────

    def _resolve_role_conflicts(self, players: list[PlayerTrack]) -> list[PlayerTrack]:
        """One player per role. Most votes wins."""
        if len(players) <= 1:
            return players

        by_role: dict[str, list[PlayerTrack]] = defaultdict(list)
        for p in players:
            by_role[p.role].append(p)

        resolved = []
        assigned_roles = set()

        for role in ["near", "far"]:
            candidates = by_role.get(role, [])
            if not candidates:
                continue

            candidates.sort(
                key=lambda p: self.track_histories[p.track_id].side_votes[role],
                reverse=True,
            )

            winner = candidates[0]
            resolved.append(winner)
            assigned_roles.add(role)

            other_role = "far" if role == "near" else "near"
            for loser in candidates[1:]:
                if other_role not in assigned_roles:
                    loser.role = other_role
                    resolved.append(loser)
                    assigned_roles.add(other_role)
                else:
                    loser.role = "unknown"
                    resolved.append(loser)

        for p in by_role.get("unknown", []):
            resolved.append(p)

        return resolved

    def cleanup_stale_tracks(self, max_age: int = 600):
        """Remove old track histories."""
        stale = [
            tid for tid, hist in self.track_histories.items()
            if self.frame_idx - hist.last_seen_frame > max_age
        ]
        for tid in stale:
            del self.track_histories[tid]
