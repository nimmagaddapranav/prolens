"""
rally_detector.py — Break-first rally segmentation.

Instead of detecting rallies directly, detects BREAKS (predictable),
then everything between breaks is a rally.

Logic:
  1. Smooth the break_score from motion_energy
  2. Find contiguous regions where break_score > threshold
  3. Merge nearby break regions (within merge_gap)
  4. Filter: breaks must be at least min_break_duration
  5. Everything between valid breaks = rally
  6. Filter: rallies must be at least min_rally_duration
  7. Detect server for each rally (who moved first at break→rally transition)
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class Rally:
    """A detected rally segment."""
    rally_idx: int
    start_frame: int
    end_frame: int
    start_sec: float
    end_sec: float
    duration_sec: float = 0.0
    server: str = ""
    server_confidence: float = 0.0
    avg_break_score: float = 0.0  # avg break_score during rally (should be low)
    peak_energy: float = 0.0

    def to_dict(self) -> dict:
        return {
            "rally_idx": self.rally_idx,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "start_sec": round(self.start_sec, 3),
            "end_sec": round(self.end_sec, 3),
            "duration_sec": round(self.duration_sec, 2),
            "server": self.server,
            "server_confidence": round(self.server_confidence, 2),
            "avg_break_score": round(self.avg_break_score, 3),
            "peak_energy": round(self.peak_energy, 3),
        }


@dataclass
class Break:
    """A detected break between rallies."""
    start_frame: int
    end_frame: int
    start_sec: float
    end_sec: float
    duration_sec: float = 0.0
    avg_break_score: float = 0.0


class RallyDetector:
    """
    Dual-channel rally detector.

    Uses state_score from motion energy:
      state_score > 0  → rally (positive = rally signals dominate)
      state_score < 0  → break (negative = break signals dominate)

    Also cross-validates with break_confidence and rally_confidence
    for robust transitions.
    """

    def __init__(
        self,
        fps: int = 30,
        # State score thresholds
        break_threshold: float = -0.05,  # state_score below this = break
        rally_threshold: float = 0.05,   # state_score above this = rally
        # Confidence thresholds for cross-validation
        min_break_confidence: float = 0.15,
        min_rally_confidence: float = 0.10,
        # Duration constraints (seconds)
        min_break_duration: float = 1.5,
        min_rally_duration: float = 1.0,
        # Merge nearby breaks
        break_merge_gap: float = 1.0,
        # Smoothing for state transitions
        transition_smooth: float = 0.3,
        # Serve detection
        serve_lookback_frames: int = 15,
    ):
        self.fps = fps
        self.break_threshold = break_threshold
        self.rally_threshold = rally_threshold
        self.min_break_conf = min_break_confidence
        self.min_rally_conf = min_rally_confidence
        self.min_break_frames = int(min_break_duration * fps)
        self.min_rally_frames = int(min_rally_duration * fps)
        self.merge_gap_frames = int(break_merge_gap * fps)
        self.smooth_window = max(1, int(transition_smooth * fps))
        self.serve_lookback = serve_lookback_frames

    def detect(self, energies: list) -> list[Rally]:
        """
        Detect rallies using dual-channel: state_score + cross-validation.

        A frame is classified as BREAK when:
          state_score < break_threshold AND break_confidence > min_break_conf
        This prevents false breaks when both channels are ambiguous.
        """
        n = len(energies)
        if n == 0:
            return []

        # Extract dual-channel arrays
        state_scores = np.array([e.state_score for e in energies])
        break_conf = np.array([e.break_confidence for e in energies])
        rally_conf = np.array([e.rally_confidence for e in energies])
        timestamps = np.array([e.timestamp_sec for e in energies])
        frame_idxs = np.array([e.frame_idx for e in energies])

        # Smooth state_score for stable transitions
        ss_smooth = self._smooth(state_scores, self.smooth_window)
        bc_smooth = self._smooth(break_conf, self.smooth_window)

        # ─── Step 1: Find break regions (dual condition) ───
        is_break = (ss_smooth < self.break_threshold) & (bc_smooth > self.min_break_conf)
        raw_breaks = self._find_contiguous_regions(is_break)

        print(f"[RallyDetector] Raw break regions: {len(raw_breaks)}")

        # ─── Step 2: Merge nearby breaks ───
        merged_breaks = self._merge_regions(raw_breaks, self.merge_gap_frames)
        print(f"[RallyDetector] After merging (gap<{self.merge_gap_frames/self.fps:.1f}s): {len(merged_breaks)}")

        # ─── Step 3: Filter by duration ───
        valid_breaks = [
            (s, e) for s, e in merged_breaks
            if (e - s) >= self.min_break_frames
        ]
        print(f"[RallyDetector] After min duration filter: {len(valid_breaks)}")

        # Build Break objects
        breaks = []
        for s, e in valid_breaks:
            breaks.append(Break(
                start_frame=int(frame_idxs[s]),
                end_frame=int(frame_idxs[min(e, n - 1)]),
                start_sec=float(timestamps[s]),
                end_sec=float(timestamps[min(e, n - 1)]),
                duration_sec=float(timestamps[min(e, n - 1)] - timestamps[s]),
                avg_break_score=float(np.mean(break_conf[s:e + 1])),
            ))

        # ─── Step 4: Rallies = gaps between breaks ───
        rallies = []
        rally_count = 0

        # Rally before first break
        if valid_breaks and valid_breaks[0][0] > 0:
            rally_end = valid_breaks[0][0] - 1
            if rally_end >= self.min_rally_frames:
                rally_count += 1
                rallies.append(self._build_rally(
                    rally_count, 0, rally_end,
                    state_scores, timestamps, frame_idxs, energies,
                ))

        # Rallies between consecutive breaks
        for i in range(len(valid_breaks) - 1):
            rally_start = valid_breaks[i][1] + 1
            rally_end = valid_breaks[i + 1][0] - 1

            if rally_end - rally_start >= self.min_rally_frames:
                rally_count += 1
                rallies.append(self._build_rally(
                    rally_count, rally_start, rally_end,
                    state_scores, timestamps, frame_idxs, energies,
                ))

        # Rally after last break
        if valid_breaks and valid_breaks[-1][1] < n - 1:
            rally_start = valid_breaks[-1][1] + 1
            rally_end = n - 1
            if rally_end - rally_start >= self.min_rally_frames:
                rally_count += 1
                rallies.append(self._build_rally(
                    rally_count, rally_start, rally_end,
                    state_scores, timestamps, frame_idxs, energies,
                ))

        # Edge case: no breaks found → entire video is one rally
        if not valid_breaks and n >= self.min_rally_frames:
            rally_count += 1
            rallies.append(self._build_rally(
                rally_count, 0, n - 1,
                state_scores, timestamps, frame_idxs, energies,
            ))

        self._print_summary(rallies, breaks)
        return rallies

    def _build_rally(
        self, idx, start, end,
        state_scores, timestamps, frame_idxs, energies,
    ) -> Rally:
        """Build Rally with dual-channel stats and serve detection."""
        rally = Rally(
            rally_idx=idx,
            start_frame=int(frame_idxs[start]),
            end_frame=int(frame_idxs[min(end, len(frame_idxs) - 1)]),
            start_sec=float(timestamps[start]),
            end_sec=float(timestamps[min(end, len(timestamps) - 1)]),
            duration_sec=float(
                timestamps[min(end, len(timestamps) - 1)] - timestamps[start]
            ),
            avg_break_score=float(np.mean(
                [energies[j].break_confidence for j in range(start, min(end+1, len(energies)))]
            )),
            peak_energy=float(np.max(
                [energies[j].rally_confidence for j in range(start, min(end+1, len(energies)))]
            )),
        )

        # ─── Serve detection ───
        # Look at first few frames: who moved first?
        onset_start = start
        onset_end = min(start + self.serve_lookback * 2, end)

        near_motion = []
        far_motion = []
        for i in range(onset_start, onset_end + 1):
            if i < len(energies):
                e = energies[i]
                near_motion.append(e.near_court_disp)
                far_motion.append(e.far_court_disp)

        if near_motion and far_motion:
            near_arr = np.array(near_motion)
            far_arr = np.array(far_motion)

            # Find first frame where each player's displacement exceeds threshold
            serve_disp_thresh = 0.02  # m/frame
            near_onset = self._find_onset(near_arr, serve_disp_thresh)
            far_onset = self._find_onset(far_arr, serve_disp_thresh)

            # Also check arm-raised (pre-serve indicator)
            near_arm = any(
                energies[i].near_arm_raised
                for i in range(max(0, start - self.serve_lookback), min(start + 5, len(energies)))
            )
            far_arm = any(
                energies[i].far_arm_raised
                for i in range(max(0, start - self.serve_lookback), min(start + 5, len(energies)))
            )

            if near_arm and not far_arm:
                rally.server = "near"
                rally.server_confidence = 0.8
            elif far_arm and not near_arm:
                rally.server = "far"
                rally.server_confidence = 0.8
            elif near_onset is not None and far_onset is not None:
                if near_onset < far_onset:
                    rally.server = "near"
                    rally.server_confidence = min(0.9, (far_onset - near_onset) / self.fps)
                elif far_onset < near_onset:
                    rally.server = "far"
                    rally.server_confidence = min(0.9, (near_onset - far_onset) / self.fps)
                else:
                    # Simultaneous
                    rally.server = "near" if np.sum(near_arr) > np.sum(far_arr) else "far"
                    rally.server_confidence = 0.3
            elif near_onset is not None:
                rally.server = "near"
                rally.server_confidence = 0.6
            elif far_onset is not None:
                rally.server = "far"
                rally.server_confidence = 0.6
            else:
                rally.server = "unknown"
                rally.server_confidence = 0.0

        return rally

    @staticmethod
    def _find_contiguous_regions(mask: np.ndarray) -> list[tuple[int, int]]:
        """Find start/end indices of contiguous True regions."""
        regions = []
        in_region = False
        start = 0
        for i in range(len(mask)):
            if mask[i] and not in_region:
                start = i
                in_region = True
            elif not mask[i] and in_region:
                regions.append((start, i - 1))
                in_region = False
        if in_region:
            regions.append((start, len(mask) - 1))
        return regions

    @staticmethod
    def _merge_regions(
        regions: list[tuple[int, int]], max_gap: int
    ) -> list[tuple[int, int]]:
        """Merge regions that are within max_gap frames of each other."""
        if not regions:
            return []
        merged = [regions[0]]
        for s, e in regions[1:]:
            prev_s, prev_e = merged[-1]
            if s - prev_e <= max_gap:
                merged[-1] = (prev_s, e)
            else:
                merged.append((s, e))
        return merged

    @staticmethod
    def _find_onset(signal: np.ndarray, threshold: float) -> Optional[int]:
        above = np.where(signal > threshold)[0]
        return int(above[0]) if len(above) > 0 else None

    @staticmethod
    def _smooth(signal: np.ndarray, window: int) -> np.ndarray:
        if window <= 1:
            return signal
        kernel = np.ones(window) / window
        padded = np.pad(signal, (window - 1, 0), mode="edge")
        return np.convolve(padded, kernel, mode="valid")

    def _print_summary(self, rallies: list[Rally], breaks: list[Break]):
        print(f"\n[RallyDetector] Detected {len(breaks)} breaks, {len(rallies)} rallies")

        if breaks:
            print(f"\n  Breaks:")
            print(f"  {'#':>3}  {'Start':>8}  {'End':>8}  {'Duration':>8}  {'Avg Score':>9}")
            print(f"  " + "-" * 42)
            for i, b in enumerate(breaks):
                print(
                    f"  {i+1:3d}  {self._fmt(b.start_sec):>8}  "
                    f"{self._fmt(b.end_sec):>8}  {b.duration_sec:7.1f}s  "
                    f"{b.avg_break_score:9.3f}"
                )

        if rallies:
            print(f"\n  Rallies:")
            print(
                f"  {'#':>3}  {'Start':>8}  {'End':>8}  {'Duration':>8}  "
                f"{'Server':>7}  {'Conf':>5}"
            )
            print(f"  " + "-" * 55)
            for r in rallies:
                print(
                    f"  {r.rally_idx:3d}  {self._fmt(r.start_sec):>8}  "
                    f"{self._fmt(r.end_sec):>8}  {r.duration_sec:7.1f}s  "
                    f"{r.server:>7}  {r.server_confidence:5.2f}"
                )

            total_rally = sum(r.duration_sec for r in rallies)
            total_break = sum(b.duration_sec for b in breaks)
            total_time = total_rally + total_break
            if total_time > 0:
                print(f"\n  Rally time: {total_rally:.1f}s ({100*total_rally/total_time:.0f}%)")
                print(f"  Break time: {total_break:.1f}s ({100*total_break/total_time:.0f}%)")

            near_s = sum(1 for r in rallies if r.server == "near")
            far_s = sum(1 for r in rallies if r.server == "far")
            print(f"  Serves: near={near_s}, far={far_s}")

    @staticmethod
    def _fmt(seconds: float) -> str:
        m = int(seconds // 60)
        s = seconds % 60
        return f"{m}:{s:05.2f}"
