"""
rally_detector.py — State-machine rally segmentation from motion energy.

States:
    BREAK  → both players mostly still (between points)
    SERVE  → one player initiates motion after stillness (transitional)
    RALLY  → active play (high energy from at least one player)

Transitions:
    BREAK → SERVE:  energy rises above serve_threshold after min_break_duration
    SERVE → RALLY:  energy stays above rally_threshold for serve_confirm_frames
    RALLY → BREAK:  energy drops below break_threshold for min_still_duration
    SERVE → BREAK:  energy drops back (false start / walk around)

Also determines who served each rally based on which player's energy
spiked first at the BREAK→SERVE transition.
"""

import numpy as np
from enum import Enum
from dataclasses import dataclass, field
from typing import Optional


class State(Enum):
    BREAK = "break"
    SERVE = "serve"
    RALLY = "rally"


@dataclass
class Rally:
    """A detected rally segment."""

    rally_idx: int
    start_frame: int
    end_frame: int
    start_sec: float
    end_sec: float
    duration_sec: float = 0.0
    server: str = ""             # "near" or "far"
    server_confidence: float = 0.0
    avg_near_energy: float = 0.0
    avg_far_energy: float = 0.0
    peak_match_energy: float = 0.0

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
            "avg_near_energy": round(self.avg_near_energy, 3),
            "avg_far_energy": round(self.avg_far_energy, 3),
            "peak_match_energy": round(self.peak_match_energy, 3),
        }


class RallyDetector:
    """
    State-machine rally detector.

    Operates on the motion energy time series from MotionEnergyComputer.
    """

    def __init__(
        self,
        fps: int = 30,
        # Energy thresholds (0-1 scale)
        serve_threshold: float = 0.08,
        rally_threshold: float = 0.06,
        break_threshold: float = 0.03,
        # Duration constraints (seconds)
        min_break_duration: float = 1.5,
        min_rally_duration: float = 1.0,
        min_still_duration: float = 1.0,
        serve_confirm_duration: float = 0.5,
        # Serve detection lookback
        serve_lookback_frames: int = 15,
    ):
        """
        Args:
            fps: video frame rate
            serve_threshold: energy above this triggers BREAK→SERVE
            rally_threshold: sustained energy above this confirms rally
            break_threshold: energy below this for min_still → rally ends
            min_break_duration: minimum break between rallies (seconds)
            min_rally_duration: ignore rallies shorter than this
            min_still_duration: both players still this long → rally end
            serve_confirm_duration: energy must stay up this long to confirm serve→rally
            serve_lookback_frames: frames to look back for serve detection
        """
        self.fps = fps
        self.serve_threshold = serve_threshold
        self.rally_threshold = rally_threshold
        self.break_threshold = break_threshold
        self.min_break_frames = int(min_break_duration * fps)
        self.min_rally_frames = int(min_rally_duration * fps)
        self.min_still_frames = int(min_still_duration * fps)
        self.serve_confirm_frames = int(serve_confirm_duration * fps)
        self.serve_lookback = serve_lookback_frames

    def detect(self, energies: list) -> list[Rally]:
        """
        Run rally detection on motion energy data.

        Args:
            energies: list of FrameMotion objects from MotionEnergyComputer

        Returns:
            List of Rally objects with timestamps and server info
        """
        n = len(energies)
        if n == 0:
            return []

        # Extract arrays for efficient processing
        match_e = np.array([e.match_energy for e in energies])
        near_e = np.array([e.near_energy for e in energies])
        far_e = np.array([e.far_energy for e in energies])
        both_at_base = np.array([e.both_at_base for e in energies])
        timestamps = np.array([e.timestamp_sec for e in energies])
        frame_idxs = np.array([e.frame_idx for e in energies])

        # Apply additional smoothing for state transitions
        match_smooth = self._smooth(match_e, window=int(self.fps * 0.3))

        # Smooth both_at_base (require sustained presence at base)
        base_smooth = self._smooth(
            both_at_base.astype(float), window=int(self.fps * 0.5)
        ) > 0.6

        # ─── State machine ───
        state = State.BREAK
        rallies = []
        rally_count = 0

        # Tracking variables
        break_start = 0
        serve_start = -1
        rally_start = -1
        still_counter = 0
        base_counter = 0         # consecutive frames with both at base
        serve_confirm_counter = 0

        for i in range(n):
            e = match_smooth[i]
            at_base = bool(base_smooth[i])

            if state == State.BREAK:
                frames_in_break = i - break_start

                if (
                    e > self.serve_threshold
                    and frames_in_break >= self.min_break_frames
                    and not at_base  # don't trigger serve if both at base
                ):
                    # Transition to SERVE
                    state = State.SERVE
                    serve_start = i
                    serve_confirm_counter = 0

            elif state == State.SERVE:
                if e > self.rally_threshold:
                    serve_confirm_counter += 1
                else:
                    serve_confirm_counter = max(0, serve_confirm_counter - 2)

                if serve_confirm_counter >= self.serve_confirm_frames:
                    # Confirmed: transition to RALLY
                    state = State.RALLY
                    rally_start = serve_start
                    still_counter = 0
                    base_counter = 0

                elif i - serve_start > self.fps * 3:
                    # Timeout: false start
                    state = State.BREAK
                    break_start = i

                elif at_base:
                    # Both returned to base — false start
                    state = State.BREAK
                    break_start = i

            elif state == State.RALLY:
                if e < self.break_threshold:
                    still_counter += 1
                else:
                    still_counter = 0

                # Both at base = very strong end-of-rally signal
                if at_base:
                    base_counter += 1
                else:
                    base_counter = 0

                # Rally ends if: energy drops for min_still OR
                # both players return to base positions for ~0.5s
                rally_ended = (
                    still_counter >= self.min_still_frames
                    or base_counter >= int(self.fps * 0.5)
                )

                if rally_ended:
                    # Actual end is before the stillness/base period
                    rewind = min(
                        still_counter, base_counter
                    ) if base_counter > 0 else still_counter
                    rally_end = max(rally_start + 1, i - rewind)

                    if rally_end - rally_start >= self.min_rally_frames:
                        rally_count += 1
                        rally = self._build_rally(
                            rally_count,
                            rally_start,
                            rally_end,
                            near_e,
                            far_e,
                            match_e,
                            timestamps,
                            frame_idxs,
                        )
                        rallies.append(rally)

                    state = State.BREAK
                    break_start = i

        # Handle case where video ends during a rally
        if state == State.RALLY:
            rally_end = n - 1
            if rally_end - rally_start >= self.min_rally_frames:
                rally_count += 1
                rally = self._build_rally(
                    rally_count,
                    rally_start,
                    rally_end,
                    near_e,
                    far_e,
                    match_e,
                    timestamps,
                    frame_idxs,
                )
                rallies.append(rally)

        self._print_summary(rallies)
        return rallies

    def _build_rally(
        self,
        idx: int,
        start: int,
        end: int,
        near_e: np.ndarray,
        far_e: np.ndarray,
        match_e: np.ndarray,
        timestamps: np.ndarray,
        frame_idxs: np.ndarray,
    ) -> Rally:
        """Build a Rally object with computed stats."""
        rally = Rally(
            rally_idx=idx,
            start_frame=int(frame_idxs[start]),
            end_frame=int(frame_idxs[end]),
            start_sec=float(timestamps[start]),
            end_sec=float(timestamps[end]),
            duration_sec=float(timestamps[end] - timestamps[start]),
            avg_near_energy=float(np.mean(near_e[start:end + 1])),
            avg_far_energy=float(np.mean(far_e[start:end + 1])),
            peak_match_energy=float(np.max(match_e[start:end + 1])),
        )

        # ─── Serve detection ───
        # Look at the first few frames of the rally: who moved first?
        lookback_start = max(0, start - self.serve_lookback)
        window = slice(lookback_start, start + self.serve_lookback)

        near_onset = near_e[window]
        far_onset = far_e[window]

        # Find the frame where each player's energy first exceeds serve threshold
        near_first = self._find_onset(near_onset, self.serve_threshold * 0.7)
        far_first = self._find_onset(far_onset, self.serve_threshold * 0.7)

        if near_first is not None and far_first is not None:
            if near_first < far_first:
                rally.server = "near"
                rally.server_confidence = min(
                    1.0, (far_first - near_first) / self.fps
                )
            elif far_first < near_first:
                rally.server = "far"
                rally.server_confidence = min(
                    1.0, (near_first - far_first) / self.fps
                )
            else:
                # Simultaneous — use who had higher energy in onset window
                near_sum = float(np.sum(near_onset[:self.serve_lookback]))
                far_sum = float(np.sum(far_onset[:self.serve_lookback]))
                rally.server = "near" if near_sum > far_sum else "far"
                rally.server_confidence = 0.3  # low confidence
        elif near_first is not None:
            rally.server = "near"
            rally.server_confidence = 0.7
        elif far_first is not None:
            rally.server = "far"
            rally.server_confidence = 0.7
        else:
            # Can't determine
            rally.server = "unknown"
            rally.server_confidence = 0.0

        return rally

    @staticmethod
    def _find_onset(
        signal: np.ndarray, threshold: float
    ) -> Optional[int]:
        """Find the first frame index where signal exceeds threshold."""
        above = np.where(signal > threshold)[0]
        if len(above) > 0:
            return int(above[0])
        return None

    @staticmethod
    def _smooth(signal: np.ndarray, window: int) -> np.ndarray:
        """Causal moving average."""
        if window <= 1:
            return signal
        kernel = np.ones(window) / window
        padded = np.pad(signal, (window - 1, 0), mode="edge")
        return np.convolve(padded, kernel, mode="valid")

    def _print_summary(self, rallies: list[Rally]):
        """Print rally detection summary."""
        print(f"\n[RallyDetector] Found {len(rallies)} rallies")
        print("-" * 65)
        print(
            f"  {'#':>3}  {'Start':>8}  {'End':>8}  {'Duration':>8}  "
            f"{'Server':>7}  {'Conf':>5}  {'Peak E':>6}"
        )
        print("-" * 65)
        for r in rallies:
            start_str = self._fmt_time(r.start_sec)
            end_str = self._fmt_time(r.end_sec)
            print(
                f"  {r.rally_idx:3d}  {start_str:>8}  {end_str:>8}  "
                f"{r.duration_sec:7.1f}s  {r.server:>7}  "
                f"{r.server_confidence:5.2f}  {r.peak_match_energy:6.3f}"
            )

        if rallies:
            total_rally = sum(r.duration_sec for r in rallies)
            total_time = rallies[-1].end_sec - rallies[0].start_sec
            print("-" * 65)
            print(
                f"  Total rally time: {total_rally:.1f}s / "
                f"{total_time:.1f}s ({100*total_rally/max(total_time,1):.0f}%)"
            )
            near_serves = sum(1 for r in rallies if r.server == "near")
            far_serves = sum(1 for r in rallies if r.server == "far")
            print(
                f"  Serves: near={near_serves}, far={far_serves}"
            )

    @staticmethod
    def _fmt_time(seconds: float) -> str:
        """Format seconds as M:SS.s"""
        m = int(seconds // 60)
        s = seconds % 60
        return f"{m}:{s:05.2f}"
