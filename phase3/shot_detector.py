"""
shot_detector.py — Detect individual shot moments within rallies.

A "shot" = the moment a player strikes the shuttle.

Three detection signals:
  1. Shuttle direction reversal — shuttle velocity flips
  2. Wrist angular velocity spike — racquet swing in pose data
  3. Shuttle-player proximity — shuttle enters player's reach zone

Rules:
  - Serves: first 20 frames of rally, wrist spike alone is enough
    (no shuttle reversal exists for serves — shuttle wasn't in play)
  - Rally shots: require 2+ signals agreeing within ±3 frames
  - MIN_SHOT_GAP = 20 frames (~0.67s) between consecutive shots

Usage:
    python shot_detector.py \
        --rallies ../phase2/output/IMG_3525_rallies.json \
        --tracks ../phase1/output/IMG_3525_tracks_players.json \
        --shuttle ../phase2/output/IMG_3525_shuttle_filtered.csv \
        --court ../phase0/court_config.json
"""

import csv
import json
import argparse
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional


# ─── Config ───────────────────────────────────────────────────
FUSION_WINDOW = 3          # frames tolerance for signal agreement
MIN_SHOT_GAP = 20          # minimum frames between shots (~0.67s at 30fps)
CLIP_HALF_WIDTH = 16       # frames before/after contact for clip
SERVE_WINDOW = 20          # first N frames of rally = serve zone

# Shuttle reversal
REVERSAL_MIN_SPEED = 3.0   # px/frame — ignore slow shuttle noise
REVERSAL_SMOOTH = 3        # frames to smooth velocity

# Wrist spike
WRIST_SPIKE_THRESH = 20.0  # degrees/frame — swing threshold
WRIST_SERVE_THRESH = 15.0  # lower threshold for serves (subtler motion)

# Proximity
PROXIMITY_EXPAND = 60      # pixels to expand bbox for racquet reach


@dataclass
class ShotCandidate:
    frame: int
    time_sec: float
    rally_idx: int
    player: str
    is_serve: bool = False
    confidence: float = 0.0
    signals: dict = field(default_factory=dict)
    context: dict = field(default_factory=dict)


class ShotDetector:
    """Detect shot moments within rallies."""

    def __init__(
        self,
        rallies_path: str,
        tracks_path: str,
        shuttle_csv_path: str,
        court_config_path: str,
        fps: int = 30,
    ):
        with open(rallies_path) as f:
            rally_data = json.load(f)
        self.rallies = rally_data.get("rallies", [])

        with open(tracks_path) as f:
            tracks_data = json.load(f)
        self.frames = tracks_data["frames"]
        self.fps = tracks_data["metadata"].get("fps", fps)

        self.shuttle_positions = self._load_shuttle_csv(shuttle_csv_path)

        with open(court_config_path) as f:
            cc = json.load(f)
        self.court_dims = cc["court_dimensions"]
        self.net_y = self.court_dims["net"]

        # Precompute signals
        self.shuttle_velocity = self._compute_shuttle_velocity()
        self.shuttle_reversals = self._detect_shuttle_reversals()
        self.wrist_spikes = self._detect_wrist_spikes()
        self.proximity_events = self._detect_proximity_events()

        print(f"[ShotDetector] {len(self.rallies)} rallies, "
              f"{len(self.frames)} frames, "
              f"{sum(1 for p in self.shuttle_positions if p is not None)} shuttle detections")
        print(f"  Shuttle reversals: {len(self.shuttle_reversals)}")
        print(f"  Wrist spikes: {len(self.wrist_spikes)}")
        print(f"  Proximity events: {len(self.proximity_events)}")

    # ─── Data Loading ─────────────────────────────────────────

    def _load_shuttle_csv(self, csv_path: str) -> list[Optional[np.ndarray]]:
        max_frame = len(self.frames)
        positions = [None] * max_frame

        if not csv_path or not Path(csv_path).exists():
            print(f"[ShotDetector] WARNING: shuttle CSV not found: {csv_path}")
            return positions

        with open(csv_path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                fi = int(row["Frame"])
                vis = int(row["Visibility"])
                if vis == 1 and fi < max_frame:
                    positions[fi] = np.array([float(row["X"]), float(row["Y"])],
                                              dtype=np.float32)
        return positions

    # ─── Signal 1: Shuttle Reversal ───────────────────────────

    def _compute_shuttle_velocity(self) -> list[Optional[np.ndarray]]:
        n = len(self.shuttle_positions)
        velocities = [None] * n

        for i in range(1, n):
            if self.shuttle_positions[i] is not None and self.shuttle_positions[i-1] is not None:
                velocities[i] = self.shuttle_positions[i] - self.shuttle_positions[i-1]

        # Smooth
        smoothed = [None] * n
        half = REVERSAL_SMOOTH
        for i in range(n):
            vels = []
            for j in range(max(0, i - half), min(n, i + half + 1)):
                if velocities[j] is not None:
                    vels.append(velocities[j])
            if vels:
                smoothed[i] = np.mean(vels, axis=0)

        return smoothed

    def _detect_shuttle_reversals(self) -> list[dict]:
        reversals = []
        n = len(self.shuttle_velocity)

        for i in range(1, n):
            v_prev = self.shuttle_velocity[i - 1]
            v_curr = self.shuttle_velocity[i]
            if v_prev is None or v_curr is None:
                continue

            speed_prev = np.linalg.norm(v_prev)
            speed_curr = np.linalg.norm(v_curr)

            if speed_prev < REVERSAL_MIN_SPEED and speed_curr < REVERSAL_MIN_SPEED:
                continue

            dot = np.dot(v_prev, v_curr)
            if dot < 0:
                reversals.append({
                    "frame": i,
                    "speed_before": float(speed_prev),
                    "speed_after": float(speed_curr),
                })

        return reversals

    # ─── Signal 2: Wrist Spike ────────────────────────────────

    def _detect_wrist_spikes(self) -> list[dict]:
        spikes = []
        n = len(self.frames)

        for i in range(1, n):
            frame_curr = self.frames[i]
            frame_prev = self.frames[i - 1]

            for player in frame_curr.get("players", []):
                role = player.get("role", "unknown")
                if role == "unknown":
                    continue

                pose = player.get("pose", {})
                if not pose.get("valid"):
                    continue

                joint_angles = pose.get("joint_angles", {})
                prev_angles = self._get_player_angles(frame_prev, role)
                if prev_angles is None:
                    continue

                ang_vel_max = 0.0
                for joint in ["left_wrist", "right_wrist", "left_elbow",
                              "right_elbow", "left_shoulder", "right_shoulder"]:
                    curr_a = joint_angles.get(joint, 0)
                    prev_a = prev_angles.get(joint, 0)
                    if curr_a > 0 and prev_a > 0:
                        vel = abs(curr_a - prev_a)
                        # Shoulders weighted slightly less
                        if "shoulder" in joint:
                            vel *= 0.8
                        ang_vel_max = max(ang_vel_max, vel)

                # Store all spikes above serve threshold (lower)
                # The fusion logic will decide which threshold to apply
                if ang_vel_max >= WRIST_SERVE_THRESH:
                    spikes.append({
                        "frame": i,
                        "player": role,
                        "angular_vel": float(ang_vel_max),
                    })

        return spikes

    def _get_player_angles(self, frame_data: dict, role: str) -> Optional[dict]:
        for player in frame_data.get("players", []):
            if player.get("role") == role:
                pose = player.get("pose", {})
                if pose.get("valid"):
                    return pose.get("joint_angles", {})
        return None

    # ─── Signal 3: Proximity ──────────────────────────────────

    def _detect_proximity_events(self) -> list[dict]:
        events = []
        n = min(len(self.shuttle_positions), len(self.frames))

        for i in range(n):
            pos = self.shuttle_positions[i]
            if pos is None:
                continue

            for player in self.frames[i].get("players", []):
                role = player.get("role", "unknown")
                if role == "unknown":
                    continue

                bbox = player.get("bbox")
                if bbox is None:
                    continue

                x1 = bbox[0] - PROXIMITY_EXPAND
                y1 = bbox[1] - PROXIMITY_EXPAND
                x2 = bbox[2] + PROXIMITY_EXPAND
                y2 = bbox[3] + PROXIMITY_EXPAND

                if x1 <= pos[0] <= x2 and y1 <= pos[1] <= y2:
                    events.append({
                        "frame": i,
                        "player": role,
                    })

        return events

    # ─── Signal Fusion ────────────────────────────────────────

    def detect_shots(self) -> list[ShotCandidate]:
        all_shots = []

        for rally in self.rallies:
            rally_idx = rally["rally_idx"]
            start_frame = rally["start_frame"]
            end_frame = rally["end_frame"]

            rally_shots = self._detect_shots_in_rally(
                rally_idx, start_frame, end_frame
            )
            all_shots.extend(rally_shots)

        print(f"\n[ShotDetector] Detected {len(all_shots)} shots across "
              f"{len(self.rallies)} rallies")

        return all_shots

    def _detect_shots_in_rally(
        self, rally_idx: int, start: int, end: int,
    ) -> list[ShotCandidate]:
        """Detect shots within a single rally."""

        # ── Step 1: Detect serve (special case) ──
        serve = self._detect_serve(rally_idx, start, end)

        # ── Step 2: Detect rally shots (2+ signals required) ──
        rally_shots = self._detect_rally_shots(rally_idx, start, end)

        # Combine
        all_candidates = []
        if serve:
            all_candidates.append(serve)
        all_candidates.extend(rally_shots)

        # Sort by frame and apply NMS
        all_candidates.sort(key=lambda c: c.frame)
        shots = self._nms(all_candidates)

        # Add context
        for shot in shots:
            shot.context = self._get_shot_context(shot)

        return shots

    def _detect_serve(
        self, rally_idx: int, start: int, end: int,
    ) -> Optional[ShotCandidate]:
        """
        Detect the serve (first shot of a rally).

        Serves are special: no shuttle reversal exists because the shuttle
        wasn't in play. So a wrist spike alone (above serve threshold)
        in the first SERVE_WINDOW frames is enough.
        """
        serve_end = min(start + SERVE_WINDOW, end)

        # Find wrist spikes in serve window
        serve_spikes = [
            s for s in self.wrist_spikes
            if start <= s["frame"] <= serve_end
            and s["angular_vel"] >= WRIST_SERVE_THRESH
        ]

        if not serve_spikes:
            return None

        # Take the strongest spike
        best = max(serve_spikes, key=lambda s: s["angular_vel"])

        # Check if proximity also fires (bonus)
        has_proximity = any(
            p for p in self.proximity_events
            if abs(p["frame"] - best["frame"]) <= FUSION_WINDOW
            and p["player"] == best["player"]
        )

        confidence = 0.70 if has_proximity else 0.55

        return ShotCandidate(
            frame=best["frame"],
            time_sec=best["frame"] / self.fps,
            rally_idx=rally_idx,
            player=best["player"],
            is_serve=True,
            confidence=confidence,
            signals={
                "shuttle_reversal": False,
                "wrist_spike": True,
                "shuttle_proximity": has_proximity,
            },
        )

    def _detect_rally_shots(
        self, rally_idx: int, start: int, end: int,
    ) -> list[ShotCandidate]:
        """
        Detect non-serve rally shots using two passes:

        Pass 1 (ANCHORS): 2+ signals agree → high confidence shots
        Pass 2 (GAP-FILL): wrist spike alone → accepted IF:
          - Strong spike (> WRIST_SPIKE_THRESH)
          - Alternates player from previous shot (near→far→near→far)
          - Gap from previous shot is 15-60 frames (0.5-2.0s at 30fps)
          - Not too many gap-fills between anchors
        """
        rally_start = start + SERVE_WINDOW

        reversals = [r for r in self.shuttle_reversals
                     if rally_start <= r["frame"] <= end]
        spikes = [s for s in self.wrist_spikes
                  if rally_start <= s["frame"] <= end
                  and s["angular_vel"] >= WRIST_SERVE_THRESH]
        proximities = [p for p in self.proximity_events
                       if rally_start <= p["frame"] <= end]

        # ── Pass 1: Anchor shots (2+ signals) ──
        anchors = []
        candidate_frames = set()
        for r in reversals:
            candidate_frames.add(r["frame"])
        for s in spikes:
            if s["angular_vel"] >= WRIST_SPIKE_THRESH:
                candidate_frames.add(s["frame"])
        for p in proximities:
            candidate_frames.add(p["frame"])

        for cf in sorted(candidate_frames):
            signals = {
                "shuttle_reversal": False,
                "wrist_spike": False,
                "shuttle_proximity": False,
            }
            player_votes = {"near": 0, "far": 0}

            for r in reversals:
                if abs(r["frame"] - cf) <= FUSION_WINDOW:
                    signals["shuttle_reversal"] = True
                    break

            for s in spikes:
                if abs(s["frame"] - cf) <= FUSION_WINDOW:
                    signals["wrist_spike"] = True
                    player_votes[s["player"]] += 1
                    break

            for p in proximities:
                if abs(p["frame"] - cf) <= FUSION_WINDOW:
                    signals["shuttle_proximity"] = True
                    player_votes[p["player"]] += 1
                    break

            n_signals = sum(signals.values())
            if n_signals < 2:
                continue

            if player_votes["near"] > player_votes["far"]:
                player = "near"
            elif player_votes["far"] > player_votes["near"]:
                player = "far"
            else:
                player = self._infer_striker(cf)

            confidence = 0.95 if n_signals >= 3 else 0.70

            anchors.append(ShotCandidate(
                frame=cf,
                time_sec=cf / self.fps,
                rally_idx=rally_idx,
                player=player,
                confidence=confidence,
                signals=signals,
            ))

        # NMS on anchors
        anchors = self._nms(anchors)

        # ── Pass 2: Gap-fill with wrist-spike-only (alternation rule) ──
        # Collect all strong wrist spikes not already in anchors
        anchor_frames = {a.frame for a in anchors}
        wrist_candidates = []
        for s in spikes:
            if s["angular_vel"] >= WRIST_SPIKE_THRESH:
                # Not within FUSION_WINDOW of any anchor
                near_anchor = any(abs(s["frame"] - af) <= FUSION_WINDOW
                                  for af in anchor_frames)
                if not near_anchor:
                    wrist_candidates.append(s)

        # Merge anchors + wrist candidates, then apply alternation filter
        all_shots = list(anchors)

        # Sort wrist candidates by angular velocity (strongest first)
        wrist_candidates.sort(key=lambda s: s["angular_vel"], reverse=True)

        for wc in wrist_candidates:
            cf = wc["frame"]
            wc_player = wc["player"]

            # Find previous and next shots relative to this candidate
            prev_shot = None
            next_shot = None
            for s in sorted(all_shots, key=lambda x: x.frame):
                if s.frame < cf:
                    prev_shot = s
                elif s.frame > cf and next_shot is None:
                    next_shot = s

            # Gap check: must be 15-60 frames from nearest shot
            MIN_GAP = 15
            MAX_GAP = 60
            gap_ok = True

            if prev_shot:
                gap = cf - prev_shot.frame
                if gap < MIN_GAP or gap > MAX_GAP:
                    gap_ok = False
                # Alternation: must be different player
                if prev_shot.player == wc_player:
                    gap_ok = False

            if next_shot:
                gap = next_shot.frame - cf
                if gap < MIN_GAP:
                    gap_ok = False
                if next_shot.player == wc_player:
                    gap_ok = False

            if not gap_ok:
                continue

            # Accept as gap-fill shot
            all_shots.append(ShotCandidate(
                frame=cf,
                time_sec=cf / self.fps,
                rally_idx=rally_idx,
                player=wc_player,
                confidence=0.50,
                signals={
                    "shuttle_reversal": False,
                    "wrist_spike": True,
                    "shuttle_proximity": False,
                },
            ))

            # Re-sort after each addition for correct alternation checks
            all_shots.sort(key=lambda x: x.frame)

        # Remove anchors, return only non-serve rally shots
        rally_only = [s for s in all_shots if not s.is_serve]
        return rally_only

    def _infer_striker(self, frame: int) -> str:
        vel = self.shuttle_velocity[frame] if frame < len(self.shuttle_velocity) else None
        if vel is not None:
            if vel[1] < 0:
                return "near"
            else:
                return "far"
        return "near"

    def _nms(self, candidates: list[ShotCandidate]) -> list[ShotCandidate]:
        """Keep best shot within MIN_SHOT_GAP window."""
        if not candidates:
            return []

        candidates.sort(key=lambda c: c.frame)
        kept = []
        for c in candidates:
            if kept and (c.frame - kept[-1].frame) < MIN_SHOT_GAP:
                if c.confidence > kept[-1].confidence:
                    kept[-1] = c
            else:
                kept.append(c)

        return kept

    # ─── Shot Context ─────────────────────────────────────────

    def _get_shot_context(self, shot: ShotCandidate) -> dict:
        context = {}
        fi = shot.frame

        if fi >= len(self.frames):
            return context

        frame_data = self.frames[fi]

        for player in frame_data.get("players", []):
            if player.get("role") != shot.player:
                continue

            pose = player.get("pose", {})
            body_angles = pose.get("body_angles", {})
            joint_angles = pose.get("joint_angles", {})

            context["body_angle"] = body_angles.get("torso_lean", 0.0)
            context["leg_stretch"] = body_angles.get("leg_spread", 0.0)
            context["trunk_flexion"] = body_angles.get("trunk_flexion", 0.0)

            landmarks = pose.get("landmarks_xy", [])
            if landmarks and len(landmarks) > 12:
                # COCO 17: r_wrist=10, r_shoulder=6, l_wrist=9, l_shoulder=5, r_hip=12, l_hip=11
                r_wrist_y    = landmarks[10][1] if len(landmarks) > 10 else 999
                r_shoulder_y = landmarks[6][1]  if len(landmarks) > 6  else 999
                l_wrist_y    = landmarks[9][1]  if len(landmarks) > 9  else 999
                l_shoulder_y = landmarks[5][1]  if len(landmarks) > 5  else 999
                r_hip_y      = landmarks[12][1] if len(landmarks) > 12 else 999
                l_hip_y      = landmarks[11][1] if len(landmarks) > 11 else 999

                min_wrist_y = min(r_wrist_y, l_wrist_y)
                min_shoulder_y = min(r_shoulder_y, l_shoulder_y)
                avg_hip_y = (r_hip_y + l_hip_y) / 2

                if min_wrist_y < min_shoulder_y - 30:
                    context["arm_height"] = "overhead"
                elif min_wrist_y < min_shoulder_y:
                    context["arm_height"] = "above_shoulder"
                elif min_wrist_y < avg_hip_y:
                    context["arm_height"] = "hip_to_shoulder"
                else:
                    context["arm_height"] = "below_hip"

            context["foot_point"] = list(player.get("foot_point", [0, 0]))
            break

        # Shuttle at contact
        if fi < len(self.shuttle_positions) and self.shuttle_positions[fi] is not None:
            pos = self.shuttle_positions[fi]
            context["shuttle_position"] = pos.tolist()

            vel = self.shuttle_velocity[fi] if fi < len(self.shuttle_velocity) else None
            if vel is not None:
                context["shuttle_velocity"] = vel.tolist()
                context["shuttle_speed_px"] = float(np.linalg.norm(vel))

        return context

    # ─── Output ───────────────────────────────────────────────

    def to_json(self, shots: list[ShotCandidate]) -> dict:
        return {
            "metadata": {
                "total_rallies": len(self.rallies),
                "total_shots_detected": len(shots),
                "fps": self.fps,
                "detection_config": {
                    "fusion_window": FUSION_WINDOW,
                    "min_shot_gap": MIN_SHOT_GAP,
                    "serve_window": SERVE_WINDOW,
                    "reversal_min_speed": REVERSAL_MIN_SPEED,
                    "wrist_spike_thresh": WRIST_SPIKE_THRESH,
                    "wrist_serve_thresh": WRIST_SERVE_THRESH,
                    "proximity_expand": PROXIMITY_EXPAND,
                },
            },
            "shots": [
                {
                    "shot_idx": i + 1,
                    "rally_idx": s.rally_idx,
                    "contact_frame": s.frame,
                    "contact_time_sec": round(s.time_sec, 3),
                    "player": s.player,
                    "is_serve": s.is_serve,
                    "confidence": round(s.confidence, 2),
                    "detection_signals": s.signals,
                    "clip_range": [
                        max(0, s.frame - CLIP_HALF_WIDTH),
                        min(len(self.frames) - 1, s.frame + CLIP_HALF_WIDTH),
                    ],
                    "context": {
                        k: round(v, 2) if isinstance(v, float) else v
                        for k, v in s.context.items()
                    },
                }
                for i, s in enumerate(shots)
            ],
        }


def main():
    parser = argparse.ArgumentParser(description="Detect shots within rallies")
    parser.add_argument("--rallies", required=True, help="rallies.json from Phase 2")
    parser.add_argument("--tracks", required=True, help="*_tracks_players.json from Phase 1")
    parser.add_argument("--shuttle", required=True, help="*_shuttle_filtered.csv from Phase 2")
    parser.add_argument("--court", required=True, help="court_config.json from Phase 0")
    parser.add_argument("--output", default="output/shots.json")
    args = parser.parse_args()

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    detector = ShotDetector(
        rallies_path=args.rallies,
        tracks_path=args.tracks,
        shuttle_csv_path=args.shuttle,
        court_config_path=args.court,
    )

    shots = detector.detect_shots()

    # Summary
    print(f"\n{'='*60}")
    print(f"Shot Detection Summary")
    print(f"{'='*60}")

    for rally in detector.rallies:
        ri = rally["rally_idx"]
        rally_shots = [s for s in shots if s.rally_idx == ri]
        start = rally.get("start_sec", rally.get("start_time", 0))
        end = rally.get("end_sec", rally.get("end_time", 0))
        dur = rally.get("duration_sec", rally.get("duration", 0))

        print(f"\n  Rally {ri} ({start:.1f}s - {end:.1f}s, {dur:.1f}s): "
              f"{len(rally_shots)} shots")
        for s in rally_shots:
            serve_tag = " [SERVE]" if s.is_serve else ""
            signals = "+".join(k[:3] for k, v in s.signals.items() if v)
            arm = s.context.get("arm_height", "?")
            print(f"    {s.time_sec:5.2f}s {s.player:4s} "
                  f"conf={s.confidence:.2f} [{signals}] arm={arm}{serve_tag}")

    conf_high = sum(1 for s in shots if s.confidence >= 0.9)
    conf_med = sum(1 for s in shots if 0.5 <= s.confidence < 0.9)
    conf_low = sum(1 for s in shots if s.confidence < 0.5)
    print(f"\n  Confidence: {conf_high} high, {conf_med} medium, {conf_low} low")
    print(f"  Serves: {sum(1 for s in shots if s.is_serve)}")
    print(f"  By player: near={sum(1 for s in shots if s.player=='near')}, "
          f"far={sum(1 for s in shots if s.player=='far')}")

    output = detector.to_json(shots)
    with open(args.output, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n[Output] {args.output} ({len(shots)} shots)")


if __name__ == "__main__":
    main()
