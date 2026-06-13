"""
rule_classifier.py — Rule-based shot classifier (no ML needed).

Classifies shots using:
  - Player court position (net / mid / back)
  - Arm height at contact (overhead / above_shoulder / hip_to_shoulder / below_hip)
  - Shuttle trajectory (upward / flat / downward / steep_down)
  - Shuttle speed (slow / medium / fast)
  - Body angle (lean degree)
  - Whether it's a serve (first shot of rally)

Used as:
  1. Immediate classifier (before V-JEPA 2 training data exists)
  2. Fallback when V-JEPA 2 confidence is low
  3. Pre-labeler to bootstrap labeling (suggest labels in ShotLabeler UI)

Usage:
    python rule_classifier.py \
        --shots output/shots.json \
        --tracks ../phase1/output/IMG_3525_tracks_players.json \
        --shuttle ../phase2/output/IMG_3525_shuttle_filtered.csv \
        --court ../phase0/court_config.json \
        --output output/shots_rule_classified.json
"""

import csv
import json
import argparse
import numpy as np
from pathlib import Path
from typing import Optional


# ─── Shot type definitions ─────────────────────────────────────
SHOT_TYPES = {
    # Serves
    "short_serve":      {"category": "serve",    "description": "Low, short trajectory to front service box"},
    "long_serve":       {"category": "serve",    "description": "High arc, deep to backcourt"},
    "flick_serve":      {"category": "serve",    "description": "Deceptive quick wrist flick to backcourt"},
    # Overhead
    "clear_defensive":  {"category": "overhead", "description": "High arc to backcourt, buying time"},
    "clear_attacking":  {"category": "overhead", "description": "Flat, fast to backcourt, pressing"},
    "smash":            {"category": "overhead", "description": "Steep downward, maximum power"},
    "drop_shot":        {"category": "overhead", "description": "Gentle from backcourt, lands near net"},
    # Net
    "net_drop":         {"category": "net",      "description": "Soft touch, tumbles over net"},
    "net_kill":         {"category": "net",      "description": "Fast downward push at net"},
    "net_lift":         {"category": "net",      "description": "From net, high to backcourt"},
    # Mid-court
    "drive_forehand":   {"category": "midcourt", "description": "Flat, fast, forehand side"},
    "drive_backhand":   {"category": "midcourt", "description": "Flat, fast, backhand side"},
    "cross_drop":       {"category": "midcourt", "description": "Angled drop, cross-court trajectory"},
    # Defense
    "lift_defensive":   {"category": "defense",  "description": "From low position, high to backcourt"},
}


class RuleClassifier:
    """
    Rule-based badminton shot classifier.

    Decision tree using court position, arm height,
    shuttle trajectory, and speed.
    """

    def __init__(self, court_config_path: str, shuttle_csv_path: str = None):
        with open(court_config_path) as f:
            cc = json.load(f)

        self.court_dims = cc["court_dimensions"]
        self.net_y = self.court_dims["net"]  # 6.7m
        court_l = self.court_dims["length"]  # 13.4m

        # Court zone thresholds (meters from near baseline)
        self.near_zones = {
            "backcourt": (0, 3.4),
            "midcourt": (3.4, 5.4),
            "frontcourt": (5.4, self.net_y),
        }
        self.far_zones = {
            "frontcourt": (self.net_y, 8.0),
            "midcourt": (8.0, 10.0),
            "backcourt": (10.0, court_l),
        }

        # Load shuttle positions for trajectory analysis
        self.shuttle_positions = None
        if shuttle_csv_path and Path(shuttle_csv_path).exists():
            self.shuttle_positions = self._load_shuttle(shuttle_csv_path)

        # Speed thresholds (px/frame)
        self.SPEED_SLOW = 5.0
        self.SPEED_FAST = 15.0

    def _load_shuttle(self, csv_path: str) -> dict:
        """Load shuttle positions indexed by frame."""
        positions = {}
        with open(csv_path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                fi = int(row["Frame"])
                if int(row["Visibility"]) == 1:
                    positions[fi] = np.array([float(row["X"]), float(row["Y"])])
        return positions

    def classify_shot(self, shot: dict) -> dict:
        """
        Classify a single shot.

        Args:
            shot: shot dict from shots.json

        Returns:
            dict with prediction, confidence, and reasoning
        """
        ctx = shot.get("context", {})
        is_serve = shot.get("is_serve", False)
        player = shot.get("player", "near")
        contact_frame = shot.get("contact_frame", 0)

        arm_height = ctx.get("arm_height", "hip_to_shoulder")
        body_angle = abs(ctx.get("body_angle", 0))
        shuttle_speed = ctx.get("shuttle_speed_px", 0)
        shuttle_vel = ctx.get("shuttle_velocity", [0, 0])

        # Shuttle trajectory direction
        traj = self._classify_trajectory(shuttle_vel)

        # Shuttle speed category
        if shuttle_speed < self.SPEED_SLOW:
            speed_cat = "slow"
        elif shuttle_speed > self.SPEED_FAST:
            speed_cat = "fast"
        else:
            speed_cat = "medium"

        # ── Post-contact trajectory (where does shuttle go after this shot?) ──
        post_traj = self._get_post_contact_trajectory(contact_frame)

        # ── Classify ──
        if is_serve:
            return self._classify_serve(
                arm_height, speed_cat, post_traj, shuttle_speed
            )
        else:
            return self._classify_rally_shot(
                arm_height, body_angle, speed_cat, traj,
                post_traj, shuttle_speed, player
            )

    def _classify_trajectory(self, velocity: list) -> str:
        """Classify shuttle trajectory from velocity vector."""
        if not velocity or (velocity[0] == 0 and velocity[1] == 0):
            return "unknown"

        vx, vy = velocity
        speed = (vx**2 + vy**2)**0.5
        if speed < 1.0:
            return "unknown"

        # In pixel coords: negative vy = upward in frame
        # Angle from horizontal
        angle = np.degrees(np.arctan2(-vy, abs(vx)))

        if angle > 30:
            return "upward"
        elif angle > -10:
            return "flat"
        elif angle > -45:
            return "downward"
        else:
            return "steep_down"

    def _get_post_contact_trajectory(self, contact_frame: int, lookahead: int = 10) -> str:
        """Analyze shuttle trajectory AFTER the contact frame."""
        if self.shuttle_positions is None:
            return "unknown"

        positions = []
        for fi in range(contact_frame + 1, contact_frame + lookahead + 1):
            if fi in self.shuttle_positions:
                positions.append(self.shuttle_positions[fi])

        if len(positions) < 3:
            return "unknown"

        # Net vertical direction
        start_y = positions[0][1]
        end_y = positions[-1][1]
        dy = end_y - start_y  # positive = moving down in frame

        # Net horizontal displacement
        start_x = positions[0][0]
        end_x = positions[-1][0]

        total_dist = np.linalg.norm(np.array(positions[-1]) - np.array(positions[0]))
        if total_dist < 5:
            return "unknown"

        # Vertical to horizontal ratio
        vert_ratio = abs(dy) / max(total_dist, 1)

        if dy < -20 and vert_ratio > 0.3:
            return "upward"       # shuttle going up in frame
        elif dy > 20 and vert_ratio > 0.5:
            return "steep_down"   # shuttle going steeply down
        elif dy > 10:
            return "downward"     # shuttle going moderately down
        else:
            return "flat"

    def _classify_serve(self, arm_height, speed_cat, post_traj, speed) -> dict:
        """Classify serve type."""
        # Short serve: low arm, slow, short trajectory
        if speed_cat == "slow" and post_traj in ("flat", "downward", "unknown"):
            return {
                "prediction": "short_serve",
                "confidence": 0.65,
                "reasoning": f"Serve: speed={speed_cat}, trajectory={post_traj}",
            }

        # Long serve: high trajectory
        if post_traj == "upward":
            return {
                "prediction": "long_serve",
                "confidence": 0.60,
                "reasoning": f"Serve: upward trajectory, speed={speed_cat}",
            }

        # Flick serve: medium speed with deceptive wrist
        if speed_cat == "medium" and arm_height in ("hip_to_shoulder", "above_shoulder"):
            return {
                "prediction": "flick_serve",
                "confidence": 0.45,
                "reasoning": f"Serve: medium speed, arm={arm_height} (possible flick)",
            }

        # Default: short serve
        return {
            "prediction": "short_serve",
            "confidence": 0.40,
            "reasoning": f"Serve: default (speed={speed_cat}, arm={arm_height})",
        }

    def _classify_rally_shot(
        self, arm_height, body_angle, speed_cat, traj, post_traj, speed, player,
    ) -> dict:
        """Classify non-serve rally shot."""

        # ── Overhead shots (arm above shoulder) ──
        if arm_height in ("overhead", "above_shoulder"):

            # Smash: steep downward + fast
            if post_traj == "steep_down" and speed_cat == "fast":
                return {
                    "prediction": "smash",
                    "confidence": 0.80,
                    "reasoning": f"Overhead + steep_down + fast",
                }

            # Drop shot: gentle downward + slow from overhead
            if speed_cat == "slow" and post_traj in ("downward", "flat"):
                return {
                    "prediction": "drop_shot",
                    "confidence": 0.65,
                    "reasoning": f"Overhead + slow + gentle downward",
                }

            # Attacking clear: flat + fast + overhead
            if speed_cat == "fast" and post_traj in ("flat", "upward"):
                return {
                    "prediction": "clear_attacking",
                    "confidence": 0.65,
                    "reasoning": f"Overhead + fast + flat/upward trajectory",
                }

            # Defensive clear: upward arc + overhead
            if post_traj == "upward":
                return {
                    "prediction": "clear_defensive",
                    "confidence": 0.60,
                    "reasoning": f"Overhead + upward arc (buying time)",
                }

            # Default overhead
            return {
                "prediction": "clear_defensive",
                "confidence": 0.40,
                "reasoning": f"Overhead default (arm={arm_height}, speed={speed_cat})",
            }

        # ── Low body angle = defensive / lunge ──
        if body_angle > 40 or arm_height == "below_hip":

            # Defensive lift from deep lunge
            if post_traj == "upward":
                return {
                    "prediction": "lift_defensive",
                    "confidence": 0.70,
                    "reasoning": f"Deep lean ({body_angle:.0f}°) + upward = defensive lift",
                }

            # Net drop from low position
            if speed_cat == "slow" and post_traj in ("downward", "flat"):
                return {
                    "prediction": "net_drop",
                    "confidence": 0.55,
                    "reasoning": f"Low position + slow + downward",
                }

        # ── Mid-height shots ──

        # Net kill: fast downward at mid height
        if speed_cat == "fast" and post_traj in ("steep_down", "downward"):
            if arm_height == "hip_to_shoulder":
                return {
                    "prediction": "net_kill",
                    "confidence": 0.55,
                    "reasoning": f"Mid-height + fast + downward = net kill",
                }

        # Drive: flat + fast
        if speed_cat in ("fast", "medium") and post_traj == "flat":
            return {
                "prediction": "drive_forehand",
                "confidence": 0.50,
                "reasoning": f"Mid-height + fast/medium + flat = drive",
            }

        # Net lift: from low/mid, upward
        if post_traj == "upward" and arm_height in ("hip_to_shoulder", "below_hip"):
            return {
                "prediction": "net_lift",
                "confidence": 0.55,
                "reasoning": f"Low/mid arm + upward trajectory = net lift",
            }

        # Cross drop: slow + angled
        if speed_cat == "slow":
            return {
                "prediction": "cross_drop",
                "confidence": 0.40,
                "reasoning": f"Slow shot, arm={arm_height}, traj={post_traj}",
            }

        # Default: drive
        return {
            "prediction": "drive_forehand",
            "confidence": 0.30,
            "reasoning": f"Default (arm={arm_height}, speed={speed_cat}, traj={post_traj})",
        }

    def classify_all(self, shots_path: str, output_path: str = None) -> list[dict]:
        """Classify all shots in a shots.json file."""
        with open(shots_path) as f:
            shots_data = json.load(f)

        results = []
        for shot in shots_data["shots"]:
            classification = self.classify_shot(shot)

            result = {
                **shot,
                "rule_classification": classification,
            }
            results.append(result)

        # Print summary
        print(f"\n[RuleClassifier] Classified {len(results)} shots")
        type_counts = {}
        for r in results:
            t = r["rule_classification"]["prediction"]
            type_counts[t] = type_counts.get(t, 0) + 1

        for t, count in sorted(type_counts.items(), key=lambda x: -x[1]):
            desc = SHOT_TYPES[t]["description"]
            print(f"  {t:20s}: {count:3d}  — {desc}")

        # Save
        if output_path:
            output = {
                "metadata": shots_data["metadata"],
                "classifier": "rule_based",
                "shot_types": SHOT_TYPES,
                "shots": results,
            }
            with open(output_path, "w") as f:
                json.dump(output, f, indent=2)
            print(f"\n[Output] {output_path}")

        return results


def main():
    parser = argparse.ArgumentParser(description="Rule-based shot classifier")
    parser.add_argument("--shots", required=True, help="shots.json from shot_detector")
    parser.add_argument("--court", required=True, help="court_config.json")
    parser.add_argument("--shuttle", default=None, help="shuttle_filtered.csv for trajectory")
    parser.add_argument("--output", default="output/shots_rule_classified.json")
    args = parser.parse_args()

    classifier = RuleClassifier(
        court_config_path=args.court,
        shuttle_csv_path=args.shuttle,
    )

    classifier.classify_all(args.shots, args.output)


if __name__ == "__main__":
    main()
