"""
player_filter.py — Filter tracks to one near and one far player per frame.

Strategy
────────
Rather than locking to a single track_id per role across the whole video
(which fails when BoT-SORT loses and re-identifies a player mid-match),
this filter works per-frame:

  For each frame, keep the highest-confidence player classified as "near"
  and the highest-confidence player classified as "far" by court_geometry.
  The "role" field in the per-frame player records is already set by
  court_geometry.classify_player_side() during Phase 1 tracking.

player_config.json is loaded (for interface compatibility) but the track_id
values it contains are ignored — they come from a Phase 0 placeholder
assignment (IDs 0 and 1) that do not match BoT-SORT IDs (start at 1).

Usage:
    python player_filter.py --config player_config.json --tracks *_tracks.json
"""

import json
from pathlib import Path
from typing import Optional


class PlayerFilter:
    """Filters tracking data to one near + one far player per frame."""

    def __init__(self, config_path: str):
        # Load config for interface compatibility; track_id values not used
        with open(config_path) as f:
            self._config = json.load(f)
        self.near_id: Optional[int] = None   # populated after filter_tracks()
        self.far_id:  Optional[int] = None

    def is_player(self, track_id: int) -> bool:
        return track_id in {self.near_id, self.far_id}

    def get_role(self, track_id: int) -> Optional[str]:
        if track_id == self.near_id:
            return "near"
        if track_id == self.far_id:
            return "far"
        return None

    def filter_tracks(self, tracks_path: str) -> dict:
        """
        For each frame keep at most one near and one far player.

        Selection rule per role: the candidate with the highest detection
        confidence is kept.  The near_id / far_id attributes are set to the
        most-seen track_id for each role across the whole video (for logging).
        """
        with open(tracks_path) as f:
            data = json.load(f)

        from collections import Counter
        near_id_votes: Counter = Counter()
        far_id_votes:  Counter = Counter()

        total_entries = 0
        kept_entries  = 0

        for frame in data["frames"]:
            total_entries += len(frame.get("players", []))

            near_candidates = [p for p in frame.get("players", []) if p.get("role") == "near"]
            far_candidates  = [p for p in frame.get("players", []) if p.get("role") == "far"]

            # Pick the highest-confidence player for each role
            best_near = max(near_candidates, key=lambda p: p.get("confidence", 0.0), default=None)
            best_far  = max(far_candidates,  key=lambda p: p.get("confidence", 0.0), default=None)

            kept = []
            if best_near is not None:
                best_near["role"] = "near"
                kept.append(best_near)
                near_id_votes[best_near["track_id"]] += 1
            if best_far is not None:
                best_far["role"] = "far"
                kept.append(best_far)
                far_id_votes[best_far["track_id"]] += 1

            frame["players"] = kept
            kept_entries += len(kept)

        self.near_id = near_id_votes.most_common(1)[0][0] if near_id_votes else None
        self.far_id  = far_id_votes.most_common(1)[0][0]  if far_id_votes  else None

        near_frames = sum(near_id_votes.values())
        far_frames  = sum(far_id_votes.values())
        print(f"[PlayerFilter] Near: {near_frames} frames "
              f"(dominant track_id={self.near_id}, "
              f"{len(near_id_votes)} unique tracks)")
        print(f"[PlayerFilter] Far:  {far_frames} frames "
              f"(dominant track_id={self.far_id}, "
              f"{len(far_id_votes)} unique tracks)")

        data["metadata"]["player_filter"] = {
            "near_track_id": self.near_id,
            "far_track_id":  self.far_id,
            "near_frames":   near_frames,
            "far_frames":    far_frames,
            "entries_before": total_entries,
            "entries_after":  kept_entries,
        }

        print(f"[PlayerFilter] Filtered: {total_entries} → {kept_entries} entries")
        return data

    def filter_and_save(self, tracks_path: str, output_path: str = None):
        filtered = self.filter_tracks(tracks_path)

        if output_path is None:
            p = Path(tracks_path)
            output_path = str(p.parent / f"{p.stem}_players{p.suffix}")

        with open(output_path, "w") as f:
            json.dump(filtered, f, indent=2)

        print(f"[PlayerFilter] Saved to {output_path}")
        return output_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="player_config.json")
    parser.add_argument("--tracks", required=True, help="*_tracks.json")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    pf = PlayerFilter(args.config)
    pf.filter_and_save(args.tracks, args.output)
