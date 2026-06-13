"""
player_filter.py — Loads player_config.json and filters track data
to only the two selected players.

Usage in downstream phases:

    from player_filter import PlayerFilter

    pf = PlayerFilter("player_config.json")

    # Filter a tracks JSON
    filtered = pf.filter_tracks("output/IMG_3525_tracks.json")

    # Or check a single track ID
    if pf.is_player(track_id):
        role = pf.get_role(track_id)  # "near" or "far"

    # Access IDs directly
    print(pf.near_id, pf.far_id)
"""

import json
from pathlib import Path
from typing import Optional


class PlayerFilter:
    """Filters tracking data to only the two assigned players."""

    def __init__(self, config_path: str):
        with open(config_path) as f:
            config = json.load(f)

        pa = config["player_assignments"]
        self.near_id = pa["near_player"]["track_id"]
        self.far_id = pa["far_player"]["track_id"]
        self._id_to_role = {
            self.near_id: "near",
            self.far_id: "far",
        }

        print(f"[PlayerFilter] Near player: track ID {self.near_id}")
        print(f"[PlayerFilter] Far player:  track ID {self.far_id}")

    def is_player(self, track_id: int) -> bool:
        """Check if a track ID belongs to one of the two players."""
        return track_id in self._id_to_role

    def get_role(self, track_id: int) -> Optional[str]:
        """Get the role ('near' or 'far') for a track ID."""
        return self._id_to_role.get(track_id)

    def filter_tracks(self, tracks_path: str) -> dict:
        """
        Load a tracks JSON and return a copy with only the
        selected player tracks kept.

        Returns the same structure but with non-player entries
        removed from each frame's "players" list.
        """
        with open(tracks_path) as f:
            data = json.load(f)

        total_entries = 0
        kept_entries = 0

        for frame in data["frames"]:
            total_entries += len(frame["players"])
            frame["players"] = [
                p for p in frame["players"]
                if p["track_id"] in self._id_to_role
            ]
            # Override role with the assigned role (more reliable
            # than the auto-detected role from the tracker)
            for p in frame["players"]:
                p["role"] = self._id_to_role[p["track_id"]]
            kept_entries += len(frame["players"])

        data["metadata"]["player_filter"] = {
            "near_track_id": self.near_id,
            "far_track_id": self.far_id,
            "entries_before": total_entries,
            "entries_after": kept_entries,
        }

        print(f"[PlayerFilter] Filtered: {total_entries} → {kept_entries} entries")
        return data

    def filter_and_save(self, tracks_path: str, output_path: str = None):
        """Filter tracks and save to a new JSON file."""
        filtered = self.filter_tracks(tracks_path)

        if output_path is None:
            p = Path(tracks_path)
            output_path = str(p.parent / f"{p.stem}_players{p.suffix}")

        with open(output_path, "w") as f:
            json.dump(filtered, f, indent=2)

        print(f"[PlayerFilter] Saved filtered tracks to {output_path}")
        return output_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Filter track data to only selected players"
    )
    parser.add_argument("--config", required=True, help="player_config.json")
    parser.add_argument("--tracks", required=True, help="*_tracks.json from run_tracking")
    parser.add_argument("--output", default=None, help="Output path (default: *_players.json)")
    args = parser.parse_args()

    pf = PlayerFilter(args.config)
    pf.filter_and_save(args.tracks, args.output)
