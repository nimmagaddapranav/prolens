"""
run_rally_segmentation.py — Phase 2 main pipeline.

Reads Phase 1 output (filtered tracks JSON) and produces:
  1. Rally segments with timestamps, server info, and energy stats
  2. Motion energy time series (JSON)
  3. Energy plot with rally overlay (PNG)
  4. Optional: rally-annotated video overlay

Usage:
    python run_rally_segmentation.py \
        --tracks output/IMG_3525_tracks_players.json

    # With custom thresholds
    python run_rally_segmentation.py \
        --tracks output/IMG_3525_tracks_players.json \
        --serve-thresh 0.10 \
        --break-thresh 0.04

    # Generate annotated video
    python run_rally_segmentation.py \
        --tracks output/IMG_3525_tracks_players.json \
        --video IMG_3525.mp4
"""

import argparse
import json
import sys
from pathlib import Path

from motion_energy import MotionEnergyComputer
from rally_detector import RallyDetector
from rally_plot import plot_energy_with_rallies


def parse_args():
    parser = argparse.ArgumentParser(
        description="Phase 2: Rally segmentation from Phase 1 tracks"
    )
    parser.add_argument(
        "--tracks", required=True,
        help="Filtered tracks JSON from Phase 1 (*_tracks_players.json)",
    )
    parser.add_argument(
        "--output", default="output/",
        help="Output directory",
    )
    # Motion energy params
    parser.add_argument(
        "--smoothing", type=int, default=5,
        help="Motion energy smoothing window in frames (default: 5)",
    )
    # Rally detection params
    parser.add_argument(
        "--serve-thresh", type=float, default=0.08,
        help="Energy threshold to trigger serve detection (default: 0.08)",
    )
    parser.add_argument(
        "--rally-thresh", type=float, default=0.06,
        help="Sustained energy threshold to confirm rally (default: 0.06)",
    )
    parser.add_argument(
        "--break-thresh", type=float, default=0.03,
        help="Energy below this = stillness (default: 0.03)",
    )
    parser.add_argument(
        "--min-break", type=float, default=1.5,
        help="Minimum break duration in seconds (default: 1.5)",
    )
    parser.add_argument(
        "--min-rally", type=float, default=1.0,
        help="Minimum rally duration in seconds (default: 1.0)",
    )
    parser.add_argument(
        "--min-still", type=float, default=1.0,
        help="Stillness duration to end rally in seconds (default: 1.0)",
    )
    # Video overlay (optional)
    parser.add_argument(
        "--video", default=None,
        help="Original video to generate rally-annotated overlay",
    )
    return parser.parse_args()


def run(args):
    tracks_path = Path(args.tracks)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = tracks_path.stem.replace("_tracks_players", "").replace("_tracks", "")

    print("=" * 60)
    print("Phase 2: Rally Segmentation")
    print("=" * 60)
    print(f"\n[Input] {tracks_path}")

    # ─── Step 1: Compute motion energy ───
    print("\n--- Step 1: Motion Energy ---")
    mec = MotionEnergyComputer(smoothing_window=args.smoothing)
    mec.load_tracks(str(tracks_path))
    energies = mec.compute()

    energy_path = output_dir / f"{stem}_energy.json"
    mec.save_energy(energies, str(energy_path))

    # ─── Step 2: Detect rallies ───
    print("\n--- Step 2: Rally Detection ---")

    # Load FPS from tracks
    with open(tracks_path) as f:
        meta = json.load(f)["metadata"]
    fps = meta["fps"]

    detector = RallyDetector(
        fps=fps,
        serve_threshold=args.serve_thresh,
        rally_threshold=args.rally_thresh,
        break_threshold=args.break_thresh,
        min_break_duration=args.min_break,
        min_rally_duration=args.min_rally,
        min_still_duration=args.min_still,
    )
    rallies = detector.detect(energies)

    # ─── Step 3: Save rally segments ───
    rally_output = {
        "metadata": {
            "source_tracks": str(tracks_path.name),
            "fps": fps,
            "total_frames": len(energies),
            "total_duration_sec": round(
                energies[-1].timestamp_sec if energies else 0, 2
            ),
            "detection_params": {
                "serve_threshold": args.serve_thresh,
                "rally_threshold": args.rally_thresh,
                "break_threshold": args.break_thresh,
                "min_break_sec": args.min_break,
                "min_rally_sec": args.min_rally,
                "min_still_sec": args.min_still,
                "smoothing_window": args.smoothing,
            },
        },
        "summary": {
            "total_rallies": len(rallies),
            "total_rally_time_sec": round(
                sum(r.duration_sec for r in rallies), 2
            ),
            "avg_rally_duration_sec": round(
                (
                    sum(r.duration_sec for r in rallies) / len(rallies)
                    if rallies
                    else 0
                ),
                2,
            ),
            "near_serves": sum(1 for r in rallies if r.server == "near"),
            "far_serves": sum(1 for r in rallies if r.server == "far"),
        },
        "rallies": [r.to_dict() for r in rallies],
    }

    rallies_path = output_dir / f"{stem}_rallies.json"
    with open(rallies_path, "w") as f:
        json.dump(rally_output, f, indent=2)
    print(f"\n[Output] Rally segments: {rallies_path}")

    # ─── Step 4: Generate plot ───
    print("\n--- Step 3: Energy Plot ---")
    plot_path = output_dir / f"{stem}_energy_plot.png"
    plot_energy_with_rallies(energies, rallies, str(plot_path), fps)
    print(f"[Output] Energy plot: {plot_path}")

    # ─── Step 5: Video overlay (optional) ───
    if args.video:
        print("\n--- Step 4: Video Overlay ---")
        from rally_video_overlay import render_rally_overlay

        overlay_path = output_dir / f"{stem}_rallies_overlay.mp4"
        render_rally_overlay(
            video_path=args.video,
            rallies=rallies,
            energies=energies,
            output_path=str(overlay_path),
            fps=fps,
        )
        print(f"[Output] Rally overlay video: {overlay_path}")

    # ─── Summary ───
    print("\n" + "=" * 60)
    print("Phase 2 Complete")
    print("=" * 60)
    print(f"  Rallies detected: {len(rallies)}")
    if rallies:
        print(
            f"  Total rally time: "
            f"{sum(r.duration_sec for r in rallies):.1f}s"
        )
        print(
            f"  Avg rally duration: "
            f"{sum(r.duration_sec for r in rallies) / len(rallies):.1f}s"
        )
    print(f"\n  Output files:")
    print(f"    {energy_path}")
    print(f"    {rallies_path}")
    print(f"    {plot_path}")
    if args.video:
        print(f"    {output_dir / f'{stem}_rallies_overlay.mp4'}")


if __name__ == "__main__":
    args = parse_args()
    run(args)
