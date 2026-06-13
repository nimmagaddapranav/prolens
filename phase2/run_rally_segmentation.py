"""
run_rally_segmentation.py — Phase 2 main pipeline.

Reads Phase 1 filtered tracks JSON + court_config.json + video and produces:
  1. Rally segments with timestamps, server info, energy stats
  2. Motion energy time series (JSON)
  3. Energy plot with rally overlay (PNG)
  4. Optional: rally-annotated video overlay

Usage:
    python run_rally_segmentation.py \
        --tracks ../phase1/output/IMG_3525_tracks_players.json \
        --court ../phase0/court_config.json \
        --video ../IMG_3525.mp4

    # Without video (skips frame differencing + video overlay)
    python run_rally_segmentation.py \
        --tracks ../phase1/output/IMG_3525_tracks_players.json \
        --court ../phase0/court_config.json

    # Tune thresholds
    python run_rally_segmentation.py \
        --tracks ../phase1/output/IMG_3525_tracks_players.json \
        --court ../phase0/court_config.json \
        --video ../IMG_3525.mp4 \
        --serve-thresh 0.10 --break-thresh 0.04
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
        help="Filtered tracks JSON (*_tracks_players.json)",
    )
    parser.add_argument(
        "--court", required=True,
        help="court_config.json from Phase 0 (for homography)",
    )
    parser.add_argument(
        "--video", default=None,
        help="Original video (for frame differencing + video overlay)",
    )
    parser.add_argument(
        "--court-mask", default=None,
        help="Court mask PNG from Phase 0 (optional, for frame differencing)",
    )
    parser.add_argument(
        "--output", default="output/",
        help="Output directory",
    )
    # Motion energy params
    parser.add_argument(
        "--smoothing", type=int, default=5,
        help="Smoothing window in frames (default: 5)",
    )
    # Rally detection params (dual-channel)
    parser.add_argument(
        "--break-thresh", type=float, default=-0.05,
        help="State score below this = break (default: -0.05)",
    )
    parser.add_argument(
        "--rally-thresh", type=float, default=0.05,
        help="State score above this = rally (default: 0.05)",
    )
    parser.add_argument(
        "--min-break-conf", type=float, default=0.15,
        help="Min break_confidence to confirm break (default: 0.15)",
    )
    parser.add_argument(
        "--min-break", type=float, default=1.5,
        help="Min break duration in seconds (default: 1.5)",
    )
    parser.add_argument(
        "--min-rally", type=float, default=1.0,
        help="Min rally duration in seconds (default: 1.0)",
    )
    parser.add_argument(
        "--merge-gap", type=float, default=1.0,
        help="Merge breaks within this gap in seconds (default: 1.0)",
    )
    parser.add_argument(
        "--no-overlay", action="store_true",
        help="Skip video overlay even if --video is provided",
    )
    parser.add_argument(
        "--no-shuttle", action="store_true",
        help="Skip shuttle detection (faster, uses other signals only)",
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
    print(f"\n[Input] Tracks: {tracks_path}")
    print(f"[Input] Court:  {args.court}")
    print(f"[Input] Video:  {args.video or 'not provided'}")

    # ─── Step 1: Compute motion energy (JSON-based signals) ───
    print("\n--- Step 1: Motion Energy (court-space) ---")
    mec = MotionEnergyComputer(
        court_config_path=args.court,
        smoothing_window=args.smoothing,
    )
    mec.load_tracks(str(tracks_path))
    energies = mec.compute()

    # ─── Step 2: Video signals (frame diff + shuttle tracking) ───
    if args.video:
        print("\n--- Step 2: Video Signals (frame diff + shuttle) ---")
        mec.add_video_signals(
            video_path=args.video,
            energies=energies,
            court_config_path=args.court,
            court_mask_path=args.court_mask,
            enable_shuttle=not args.no_shuttle,
            shuttle_output_dir=str(output_dir),
        )
    else:
        print("\n--- Step 2: Video Signals (SKIPPED - no video) ---")

    # Save energy
    energy_path = output_dir / f"{stem}_energy.json"
    mec.save_energy(energies, str(energy_path))

    # ─── Step 3: Detect rallies ───
    print("\n--- Step 3: Rally Detection ---")

    with open(tracks_path) as f:
        meta = json.load(f)["metadata"]
    fps = meta["fps"]

    detector = RallyDetector(
        fps=fps,
        break_threshold=args.break_thresh,
        rally_threshold=args.rally_thresh,
        min_break_confidence=args.min_break_conf,
        min_break_duration=args.min_break,
        min_rally_duration=args.min_rally,
        break_merge_gap=args.merge_gap,
    )
    rallies = detector.detect(energies)

    # ─── Step 4: Save rally segments ───
    rally_output = {
        "metadata": {
            "source_tracks": str(tracks_path.name),
            "fps": fps,
            "total_frames": len(energies),
            "total_duration_sec": round(
                energies[-1].timestamp_sec if energies else 0, 2
            ),
            "detection_params": {
                "break_threshold": args.break_thresh,
                "rally_threshold": args.rally_thresh,
                "min_break_sec": args.min_break,
                "min_rally_sec": args.min_rally,
                "merge_gap_sec": args.merge_gap,
                "smoothing_window": args.smoothing,
            },
            "signals_used": [
                "court_space_displacement (meters via homography)",
                "ready_position_detection (base proximity)",
                "inter_player_distance",
                "net_approach_detection",
                "service_box_diagonal",
                "walking_vs_explosive_classifier",
                "body_angle_deviation_from_upright",
                "joint_angular_velocity",
                "arm_raised_pre_serve",
                "torso_dynamics",
                "bbox_area_change",
            ] + (["frame_differencing (court-masked)"] if args.video else []),
        },
        "summary": {
            "total_rallies": len(rallies),
            "total_rally_time_sec": round(
                sum(r.duration_sec for r in rallies), 2
            ),
            "avg_rally_duration_sec": round(
                (
                    sum(r.duration_sec for r in rallies) / len(rallies)
                    if rallies else 0
                ), 2,
            ),
            "near_serves": sum(1 for r in rallies if r.server == "near"),
            "far_serves": sum(1 for r in rallies if r.server == "far"),
        },
        "rallies": [r.to_dict() for r in rallies],
    }

    rallies_path = output_dir / f"{stem}_rallies.json"
    with open(rallies_path, "w") as f:
        json.dump(rally_output, f, indent=2)
    print(f"\n[Output] Rallies: {rallies_path}")

    # ─── Step 5: Energy plot ───
    print("\n--- Step 4: Energy Plot ---")
    plot_path = output_dir / f"{stem}_energy_plot.png"
    plot_energy_with_rallies(energies, rallies, str(plot_path), fps)
    print(f"[Output] Plot: {plot_path}")

    # ─── Step 6: Video overlay ───
    if args.video and not args.no_overlay:
        print("\n--- Step 5: Video Overlay ---")
        from rally_video_overlay import render_rally_overlay

        overlay_path = output_dir / f"{stem}_rallies_overlay.mp4"
        render_rally_overlay(
            video_path=args.video,
            rallies=rallies,
            energies=energies,
            output_path=str(overlay_path),
            fps=fps,
        )
        print(f"[Output] Overlay: {overlay_path}")

    # ─── Step 7: Shuttle trail video ───
    if args.video and not args.no_shuttle and hasattr(mec, '_shuttle_results'):
        print("\n--- Step 6: Shuttle Trail Video ---")
        from shuttle_video import render_shuttle_video

        shuttle_path = output_dir / f"{stem}_shuttle_trail.mp4"
        render_shuttle_video(
            video_path=args.video,
            shuttle_results=mec._shuttle_results,
            output_path=str(shuttle_path),
            court_polygon=None,
            airspace_polygon=None,
            fps=fps,
            dim_factor=1.0,
            show_airspace=False,
        )
        print(f"[Output] Shuttle trail: {shuttle_path}")

    # ─── Summary ───
    print("\n" + "=" * 60)
    print("Phase 2 Complete")
    print("=" * 60)
    print(f"  Rallies detected:    {len(rallies)}")
    if rallies:
        total_rally = sum(r.duration_sec for r in rallies)
        print(f"  Total rally time:    {total_rally:.1f}s")
        print(f"  Avg rally duration:  {total_rally / len(rallies):.1f}s")
        near_s = sum(1 for r in rallies if r.server == "near")
        far_s = sum(1 for r in rallies if r.server == "far")
        print(f"  Serves: near={near_s}, far={far_s}")

    print(f"\n  Outputs:")
    print(f"    {energy_path}")
    print(f"    {rallies_path}")
    print(f"    {plot_path}")
    if args.video and not args.no_overlay:
        print(f"    {output_dir / f'{stem}_rallies_overlay.mp4'}")
    if args.video and not args.no_shuttle and hasattr(mec, '_shuttle_results'):
        print(f"    {output_dir / f'{stem}_shuttle_trail.mp4'}")


if __name__ == "__main__":
    args = parse_args()
    run(args)
