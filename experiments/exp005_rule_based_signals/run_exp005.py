"""
run_exp005.py — Run improved motion energy signals on a video.

Uses motion_energy_v2.py (exp005 changes) instead of phase2/motion_energy.py.
Reuses existing shuttle CSV from phase2/output/ — does NOT re-run TrackNetV3.
Reuses phase2/rally_detector.py unchanged.

Usage:
    conda run -n vjepa2 python experiments/exp005_rule_based_signals/run_exp005.py --video IMG_3525
    conda run -n vjepa2 python experiments/exp005_rule_based_signals/run_exp005.py --video match2
"""

import argparse
import json
import sys
import csv
import numpy as np
from pathlib import Path

EXP005_DIR   = Path(__file__).parent
PROLENS_ROOT = EXP005_DIR.parent.parent
PHASE2_DIR   = PROLENS_ROOT / "phase2"
OUTPUT_DIR   = EXP005_DIR / "output"

sys.path.insert(0, str(EXP005_DIR))   # motion_energy_v2
sys.path.insert(0, str(PHASE2_DIR))   # rally_detector, rally_plot


def load_shuttle_csv(csv_path: Path) -> dict:
    """Load existing shuttle_filtered.csv → {frame_idx: (x, y, visible, conf)}"""
    if not csv_path.exists():
        print(f"  [Shuttle] CSV not found: {csv_path} — shuttle signals skipped")
        return {}
    shuttle = {}
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                # Phase 2 format: Frame, Visibility, X, Y
                frame = int(row.get("Frame", row.get("frame_idx", 0)))
                vis   = int(row.get("Visibility", row.get("visible", 0)))
                x     = float(row.get("X", row.get("x", 0)))
                y     = float(row.get("Y", row.get("y", 0)))
                conf  = float(row.get("Confidence", row.get("confidence", 0.8 if vis else 0)))
                shuttle[frame] = (x, y, vis, conf)
            except (ValueError, KeyError):
                continue
    n_detected = sum(1 for x, y, v, c in shuttle.values() if v)
    print(f"  [Shuttle] Loaded {len(shuttle)} frames, {n_detected} detections ({100*n_detected/max(len(shuttle),1):.1f}%)")
    return shuttle


def inject_shuttle_signals(energies, shuttle: dict):
    """
    Inject shuttle data into FrameMotion objects and apply shuttle veto.
    When shuttle is confirmed in-flight (vis=1, conf>0.7), rally_energy
    is clamped to max(rally_energy, 0.8) — EXP005 veto logic.
    """
    veto_count = 0
    for fm in energies:
        fi = fm.frame_idx
        if fi in shuttle:
            x, y, vis, conf = shuttle[fi]
            fm.shuttle_in_play = bool(vis == 1)
            fm.shuttle_confidence = conf
            if vis == 1:
                fm.shuttle_state = "in_flight"
                fm.shuttle_position = [x, y]
                # Break score: shuttle NOT grounded = not break
                # Rally: shuttle in flight = rally
                # Already accounted for in rally_energy via high_angular_vel etc.
                # Apply veto for high-confidence detections
                if conf > 0.7:
                    fm.rally_energy = max(fm.rally_energy, 0.8)
                    veto_count += 1
            else:
                fm.shuttle_state = "grounded"
                fm.break_score = min(1.0, fm.break_score + 0.15)  # shuttle grounded = break
        # Recompute state_score after veto
        fm.rally_confidence = fm.rally_energy * (1.0 - fm.break_score)
        fm.break_confidence = fm.break_score  * (1.0 - fm.rally_energy)
        fm.state_score      = fm.rally_confidence - fm.break_confidence
    print(f"  [Shuttle] Veto applied to {veto_count} frames (conf>0.7 in-flight)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default="IMG_3525")
    parser.add_argument("--break-thresh", type=float, default=-0.05)
    parser.add_argument("--rally-thresh", type=float, default=0.05)
    parser.add_argument("--min-break",   type=float, default=1.5)
    parser.add_argument("--min-rally",   type=float, default=1.0)
    parser.add_argument("--merge-gap",   type=float, default=1.0)
    args = parser.parse_args()

    video = args.video
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Paths ──────────────────────────────────────────────────────
    if video == "IMG_3525":
        tracks_path = PROLENS_ROOT / "phase1" / "output" / "IMG_3525_tracks_players.json"
        court_path  = PROLENS_ROOT / "phase0" / "court_config.json"
        shuttle_csv = PHASE2_DIR / "output" / "IMG_3525_shuttle_filtered.csv"
        gt_path     = PROLENS_ROOT / "videoPreprocessor" / "ground_truth.json"
    else:
        tracks_path = PROLENS_ROOT / "phase1" / "output" / f"{video}_tracks_players.json"
        court_path  = PROLENS_ROOT / "inputVideos" / video / "court_calibration.json"
        shuttle_csv = PHASE2_DIR / "output" / f"{video}_shuttle_filtered.csv"
        gt_path     = PROLENS_ROOT / "inputVideos" / video / "ground_truth.json"

    print(f"\n{'='*60}")
    print(f"exp005 — Signal Improvement Run: {video}")
    print(f"{'='*60}")
    print(f"  Tracks:  {tracks_path}")
    print(f"  Court:   {court_path}")
    print(f"  Shuttle: {shuttle_csv}")

    # ── Step 1: Compute improved signals ───────────────────────────
    print("\n--- Step 1: motion_energy_v2 ---")
    from motion_energy_v2 import MotionEnergyComputerV2
    mec = MotionEnergyComputerV2(court_config_path=str(court_path))
    mec.load_tracks(str(tracks_path))
    energies = mec.compute()

    # ── Step 2: Inject shuttle signals from existing CSV ───────────
    print("\n--- Step 2: Shuttle signals (from existing CSV) ---")
    shuttle = load_shuttle_csv(shuttle_csv)
    inject_shuttle_signals(energies, shuttle)

    # ── Step 3: Save energy JSON ────────────────────────────────────
    energy_path = OUTPUT_DIR / f"{video}_energy_v2.json"
    mec.save_energy(energies, str(energy_path))
    print(f"\n  Saved energy: {energy_path}")

    # ── Step 4: Detect rallies ──────────────────────────────────────
    print("\n--- Step 3: Rally Detection ---")
    from rally_detector import RallyDetector
    with open(tracks_path) as f:
        fps = json.load(f)["metadata"]["fps"]

    detector = RallyDetector(
        fps=fps,
        break_threshold=args.break_thresh,
        rally_threshold=args.rally_thresh,
        min_break_confidence=0.15,
        min_break_duration=args.min_break,
        min_rally_duration=args.min_rally,
        break_merge_gap=args.merge_gap,
    )
    rallies = detector.detect(energies)

    # ── Step 5: Save rally JSON ─────────────────────────────────────
    rally_output = {
        "metadata": {
            "source": "exp005_motion_energy_v2",
            "video": video,
            "fps": fps,
            "total_frames": len(energies),
            "new_signals": ["wrist_velocity", "knee_flexion", "arm_elevation",
                            "standing_knees", "shuttle_veto"],
            "fixed": ["explosive_speed_threshold_4ms", "smoothing_kb_reduced"],
        },
        "summary": {
            "total_rallies": len(rallies),
            "total_rally_time_sec": round(sum(r.duration_sec for r in rallies), 2),
            "avg_rally_duration_sec": round(
                sum(r.duration_sec for r in rallies) / max(len(rallies), 1), 2),
        },
        "rallies": [r.to_dict() for r in rallies],
    }
    rally_path = OUTPUT_DIR / f"{video}_rallies_v2.json"
    with open(rally_path, "w") as f:
        json.dump(rally_output, f, indent=2)
    print(f"  Saved rallies: {rally_path}")
    print(f"\n  Rallies detected: {len(rallies)}")
    for r in rallies:
        print(f"    Rally {r.rally_idx}: {r.start_sec:.1f}s – {r.end_sec:.1f}s ({r.duration_sec:.1f}s)")


if __name__ == "__main__":
    main()
