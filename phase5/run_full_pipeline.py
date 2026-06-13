"""
run_full_pipeline.py — One command to run the entire ProLens pipeline.

Phase 0 (court) must be done manually beforehand.
Everything else runs automatically:
  Phase 1 → Phase 2 → Phase 3 → Preprocessor → Phase 4A → 4B → 4C → Phase 5

Usage:
    python run_full_pipeline.py \
        --video ../../IMG_3525.mp4 \
        --court ../../phase0/output/court_config.json \
        --shot-model ../../videoPreprocessor/runs/shot_v1/best.pt \
        --rally-model ../phase4/phase4a_rally_detection/runs/rally_v1/best.pt \
        --shot-det-model ../phase4/phase4b_shot_detection/runs/shot_det_v1/best.pt \
        --output-dir output/

    # Skip phases already completed
    python run_full_pipeline.py \
        --video ../../IMG_3525.mp4 \
        --court ../../phase0/output/court_config.json \
        --shot-model ../../videoPreprocessor/runs/shot_v1/best.pt \
        --rally-model ../phase4/phase4a_rally_detection/runs/rally_v1/best.pt \
        --shot-det-model ../phase4/phase4b_shot_detection/runs/shot_det_v1/best.pt \
        --output-dir output/ \
        --skip-phase1 --skip-phase2 --skip-phase3 --skip-preprocess
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path


def run_step(name: str, cmd: list, skip: bool = False) -> bool:
    if skip:
        print(f"\n  [{name}] SKIPPED")
        return True

    print(f"\n{'─'*60}")
    print(f"  [{name}]")
    print(f"  $ {' '.join(str(c) for c in cmd)}")
    print(f"{'─'*60}")

    start = time.time()
    result = subprocess.run([str(c) for c in cmd])
    elapsed = time.time() - start

    if result.returncode != 0:
        print(f"\n  ✗ [{name}] FAILED ({elapsed:.1f}s)")
        return False

    print(f"\n  ✓ [{name}] done ({elapsed:.1f}s)")
    return True


def find_file(candidates: list, name: str) -> str:
    """Find first existing file from a list of candidates."""
    for c in candidates:
        if Path(c).exists():
            return str(c)
    print(f"  WARNING: {name} not found in: {candidates}")
    return ""


def main():
    parser = argparse.ArgumentParser(description="ProLens full pipeline")
    parser.add_argument("--video", required=True, help="Raw input video")
    parser.add_argument("--court", required=True, help="court_config.json from Phase 0")
    parser.add_argument("--output-dir", default="output/", help="Output directory")

    # Model paths
    parser.add_argument("--rally-model", help="Phase 4A rally probe (best.pt)")
    parser.add_argument("--shot-det-model", help="Phase 4B shot detection probe (best.pt)")
    parser.add_argument("--shot-model", help="Phase 4C shot classification probe (best.pt)")

    # Skip flags
    parser.add_argument("--skip-phase1", action="store_true")
    parser.add_argument("--skip-phase2", action="store_true")
    parser.add_argument("--skip-phase3", action="store_true")
    parser.add_argument("--skip-preprocess", action="store_true")
    parser.add_argument("--skip-phase4a", action="store_true")
    parser.add_argument("--skip-phase4b", action="store_true")
    parser.add_argument("--skip-phase4c", action="store_true")

    # Ground truth (optional, for comparison)
    parser.add_argument("--ground-truth", help="ground_truth.json for accuracy comparison")

    args = parser.parse_args()

    video = Path(args.video).resolve()
    court = Path(args.court).resolve()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = video.stem
    python = sys.executable

    # Project paths
    prolens = Path(__file__).resolve().parent.parent  # prolens/
    phase1_dir = prolens / "phase1"
    phase2_dir = prolens / "phase2"
    phase3_dir = prolens / "phase3"
    vp_dir = prolens / "videoPreprocessor"
    phase4_dir = prolens / "phase4"
    phase4a_dir = phase4_dir / "phase4a_rally_detection"
    phase4b_dir = phase4_dir / "phase4b_shot_detection"
    phase5_dir = Path(__file__).resolve().parent

    print(f"{'='*60}")
    print(f"ProLens — Full Pipeline")
    print(f"{'='*60}")
    print(f"  Video:  {video}")
    print(f"  Court:  {court}")
    print(f"  Output: {out}")

    pipeline_start = time.time()

    # ═══════════════════════════════════════════════════════
    # PHASE 1: Player Tracking
    # ═══════════════════════════════════════════════════════
    tracks_path = find_file([
        out / f"{stem}_tracks_players.json",
        prolens / "phase1" / "output" / f"{stem}_tracks_players.json",
    ], "tracks") if args.skip_phase1 else str(out / f"{stem}_tracks_players.json")

    phase1_script = phase1_dir / "player_filter.py"
    if phase1_script.exists():
        run_step("Phase 1: Player Tracking", [
            python, phase1_script,
            "--video", video,
            "--court", court,
            "--output-dir", out,
            "--compact",
        ], skip=args.skip_phase1)

    # ═══════════════════════════════════════════════════════
    # PHASE 2: Rally Segmentation (Rule-based)
    # ═══════════════════════════════════════════════════════
    rallies_rule_path = find_file([
        out / f"{stem}_rallies.json",
        prolens / "phase2" / "output" / f"{stem}_rallies.json",
    ], "rule rallies") if args.skip_phase2 else str(out / f"{stem}_rallies.json")

    me_script = phase2_dir / "motion_energy.py"
    rs_script = phase2_dir / "rally_segmentation.py"
    if me_script.exists() and not args.skip_phase2:
        run_step("Phase 2a: Motion Energy", [
            python, me_script,
            "--video", video,
            "--tracks", tracks_path,
            "--court", court,
            "--output-dir", out,
        ])
        signals_path = out / f"{stem}_signals.json"
        if rs_script.exists() and signals_path.exists():
            run_step("Phase 2b: Rally Segmentation", [
                python, rs_script,
                "--signals", signals_path,
                "--output", rallies_rule_path,
            ])

    # ═══════════════════════════════════════════════════════
    # PHASE 3: Shot Detection (Rule-based)
    # ═══════════════════════════════════════════════════════
    shots_rule_path = find_file([
        out / f"{stem}_shots.json",
        prolens / "phase3" / "output" / f"{stem}_shots.json",
    ], "rule shots") if args.skip_phase3 else str(out / f"{stem}_shots.json")

    phase3_script = phase3_dir / "run_shot_classification.py"
    if phase3_script.exists() and not args.skip_phase3:
        cmd = [python, phase3_script, "--video", video, "--tracks", tracks_path, "--court", court]
        if Path(rallies_rule_path).exists():
            cmd.extend(["--rallies", rallies_rule_path])
        run_step("Phase 3: Shot Detection (Rule)", cmd)

    # ═══════════════════════════════════════════════════════
    # PREPROCESSOR: Player Crops
    # ═══════════════════════════════════════════════════════
    near_path = find_file([
        out / f"{stem}_near.mp4",
        vp_dir / "output" / f"{stem}_near.mp4",
    ], "near video") if args.skip_preprocess else str(out / f"{stem}_near.mp4")

    far_path = find_file([
        out / f"{stem}_far.mp4",
        vp_dir / "output" / f"{stem}_far.mp4",
    ], "far video") if args.skip_preprocess else str(out / f"{stem}_far.mp4")

    vp_script = vp_dir / "video_preprocessor.py"
    if vp_script.exists() and not args.skip_preprocess:
        run_step("Preprocessor: Player Crops", [
            python, vp_script,
            "--video", video,
            "--tracks", tracks_path,
            "--output-dir", out,
        ])

    # ═══════════════════════════════════════════════════════
    # PHASE 4A: Rally Detection (V-JEPA 2)
    # ═══════════════════════════════════════════════════════
    rallies_ai_path = str(out / f"{stem}_rallies_ai.json")
    phase4a_script = phase4a_dir / "inference_rally.py"

    if args.rally_model and phase4a_script.exists() and not args.skip_phase4a:
        cmd = [
            python, phase4a_script,
            "--raw-video", video,
            "--near-video", near_path,
            "--far-video", far_path,
            "--model", args.rally_model,
            "--output", rallies_ai_path,
        ]
        if args.ground_truth:
            cmd.extend(["--ground-truth", args.ground_truth])
        run_step("Phase 4A: Rally Detection (AI)", cmd)
    elif args.skip_phase4a:
        rallies_ai_path = find_file([
            out / f"{stem}_rallies_ai.json",
            phase4a_dir / "rallies_ai.json",
        ], "AI rallies")

    # ═══════════════════════════════════════════════════════
    # PHASE 4B: Shot Detection (V-JEPA 2)
    # ═══════════════════════════════════════════════════════
    shots_ai_path = str(out / f"{stem}_shots_ai.json")
    phase4b_script = phase4b_dir / "inference_shots.py"

    # Use AI rallies if available, else rule rallies
    rally_source = rallies_ai_path if Path(rallies_ai_path).exists() else rallies_rule_path

    if args.shot_det_model and phase4b_script.exists() and not args.skip_phase4b:
        cmd = [
            python, phase4b_script,
            "--rallies", rally_source,
            "--raw-video", video,
            "--near-video", near_path,
            "--far-video", far_path,
            "--model", args.shot_det_model,
            "--output", shots_ai_path,
        ]
        if args.ground_truth:
            cmd.extend(["--ground-truth", args.ground_truth])
        run_step("Phase 4B: Shot Detection (AI)", cmd)
    elif args.skip_phase4b:
        shots_ai_path = find_file([
            out / f"{stem}_shots_ai.json",
            phase4b_dir / "shots_ai.json",
        ], "AI shots")

    # ═══════════════════════════════════════════════════════
    # PHASE 4C: Shot Classification (V-JEPA 2)
    # ═══════════════════════════════════════════════════════
    vjepa_class_path = str(out / f"{stem}_vjepa_classification.json")
    phase4c_script = vp_dir / "inference.py"

    if args.shot_model and phase4c_script.exists() and not args.skip_phase4c:
        # Use AI shots if available, else rule shots
        shot_source = shots_ai_path if Path(shots_ai_path).exists() else shots_rule_path
        if Path(shot_source).exists():
            run_step("Phase 4C: Shot Classification (AI)", [
                python, phase4c_script,
                "--shots", shot_source,
                "--raw-video", video,
                "--near-video", near_path,
                "--far-video", far_path,
                "--model", args.shot_model,
                "--output", vjepa_class_path,
            ])

    # ═══════════════════════════════════════════════════════
    # PHASE 5: FUSION
    # ═══════════════════════════════════════════════════════
    final_path = str(out / f"{stem}_match_analysis_final.json")
    fuse_script = phase5_dir / "fuse_results.py"

    if fuse_script.exists():
        cmd = [python, fuse_script, "--output", final_path, "--fps", "30"]

        if Path(rallies_rule_path).exists():
            cmd.extend(["--rule-rallies", rallies_rule_path])
        if Path(rallies_ai_path).exists():
            cmd.extend(["--ai-rallies", rallies_ai_path])
        if Path(shots_rule_path).exists():
            cmd.extend(["--rule-shots", shots_rule_path])
        if Path(shots_ai_path).exists():
            cmd.extend(["--ai-shots", shots_ai_path])
        if Path(vjepa_class_path).exists():
            cmd.extend(["--vjepa-classification", vjepa_class_path])
        if args.ground_truth:
            cmd.extend(["--ground-truth", args.ground_truth])

        run_step("Phase 5: Fusion", cmd)

    # ═══════════════════════════════════════════════════════
    # MATCH SUMMARY
    # ═══════════════════════════════════════════════════════
    summary_script = phase5_dir / "match_summary.py"
    if summary_script.exists() and Path(final_path).exists():
        run_step("Match Summary", [
            python, summary_script,
            "--input", final_path,
        ])

    # ═══════════════════════════════════════════════════════
    # DONE
    # ═══════════════════════════════════════════════════════
    total_time = time.time() - pipeline_start

    print(f"\n{'='*60}")
    print(f"Pipeline Complete — {total_time:.1f}s")
    print(f"{'='*60}")
    print(f"\n  Outputs in {out}/:")
    if out.exists():
        for f in sorted(out.iterdir()):
            size = f.stat().st_size
            if size > 1024 * 1024:
                sz = f"{size/1024/1024:.1f}MB"
            elif size > 1024:
                sz = f"{size/1024:.0f}KB"
            else:
                sz = f"{size}B"
            print(f"    {f.name:50s} {sz}")

    if Path(final_path).exists():
        print(f"\n  Final: {final_path}")


if __name__ == "__main__":
    main()
