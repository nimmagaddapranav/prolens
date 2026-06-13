"""Pipeline runner — orchestrates the full ProLens analysis.

Phase 0 → Phase 1 → Lane 3 (MS-TCN) → Phase 5

  ACTIVE:
    lane3_mstcn:
      MS-TCN full cascade: S1 (break/active) → S2 (rally/shot) → S3 (12 shot types)
      Sole source for rally segmentation, shot detection, and shot classification.

  DISABLED (enable when training data is sufficient):
    lane1_rule_based:
      Phase 2 (rally/break seg) → Phase 3 (shot seg) → MS-TCN S3 (shot classification)
    lane2_vjepa:
      videoPreprocessor (crops) → Phase 4A (rally) → Phase 4B (shots) → Phase 4C (classify)

  All active lanes merge at Phase 5 (fuse_results.py).
"""
import asyncio
import json
import os
import traceback
import numpy as np
from pathlib import Path

from models.schemas import JobStatus, PipelinePhase, MatchResults

PHASE_WEIGHTS = {
    PipelinePhase.PLAYER_TRACKING:      0.35,
    PipelinePhase.RALLY_SEGMENTATION:   0.15,
    PipelinePhase.VJEPA2_CLASSIFICATION:0.25,
    PipelinePhase.SHOT_ANALYSIS:        0.15,
    PipelinePhase.TACTICAL_FUSION:      0.10,
}

PROLENS_ROOT = "/home/ubuntu/vjepa2/prolens"
CONDA_PYTHON = ["conda", "run", "-n", "vjepa2", "python"]

# lane3_mstcn + lane1 MS-TCN S3 classification
MSTCN_SCRIPT = f"{PROLENS_ROOT}/experiments/exp007_rtmpose/mstcn_inference.py"
MSTCN_STAGE1 = f"{PROLENS_ROOT}/experiments/exp007_rtmpose/models/ms_tcn_final_stage1.pt"
MSTCN_STAGE3 = f"{PROLENS_ROOT}/experiments/exp007_rtmpose/models/ms_tcn_final_stage3.pt"

# TrackNetV3 shuttle detection (runs in parallel with Phase 1)
SHUTTLE_SCRIPT = f"{PROLENS_ROOT}/phase2/run_shuttle.py"

# lane2_vjepa
PHASE4A_SCRIPT = f"{PROLENS_ROOT}/phase4/phase4a_rally_detection/inference_rally.py"
PHASE4A_MODEL  = f"{PROLENS_ROOT}/phase4/phase4a_rally_detection/runs/rally_v1/best.pt"
PHASE4B_SCRIPT = f"{PROLENS_ROOT}/phase4/phase4b_shot_detection/inference_shots.py"
PHASE4B_MODEL  = f"{PROLENS_ROOT}/phase4/phase4b_shot_detection/runs/shot_det_v1/best.pt"
PHASE4C_SCRIPT = f"{PROLENS_ROOT}/videoPreprocessor/inference.py"
PHASE4C_MODEL  = f"{PROLENS_ROOT}/videoPreprocessor/runs/shot_v1/best.pt"


def _write_court_config(court_result, output_path: Path, video_path: str = None):
    """Convert CourtDetectionResult → court_config.json for downstream phases."""
    import cv2
    H_p2c = np.array(court_result.homography)

    # H_court_to_pixel is the exact mathematical inverse of H_pixel_to_court.
    # Previously this was independently RANSAC-fitted from the keypoints, but
    # that produces an inconsistent matrix that extrapolates badly to court
    # corners outside the convex hull of the annotated points (e.g. near-right
    # baseline corner when only near-side points are annotated).
    H_c2p = np.linalg.inv(H_p2c)

    # Warn when homography is near-singular (bad calibration)
    cond = np.linalg.cond(H_p2c)
    if cond > 1e10:
        print(
            f"[CourtConfig] WARNING: homography condition number {cond:.2e} — "
            f"calibration may be degenerate "
            f"(reprojection_error={getattr(court_result, 'reprojection_error_m', '?')}m). "
            f"Court overlay and player filtering will be unreliable."
        )

    pixel_points = {
        kp.label: [kp.x, kp.y]
        for kp in court_result.keypoints
        if kp.confidence > 0.3 and kp.x > 0 and kp.y > 0
    }

    frame_w, frame_h = 1920, 1080
    if video_path:
        cap = cv2.VideoCapture(video_path)
        if cap.isOpened():
            frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()

    w, l = 6.10, 13.40
    polygon = []
    for cx, cy in [(0, 0), (w, 0), (w, l), (0, l)]:
        pt = H_c2p @ np.array([cx, cy, 1.0])
        polygon.append([int(round(pt[0] / pt[2])), int(round(pt[1] / pt[2]))])

    config = {
        "detection_method": "auto_yolo11" if court_result.auto_detected else "manual_phase0",
        "frame_size": {"width": frame_w, "height": frame_h},
        "homography_pixel_to_court": court_result.homography,
        "homography_court_to_pixel": H_c2p.tolist(),
        "pixel_points": pixel_points,
        "court_dimensions": {
            "length": 13.40,
            "width_doubles": 6.10,
            "width_singles": 5.18,
            "singles_offset": 0.46,
            "net": 6.70,
            "short_svc_near": 4.72,
            "short_svc_far": 8.68,
            "long_svc_near": 0.76,
            "long_svc_far": 12.64,
            "center_x": 3.05,
        },
        "reprojection_error_m": court_result.reprojection_error_m,
        "num_points": len(pixel_points),
        "court_corners": polygon,
    }
    output_path.write_text(json.dumps(config, indent=2))


def _write_player_config(players, output_path: Path):
    """Write player_config.json from state.players for player_filter.py."""
    near = next((p for p in players if p.court_position == "near"), None)
    far  = next((p for p in players if p.court_position == "far"), None)
    if near is None and len(players) >= 1:
        near = players[0]
    if far is None and len(players) >= 2:
        far = players[1]

    config: dict = {"player_assignments": {}}
    if near:
        config["player_assignments"]["near_player"] = {"track_id": near.track_id}
    if far:
        config["player_assignments"]["far_player"] = {"track_id": far.track_id}
    output_path.write_text(json.dumps(config, indent=2))


def _save_to_vjepa_training_bank(
    job_id: str, raw_video: str, near_video: Path, far_video: Path,
    state, config: dict, raw_shuttle_video: Path | None = None,
):
    """Persist V-JEPA 2 input videos to the training bank for offline annotation."""
    import shutil
    from datetime import datetime, timezone

    bank_dir = Path(config["vjepa_training_bank_dir"]) / job_id
    bank_dir.mkdir(parents=True, exist_ok=True)

    def _link_or_copy(src: Path, dst: Path):
        src, dst = Path(src), Path(dst)
        if not src.exists() or dst.exists():
            return
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)

    _link_or_copy(raw_video,  bank_dir / "raw.mp4")
    _link_or_copy(near_video, bank_dir / "near.mp4")
    _link_or_copy(far_video,  bank_dir / "far.mp4")
    if raw_shuttle_video:
        _link_or_copy(raw_shuttle_video, bank_dir / "raw_shuttle.mp4")

    meta = {
        "job_id": job_id,
        "original_filename": Path(raw_video).name,
        "players": [{"name": p.name, "court_position": p.court_position}
                    for p in state.players],
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "status": "unlabelled",
        "annotation_steps": [
            "1. Open videoPreprocessor/VideoAnnotator.html in Chrome",
            "2. Upload raw.mp4 from this folder",
            "3. Label rallies + shots → Export → ground_truth.json",
            "4. Save ground_truth.json into this folder",
            f"5. conda run -n vjepa2 python videoPreprocessor/clip_extractor_gt.py "
            f"--ground-truth {bank_dir}/ground_truth.json "
            f"--raw-video {bank_dir}/raw.mp4 "
            f"--near-video {bank_dir}/near.mp4 "
            f"--far-video {bank_dir}/far.mp4 "
            f"--output-dir videoPreprocessor/datasets/{job_id}/clips/",
            "6. conda run -n vjepa2 python videoPreprocessor/merge_datasets.py "
            "--scan-dir videoPreprocessor/datasets/ "
            "--output-dir videoPreprocessor/datasets/merged/",
        ],
    }
    (bank_dir / "meta.json").write_text(json.dumps(meta, indent=2))


async def run_pipeline(job_id: str, app):
    """Main pipeline orchestrator. Runs as async background task."""
    job_manager = app.state.job_manager
    config      = app.state.config
    state       = job_manager.get(job_id)

    results_dir = Path(config["results_dir"]) / job_id
    results_dir.mkdir(parents=True, exist_ok=True)

    # Output directories — one per lane + shared phase1
    phase1_dir    = results_dir / "phase1"
    phase2_dir    = results_dir / "phase2"      # lane1: rally seg
    phase3_dir    = results_dir / "phase3"      # lane1: shot seg + MS-TCN S3 classification
    phase4_dir    = results_dir / "phase4"      # lane2: crops + 4A/4B/4C
    mstcn_dir     = results_dir / "mstcn_track" # lane3: full MS-TCN

    for d in (phase1_dir, phase2_dir, phase3_dir, phase4_dir):
        d.mkdir(parents=True, exist_ok=True)

    video = state.video_path
    stem  = Path(video).stem

    try:
        # ── Write court_config.json ──────────────────────────────────────
        court_config_path = results_dir / "court_config.json"
        if not (state.court and state.court.homography):
            raise RuntimeError(
                "No court detection result — complete court setup before running pipeline"
            )
        _write_court_config(state.court, court_config_path, video_path=video)

        # ── Phase 1 + TrackNetV3 shuttle detection (parallel) ───────────
        # TrackNetV3 is launched first as a background process, then Phase 1
        # runs as normal. Both are awaited before MS-TCN inference starts.
        # TrackNetV3 failure is non-fatal — MS-TCN runs without shuttle data.
        await _update_phase(job_manager, job_id, PipelinePhase.PLAYER_TRACKING)

        phase2_dir.mkdir(parents=True, exist_ok=True)
        shuttle_csv = phase2_dir / f"{stem}_shuttle_filtered.csv"
        tracknet_proc = await asyncio.create_subprocess_exec(
            *CONDA_PYTHON, SHUTTLE_SCRIPT,
            "--video",  video,
            "--court",  str(court_config_path),
            "--output", str(shuttle_csv),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=PROLENS_ROOT,
        )
        print(f"[pipeline] TrackNetV3 launched in background (pid={tracknet_proc.pid})")

        await _update_progress(job_manager, job_id, PipelinePhase.PLAYER_TRACKING, 0.1)
        await _run_subprocess(
            *CONDA_PYTHON, "phase1/run_tracking.py",
            "--video",  video,
            "--court",  str(court_config_path),
            "--output", str(phase1_dir),
            "--compact",
            cwd=PROLENS_ROOT,
        )
        tracks_raw = phase1_dir / f"{stem}_tracks.json"
        await _update_progress(job_manager, job_id, PipelinePhase.PLAYER_TRACKING, 0.6)

        player_config_path = results_dir / "player_config.json"
        _write_player_config(state.players, player_config_path)
        await _run_subprocess(
            *CONDA_PYTHON, "phase1/player_filter.py",
            "--config", str(player_config_path),
            "--tracks", str(tracks_raw),
            "--output", str(phase1_dir / f"{stem}_tracks_players.json"),
            cwd=PROLENS_ROOT,
        )
        tracks_players = phase1_dir / f"{stem}_tracks_players.json"
        await _update_progress(job_manager, job_id, PipelinePhase.PLAYER_TRACKING, 0.75)

        # ── Wait for TrackNetV3 to finish ────────────────────────────────
        print("[pipeline] Waiting for TrackNetV3 to complete...")
        tn_stdout, tn_stderr = await tracknet_proc.communicate()
        if tracknet_proc.returncode == 0:
            print(f"[pipeline] TrackNetV3 finished OK → {shuttle_csv.name}")
            for line in tn_stdout.decode().strip().splitlines()[-3:]:
                print(f"  [tracknet] {line}")
        else:
            print(f"[pipeline] WARNING: TrackNetV3 failed (exit {tracknet_proc.returncode}) — continuing without shuttle data")
            for line in tn_stderr.decode().strip().splitlines()[-5:]:
                print(f"  [tracknet stderr] {line}")
            shuttle_csv = None
        await _update_progress(job_manager, job_id, PipelinePhase.PLAYER_TRACKING, 0.85)

        # ── Web-optimise Phase 1 tracked video (non-fatal debug artifact) ─
        await _run_nonfatal_subprocess(
            "ffmpeg", "-y",
            "-i",  str(phase1_dir / f"{stem}_tracked.mp4"),
            "-vf", "scale=960:-2",
            "-c:v", "libx264", "-crf", "28", "-preset", "fast",
            "-movflags", "+faststart",
            "-an",
            str(phase1_dir / f"{stem}_tracked_web.mp4"),
            label="phase1_web_compress",
        )
        await _update_progress(job_manager, job_id, PipelinePhase.PLAYER_TRACKING, 1.0)

        # ── Shuttle trail overlay — background, does not block MS-TCN ───
        # Modifies _tracked.mp4 in-place AFTER _tracked_web.mp4 is already
        # written, so there is no race with the web-compress step above.
        if shuttle_csv and shuttle_csv.exists():
            trail_proc = await asyncio.create_subprocess_exec(
                *CONDA_PYTHON, f"{PROLENS_ROOT}/phase1/add_shuttle_trail.py",
                "--video",   str(phase1_dir / f"{stem}_tracked.mp4"),
                "--shuttle", str(shuttle_csv),
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
                cwd=PROLENS_ROOT,
            )
            print(f"[pipeline] Shuttle trail overlay running in background (pid={trail_proc.pid})")

        # ── Lane 3: MS-TCN (ACTIVE — sole source) ───────────────────────
        # Full cascade: S1 (break/active) → S2 (shot boundaries) → S3 (12 shot types)
        # Produces rally segments + shot detections + shot classifications.
        #
        # Lane 1 (rule-based) and Lane 2 (V-JEPA) are DISABLED.
        # Re-enable them here and add their outputs to fuse_args below
        # once sufficient training data is available.
        await _update_phase(job_manager, job_id, PipelinePhase.RALLY_SEGMENTATION)
        R = {}  # shared results dict

        if not Path(MSTCN_STAGE1).exists():
            raise RuntimeError(
                f"MS-TCN Stage 1 model not found: {MSTCN_STAGE1}\n"
                "Train the model before running the pipeline."
            )

        mstcn_dir.mkdir(parents=True, exist_ok=True)
        mstcn_out = mstcn_dir / f"{stem}_mstcn_shots.json"
        mstcn_cmd = [
            *CONDA_PYTHON, MSTCN_SCRIPT,
            "--tracks", str(tracks_players),
            "--court",  str(court_config_path),
            "--output", str(mstcn_out),
        ]
        if shuttle_csv and shuttle_csv.exists():
            mstcn_cmd += ["--shuttle", str(shuttle_csv)]

        # MS-TCN is a single black-box subprocess (no stdout progress).
        # Ticker advances the bar 0.1 → 0.85 over ~3 min so the UI isn't frozen.
        await _update_progress(job_manager, job_id, PipelinePhase.RALLY_SEGMENTATION, 0.1)
        ticker = asyncio.create_task(
            _progress_ticker(job_manager, job_id, PipelinePhase.RALLY_SEGMENTATION,
                             start=0.1, end=0.85, duration=180)
        )
        try:
            await _run_subprocess(*mstcn_cmd, cwd=PROLENS_ROOT)
        finally:
            ticker.cancel()
        R["lane3_mstcn_json"] = mstcn_out
        await _update_progress(job_manager, job_id, PipelinePhase.RALLY_SEGMENTATION, 0.9)

        # ── Debug artifacts: shot clips + timeline chart (non-fatal) ────
        clips_dir = results_dir / "phase3" / "clips"
        await _run_nonfatal_subprocess(
            *CONDA_PYTHON, f"{PROLENS_ROOT}/phase3/extract_shot_clips.py",
            "--shots",  str(mstcn_out),
            "--video",  video,
            "--output", str(clips_dir),
            label="mstcn_shot_clips",
        )
        await _run_nonfatal_subprocess(
            *CONDA_PYTHON, f"{PROLENS_ROOT}/experiments/exp007_rtmpose/generate_timeline.py",
            "--shots",  str(mstcn_out),
            "--output", str(mstcn_dir / "mstcn_timeline.png"),
            label="mstcn_timeline",
        )
        await _update_progress(job_manager, job_id, PipelinePhase.RALLY_SEGMENTATION, 1.0)
        await _update_progress(job_manager, job_id, PipelinePhase.SHOT_ANALYSIS, 1.0)
        await _update_progress(job_manager, job_id, PipelinePhase.VJEPA2_CLASSIFICATION, 1.0)

        # ── Phase 5: Fusion ───────────────────────────────────────────────
        await _update_phase(job_manager, job_id, PipelinePhase.TACTICAL_FUSION)
        await _update_progress(job_manager, job_id, PipelinePhase.TACTICAL_FUSION, 0.1)

        final_json = results_dir / "match_analysis_final.json"
        fuse_args  = [
            *CONDA_PYTHON, "phase5/fuse_results.py",
            "--output", str(final_json),
            "--mstcn-shots", str(R["lane3_mstcn_json"]),
            # lane1: "--rule-rallies", "--rule-shots"   — add when lane1 is re-enabled
            # lane2: "--ai-rallies", "--vjepa-classification" — add when lane2 is re-enabled
        ]

        await _run_subprocess(*fuse_args, cwd=PROLENS_ROOT)
        await _update_progress(job_manager, job_id, PipelinePhase.TACTICAL_FUSION, 0.4)

        # generate_video is the longest step in Phase 5 — tick it too
        await _update_progress(job_manager, job_id, PipelinePhase.TACTICAL_FUSION, 0.45)
        ticker5 = asyncio.create_task(
            _progress_ticker(job_manager, job_id, PipelinePhase.TACTICAL_FUSION,
                             start=0.45, end=0.95, duration=120)
        )
        try:
            await _run_subprocess(
                *CONDA_PYTHON, "phase5/generate_video.py",
                "--input",  str(final_json),
                "--video",  video,
                "--output", str(results_dir / f"{stem}_annotated.mp4"),
                cwd=PROLENS_ROOT,
            )
        finally:
            ticker5.cancel()
        await _update_progress(job_manager, job_id, PipelinePhase.TACTICAL_FUSION, 1.0)

        # ── Finalize ──────────────────────────────────────────────────────
        state = job_manager.get(job_id)
        state.status = JobStatus.COMPLETED
        job_manager.set(job_id, state)

    except Exception as e:
        state = job_manager.get(job_id)
        state.status = JobStatus.FAILED
        state.error = f"{type(e).__name__}: {str(e)}\n{traceback.format_exc()[-500:]}"
        job_manager.set(job_id, state)


async def _run_subprocess(*args, cwd: str = None) -> str:
    """Run a shell command asynchronously, return stdout."""
    proc = await asyncio.create_subprocess_exec(
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        cwd=cwd,
    )
    stdout, stderr = await proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {stderr.decode()[-1000:]}")
    return stdout.decode()


async def _run_nonfatal_subprocess(*args, cwd: str = None, label: str = "debug") -> None:
    """Run a command asynchronously; log failures instead of raising."""
    try:
        await _run_subprocess(*args, cwd=cwd)
    except Exception as exc:
        print(f"[pipeline] WARNING: non-fatal step '{label}' failed: {exc}")


async def _progress_ticker(job_manager, job_id: str, phase: PipelinePhase,
                           start: float, end: float, duration: float) -> None:
    """Smoothly advance phase progress from `start` to `end` over `duration` seconds.

    Cancelled by the caller once the real work finishes. Designed for long
    black-box subprocesses (MS-TCN, generate_video) that emit no progress signal.
    """
    steps = max(int(duration / 2), 1)   # update every ~2 s
    delta = (end - start) / steps
    current = start
    try:
        for _ in range(steps):
            await asyncio.sleep(duration / steps)
            current = min(current + delta, end)
            await _update_progress(job_manager, job_id, phase, current)
    except asyncio.CancelledError:
        pass


async def _update_phase(job_manager, job_id: str, phase: PipelinePhase):
    state = job_manager.get(job_id)
    state.current_phase = phase
    job_manager.set(job_id, state)


async def _update_progress(job_manager, job_id: str, phase: PipelinePhase, progress: float):
    state = job_manager.get(job_id)
    state.phase_progress[phase.value] = progress
    job_manager.set(job_id, state)
