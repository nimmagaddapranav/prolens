"""Pipeline router — start processing and stream progress via SSE."""
import asyncio
import csv
import json
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from models.schemas import JobStatus, PipelinePhase

router = APIRouter()

PHASE_ORDER = [
    PipelinePhase.COURT_DETECTION,
    PipelinePhase.PLAYER_TRACKING,
    PipelinePhase.RALLY_SEGMENTATION,
    PipelinePhase.VJEPA2_CLASSIFICATION,
    PipelinePhase.SHOT_ANALYSIS,
    PipelinePhase.TACTICAL_FUSION,
]

# Phases that get a summary entry (court_detection is handled before pipeline starts)
_SUMMARY_PHASES = [
    "player_tracking",
    "rally_segmentation",
    "shot_analysis",
    "vjepa2_classification",
    "tactical_fusion",
]


def _read_phase_summary(phase: str, stem: str, results_dir: Path) -> dict | None:
    """
    Read a phase's output files and return a summary dict.
    Returns None if the phase output files don't exist yet.
    All reads are best-effort — any exception returns None.
    """
    try:
        if phase == "player_tracking":
            tracks_path = results_dir / "phase1" / f"{stem}_tracks.json"
            players_path = results_dir / "phase1" / f"{stem}_tracks_players.json"
            if not tracks_path.exists() or not players_path.exists():
                return None
            tracks = json.loads(tracks_path.read_text())
            players = json.loads(players_path.read_text())

            total_frames = tracks["metadata"]["total_frames"]

            # Count unique track IDs across all frames
            track_ids: set[int] = set()
            for frame in tracks.get("frames", []):
                for p in frame.get("players", []):
                    if isinstance(p, dict) and "track_id" in p:
                        track_ids.add(p["track_id"])

            # filtered_players: how many unique track IDs remain after player filter
            pf = players.get("metadata", {}).get("player_filter", {})
            filtered_ids = {v for k, v in pf.items() if k.endswith("_track_id")}
            filtered_players = len(filtered_ids) if filtered_ids else 2

            return {
                "total_tracks": len(track_ids),
                "filtered_players": filtered_players,
                "total_frames": total_frames,
            }

        elif phase == "rally_segmentation":
            rallies_path = results_dir / "phase2" / f"{stem}_rallies.json"
            shuttle_path = results_dir / "phase2" / f"{stem}_shuttle_filtered.csv"
            if not rallies_path.exists():
                return None
            rallies = json.loads(rallies_path.read_text())
            rally_count = len(rallies.get("rallies", []))

            shuttle_detections = 0
            if shuttle_path.exists():
                with open(shuttle_path, newline="") as f:
                    reader = csv.DictReader(f)
                    headers = {h.lower() for h in (reader.fieldnames or [])}
                    vis_col = "visibility" if "visibility" in headers else "visible"
                    for row in reader:
                        row_lower = {k.lower(): v for k, v in row.items()}
                        if int(float(row_lower.get(vis_col, 0))):
                            shuttle_detections += 1

            return {"rally_count": rally_count, "shuttle_detections": shuttle_detections}

        elif phase == "shot_analysis":
            shots_path = results_dir / "phase3" / f"{stem}_shots.json"
            if not shots_path.exists():
                return None
            shots_data = json.loads(shots_path.read_text())
            shots = shots_data.get("shots", [])
            rally_indices = {s["rally_idx"] for s in shots if "rally_idx" in s}
            return {"total_shots": len(shots), "rally_count": len(rally_indices)}

        elif phase == "vjepa2_classification":
            ma_path = results_dir / "match_analysis.json"
            if not ma_path.exists():
                return {"skipped": True, "reason": "no probe model"}
            ma = json.loads(ma_path.read_text())
            shots = ma.get("shots", [])
            classified = sum(
                1 for s in shots
                if s.get("classification") and s["classification"].get("shot_type")
            )
            return {"skipped": False, "classifications": classified}

        elif phase == "tactical_fusion":
            final_path = results_dir / "match_analysis_final.json"
            if not final_path.exists():
                return None
            final = json.loads(final_path.read_text())
            rallies = final.get("rallies", [])
            total_shots = sum(len(r.get("shots", [])) for r in rallies)
            annotated = results_dir / f"{stem}_annotated_h264.mp4"
            if not annotated.exists():
                annotated = results_dir / f"{stem}_annotated.mp4"
            has_video = annotated.exists()
            return {
                "rally_count": len(rallies),
                "total_shots": total_shots,
                "has_annotated_video": has_video,
                "annotated_video_path": str(annotated) if has_video else None,
            }

    except Exception:
        pass

    return None


def _build_phase_summaries(state, results_dir: Path) -> dict:
    """
    Return a dict with one key per summary phase.
    Populated (non-null) only when phase_progress for that phase == 1.0.
    """
    summaries: dict[str, dict | None] = {p: None for p in _SUMMARY_PHASES}
    if not state.video_path:
        return summaries

    stem = Path(state.video_path).stem
    progress = state.phase_progress

    for phase in _SUMMARY_PHASES:
        if progress.get(phase, 0.0) >= 1.0:
            summaries[phase] = _read_phase_summary(phase, stem, results_dir)

    return summaries


@router.post("/{job_id}/start")
async def start_pipeline(job_id: str, request: Request):
    """Kick off the full analysis pipeline as a background task."""
    job_manager = request.app.state.job_manager
    state = job_manager.get(job_id)
    if not state:
        raise HTTPException(404, "Job not found")
    if state.status == JobStatus.PROCESSING:
        raise HTTPException(409, "Already processing")
    if state.status not in (JobStatus.PLAYERS_NAMED, JobStatus.COURT_CONFIRMED):
        raise HTTPException(400, f"Not ready: {state.status}")

    # Ensure both near and far players are assigned before pipeline starts
    has_near = any(p.court_position == "near" for p in state.players)
    has_far  = any(p.court_position == "far"  for p in state.players)
    if not has_near or not has_far:
        missing = []
        if not has_near: missing.append("near")
        if not has_far:  missing.append("far")
        raise HTTPException(400, f"Missing player assignment: {missing}. Both near and far players must be named.")

    state.status = JobStatus.PROCESSING
    state.current_phase = PHASE_ORDER[0]
    state.phase_progress = {p.value: 0.0 for p in PHASE_ORDER}
    state.phase_progress[PipelinePhase.COURT_DETECTION.value] = 1.0
    job_manager.set(job_id, state)

    from services.pipeline_runner import run_pipeline
    asyncio.create_task(run_pipeline(job_id, request.app))

    return {"status": "started", "job_id": job_id}


@router.get("/{job_id}/status")
async def get_status(job_id: str, request: Request):
    """Poll current job status."""
    job_manager = request.app.state.job_manager
    state = job_manager.get(job_id)
    if not state:
        raise HTTPException(404, "Job not found")
    return state


@router.get("/{job_id}/stream")
async def stream_progress(job_id: str, request: Request):
    """SSE endpoint for real-time progress updates."""
    job_manager = request.app.state.job_manager
    config = request.app.state.config

    async def event_generator():
        last_payload = None
        tick = 0
        while True:
            state = job_manager.get(job_id)
            if not state:
                yield f"data: {json.dumps({'error': 'Job not found'})}\n\n"
                break

            results_dir = Path(config["results_dir"]) / job_id
            phase_summaries = _build_phase_summaries(state, results_dir)

            payload = {
                "status": state.status.value,
                "current_phase": state.current_phase.value if state.current_phase else None,
                "phase_progress": state.phase_progress,
                "phase_summaries": phase_summaries,
                "error": state.error,
            }

            serialised = json.dumps(payload)
            if serialised != last_payload:
                yield f"data: {serialised}\n\n"
                last_payload = serialised
            elif tick % 30 == 0:
                # Keepalive comment every ~15 s to prevent proxy/browser timeout
                # during long silent phases (TrackNetV3, Phase 1, MS-TCN).
                yield ": keepalive\n\n"

            if state.status in (JobStatus.COMPLETED, JobStatus.FAILED):
                break

            tick += 1
            await asyncio.sleep(0.5)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
