"""Results router — serve completed analysis data."""
import json
from pathlib import Path
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from models.schemas import JobStatus

router = APIRouter()


@router.get("/{job_id}")
async def get_results(job_id: str, request: Request):
    """Fetch full analysis results for a completed job."""
    results_dir = Path(request.app.state.config["results_dir"]) / job_id
    results_path = results_dir / "match_analysis_final.json"

    # Check job state if available (may be absent after server restart)
    state = request.app.state.job_manager.get(job_id)
    if state and state.status != JobStatus.COMPLETED:
        raise HTTPException(400, f"Job not complete: {state.status}")

    if not results_path.exists():
        raise HTTPException(404, "Results file not found")

    with open(results_path) as f:
        data = json.load(f)

    # Attach video URL — detect stem from job state or fall back to "source"
    stem = Path(state.video_path).stem if (state and state.video_path) else "source"
    for suffix in [f"{stem}_annotated_h264.mp4", f"{stem}_annotated.mp4",
                   "source_annotated_h264.mp4", "source_annotated.mp4"]:
        if (results_dir / suffix).exists():
            data["annotated_video_url"] = f"/api/results/{job_id}/video"
            break

    return JSONResponse(data)


@router.get("/{job_id}/video")
async def get_annotated_video(job_id: str, request: Request):
    """Serve the annotated match video (H264 preferred, raw fallback)."""
    config = request.app.state.config
    state = request.app.state.job_manager.get(job_id)
    results_dir = Path(config["results_dir"]) / job_id
    stem = Path(state.video_path).stem if state and state.video_path else "source"
    for candidate in [f"{stem}_annotated_h264.mp4", f"{stem}_annotated.mp4"]:
        p = results_dir / candidate
        if p.exists():
            return FileResponse(p, media_type="video/mp4")
    raise HTTPException(404, "Annotated video not found")


@router.get("/{job_id}/rallies/{rally_id}/clip")
async def get_rally_clip(job_id: str, rally_id: int, request: Request):
    """Return a trimmed video clip for a specific rally."""
    config = request.app.state.config
    clip_path = Path(config["results_dir"]) / job_id / "clips" / f"rally_{rally_id}.mp4"
    if not clip_path.exists():
        raise HTTPException(404, "Rally clip not found")
    return FileResponse(clip_path, media_type="video/mp4")


@router.get("/{job_id}/tracked-video")
async def get_tracked_video(job_id: str, request: Request):
    """Serve Phase 1 player tracking debug video (web-optimized preferred)."""
    config = request.app.state.config
    state = request.app.state.job_manager.get(job_id)
    results_dir = Path(config["results_dir"]) / job_id
    stem = Path(state.video_path).stem if state and state.video_path else "source"
    for candidate in [f"{stem}_tracked_web.mp4", f"{stem}_tracked.mp4",
                      "source_tracked_web.mp4", "source_tracked.mp4"]:
        p = results_dir / "phase1" / candidate
        if p.exists():
            return FileResponse(p, media_type="video/mp4")
    raise HTTPException(404, "Tracked video not found")


@router.get("/{job_id}/shots/{shot_idx}/clip")
async def get_shot_clip(job_id: str, shot_idx: int, request: Request):
    """Serve per-shot clip cut from MS-TCN clip_range (web-optimized)."""
    config = request.app.state.config
    clip_path = (Path(config["results_dir"]) / job_id
                 / "phase3" / "clips" / f"mstcn_shot_{shot_idx:03d}.mp4")
    if not clip_path.exists():
        raise HTTPException(404, f"mstcn_shot_{shot_idx:03d}.mp4 not found")
    return FileResponse(clip_path, media_type="video/mp4")


@router.get("/{job_id}/mstcn-timeline")
async def get_mstcn_timeline(job_id: str, request: Request):
    """Serve MS-TCN prediction timeline chart PNG."""
    config = request.app.state.config
    png_path = (Path(config["results_dir"]) / job_id
                / "mstcn_track" / "mstcn_timeline.png")
    if not png_path.exists():
        raise HTTPException(404, "MS-TCN timeline chart not found")
    return FileResponse(png_path, media_type="image/png")


@router.get("/{job_id}/heatmap/{player_name}")
async def get_heatmap(job_id: str, player_name: str, request: Request):
    """Return court heatmap image for a player."""
    config = request.app.state.config
    hm_path = Path(config["results_dir"]) / job_id / "heatmaps" / f"{player_name}.png"
    if not hm_path.exists():
        raise HTTPException(404, "Heatmap not found")
    return FileResponse(hm_path, media_type="image/png")
