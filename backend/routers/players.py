"""Players router — name assignment and thumbnails."""
from fastapi import APIRouter, HTTPException, Request
from models.schemas import PlayerNamingRequest, JobStatus

router = APIRouter()


@router.post("/{job_id}/name")
async def name_players(job_id: str, body: PlayerNamingRequest, request: Request):
    """Assign names to detected players."""
    job_manager = request.app.state.job_manager
    state = job_manager.get(job_id)
    if not state:
        raise HTTPException(404, "Job not found")

    state.players = body.players
    state.status = JobStatus.PLAYERS_NAMED
    job_manager.set(job_id, state)
    return {"status": "players_named", "players": [p.model_dump() for p in body.players]}
