"""Court router — auto detection + manual correction with homography."""
import json
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from models.schemas import (
    CourtDetectionResult, CourtKeypoint, CourtCorrectionRequest,
    JobStatus, DetectedPlayer,
)

# Court coordinates lookup — used when building v6 annotation JSON
from services.court_detection import COURT_POINTS

router = APIRouter()

# Standard badminton court dimensions (meters)
COURT_REAL = {
    "width": 6.1,       # doubles
    "length": 13.4,
    "net_to_short": 1.98,
    "net_to_long": 3.88,  # back boundary from net = half court
    "singles_width": 5.18,
}


@router.post("/{job_id}/detect", response_model=CourtDetectionResult)
async def auto_detect_court(job_id: str, request: Request):
    """
    Run YOLOv8 keypoint model on first frame.
    Returns detected keypoints + computed homography.
    Model: runs/court_kp_v6_merged/weights/best.pt
    """
    job_manager = request.app.state.job_manager
    state = job_manager.get(job_id)
    if not state:
        raise HTTPException(404, "Job not found")
    if state.status not in (JobStatus.UPLOADED, JobStatus.COURT_DETECTED):
        raise HTTPException(400, f"Invalid state: {state.status}")

    config = request.app.state.config
    training_bank = Path(config["yolo_training_bank_dir"])
    frame_save_path = str(training_bank / "images" / f"{job_id}_median.jpg")

    from services.court_detection import detect_court
    result = await detect_court(
        video_path=state.video_path,
        model_path=config["court_model"],
        frame_save_path=frame_save_path,
    )

    state.court = result
    state.status = JobStatus.COURT_DETECTED
    job_manager.set(job_id, state)
    return result


@router.post("/{job_id}/correct", response_model=CourtDetectionResult)
async def correct_court(job_id: str, body: CourtCorrectionRequest, request: Request):
    """
    Accept user-corrected keypoints, recompute homography.
    Corrections become future training data.
    """
    job_manager = request.app.state.job_manager
    state = job_manager.get(job_id)
    if not state:
        raise HTTPException(404, "Job not found")

    from services.court_detection import compute_homography
    # Manual placements have confidence=0.0 (no YOLO score) but are fully trusted.
    # Boost confidence to 1.0 so compute_homography's >0.3 filter keeps them all.
    trusted_keypoints = [
        kp.model_copy(update={"confidence": 1.0}) if kp.x > 0 and kp.y > 0 else kp
        for kp in body.keypoints
    ]
    homography, error = compute_homography(trusted_keypoints)

    result = CourtDetectionResult(
        keypoints=trusted_keypoints,
        homography=homography,
        reprojection_error_m=error,
        auto_detected=False,
    )

    # ── Per-job correction record (existing) ──────────────────────────────
    config = request.app.state.config
    correction_dir = Path(config["upload_dir"]) / job_id / "corrections"
    correction_dir.mkdir(exist_ok=True)
    with open(correction_dir / "court_correction.json", "w") as f:
        json.dump(result.model_dump(), f, indent=2)

    # ── Training bank: v6 annotation JSON ─────────────────────────────────
    # Saved alongside the median frame (written at /detect time) so that
    # build_merged_v6.py / setup_dataset.py can ingest both for retraining.
    training_bank = Path(config["yolo_training_bank_dir"])
    image_file = f"{job_id}_median.jpg"
    pixel_points = {kp.label: [kp.x, kp.y] for kp in body.keypoints}
    annotation = {
        "job_id": job_id,
        "image_file": image_file,
        "image_size": [
            result.keypoints[0].x if result.keypoints else 0,  # placeholder; real size in image
        ],
        "pixel_points": pixel_points,
        "court_points_meters": {
            pid: COURT_POINTS[pid] for pid in pixel_points if pid in COURT_POINTS
        },
        "reprojection_error_m": result.reprojection_error_m,
        "mode": "manual",
        "source": "webapp_user_correction",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    # Resolve actual image dimensions from saved frame
    image_path = training_bank / "images" / image_file
    if image_path.exists():
        import cv2
        img = cv2.imread(str(image_path))
        if img is not None:
            annotation["image_size"] = [img.shape[1], img.shape[0]]  # [w, h]
    with open(training_bank / "annotations" / f"{job_id}_court.json", "w") as f:
        json.dump(annotation, f, indent=2)

    state.court = result
    state.status = JobStatus.COURT_CONFIRMED
    job_manager.set(job_id, state)
    return result


@router.get("/{job_id}/median_frame")
async def get_median_frame(job_id: str, request: Request):
    """
    Return the temporal-median frame JPEG that YOLO ran court detection on.
    This is the clean court image with players ghosted out — correct background
    for overlaying detected keypoints in the frontend.
    Saved at /detect time to the YOLO training bank.
    Returns 404 if /detect has not been called yet for this job.
    """
    from fastapi.responses import FileResponse
    config = request.app.state.config
    median_frame = Path(config["yolo_training_bank_dir"]) / "images" / f"{job_id}_median.jpg"
    if not median_frame.exists():
        raise HTTPException(404, "Median frame not found — run /detect first")
    return FileResponse(median_frame, media_type="image/jpeg")


@router.post("/{job_id}/confirm")
async def confirm_court(job_id: str, request: Request):
    """Confirm auto-detected court without corrections."""
    job_manager = request.app.state.job_manager
    state = job_manager.get(job_id)
    if not state:
        raise HTTPException(404, "Job not found")
    if not (state.court and state.court.homography):
        raise HTTPException(400, "Court detection must be run before confirming")
    state.status = JobStatus.COURT_CONFIRMED
    job_manager.set(job_id, state)
    return {"status": "confirmed", "job_id": job_id}


@router.get("/{job_id}/players", response_model=list[DetectedPlayer])
async def detect_players(job_id: str, request: Request):
    """
    Run RT-DETR on first few frames to find players,
    classify near/far court using homography.
    """
    job_manager = request.app.state.job_manager
    state = job_manager.get(job_id)
    if not state:
        raise HTTPException(404, "Job not found")
    if state.status not in (JobStatus.COURT_DETECTED, JobStatus.COURT_CONFIRMED):
        raise HTTPException(400, "Court must be detected first")

    from services.player_detection import detect_initial_players
    players = await detect_initial_players(
        video_path=state.video_path,
        homography=state.court.homography if state.court else None,
        upload_dir=Path(request.app.state.config["upload_dir"]) / job_id,
    )
    return players
