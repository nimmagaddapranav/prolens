"""Upload router — accepts video, extracts metadata, returns job_id."""
import uuid
import shutil
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, HTTPException, Request
from models.schemas import JobState, JobStatus, VideoMeta

router = APIRouter()

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
MAX_SIZE_MB = 2048  # 2GB


@router.post("/video", response_model=JobState)
async def upload_video(request: Request, file: UploadFile = File(...)):
    """Upload a match video. Returns job_id for subsequent steps."""
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported format: {ext}. Use: {ALLOWED_EXTENSIONS}")

    job_id = str(uuid.uuid4())[:12]
    config = request.app.state.config
    job_dir = Path(config["upload_dir"]) / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    # Save raw upload, then transcode to H.264 for efficient processing
    raw_path = job_dir / f"source_raw{ext}"
    with open(raw_path, "wb") as buf:
        shutil.copyfileobj(file.file, buf)

    size_mb = raw_path.stat().st_size / (1024 * 1024)
    if size_mb > MAX_SIZE_MB:
        shutil.rmtree(job_dir)
        raise HTTPException(413, f"File too large: {size_mb:.1f}MB (max {MAX_SIZE_MB}MB)")

    # Transcode to H.264 — reduces mp4v/HEVC bloat by 60–80% with no visible quality loss
    video_path = job_dir / "source.mp4"
    await _transcode_h264(raw_path, video_path)
    raw_path.unlink()  # delete raw upload once transcoded

    # Extract video metadata
    meta = await _extract_meta(video_path)

    # Extract first frame as thumbnail
    await _extract_thumbnail(video_path, job_dir / "thumbnail.jpg")

    # Create job state
    job_manager = request.app.state.job_manager
    state = JobState(
        job_id=job_id,
        status=JobStatus.UPLOADED,
        video_path=str(video_path),
        video_meta=meta,
    )
    job_manager.set(job_id, state)

    return state


@router.get("/{job_id}/thumbnail")
async def get_thumbnail(job_id: str, request: Request):
    """Return first-frame thumbnail for court annotation."""
    from fastapi.responses import FileResponse
    config = request.app.state.config
    thumb = Path(config["upload_dir"]) / job_id / "thumbnail.jpg"
    if not thumb.exists():
        raise HTTPException(404, "Thumbnail not found")
    return FileResponse(thumb, media_type="image/jpeg")


@router.get("/{job_id}/frame/{frame_num}")
async def get_frame(job_id: str, frame_num: int, request: Request):
    """Extract and return a specific frame."""
    from fastapi.responses import Response
    config = request.app.state.config
    job_manager = request.app.state.job_manager
    state = job_manager.get(job_id)
    if not state:
        raise HTTPException(404, "Job not found")

    frame_bytes = await _extract_frame(state.video_path, frame_num)
    return Response(content=frame_bytes, media_type="image/jpeg")


async def _extract_meta(video_path: Path) -> VideoMeta:
    """Use ffprobe to extract video metadata."""
    import subprocess, json
    cmd = [
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_format", "-show_streams", str(video_path),
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        data = json.loads(r.stdout)
        vs = next(s for s in data["streams"] if s["codec_type"] == "video")
        duration = float(data["format"].get("duration", 0))
        fps_parts = vs.get("r_frame_rate", "30/1").split("/")
        fps = float(fps_parts[0]) / float(fps_parts[1]) if len(fps_parts) == 2 else 30.0
        return VideoMeta(
            filename=video_path.name,
            duration_s=round(duration, 2),
            fps=round(fps, 2),
            width=int(vs["width"]),
            height=int(vs["height"]),
            codec=vs.get("codec_name", ""),
            size_mb=round(video_path.stat().st_size / (1024 * 1024), 1),
        )
    except Exception as e:
        raise HTTPException(500, f"Failed to extract video metadata: {e}")


async def _extract_thumbnail(video_path: Path, output_path: Path):
    """Extract first frame as JPEG thumbnail."""
    import subprocess
    cmd = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-vf", "select=eq(n\\,0)", "-frames:v", "1",
        "-q:v", "2", str(output_path),
    ]
    subprocess.run(cmd, capture_output=True, timeout=30)


async def _extract_frame(video_path: str, frame_num: int) -> bytes:
    """Extract a specific frame as JPEG bytes."""
    import subprocess
    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-vf", f"select=eq(n\\,{frame_num})", "-frames:v", "1",
        "-f", "image2pipe", "-vcodec", "mjpeg", "pipe:1",
    ]
    r = subprocess.run(cmd, capture_output=True, timeout=30)
    if r.returncode != 0:
        raise HTTPException(500, f"Frame extraction failed")
    return r.stdout


async def _transcode_h264(input_path: Path, output_path: Path):
    """
    Re-encode to H.264 CRF 23. Converts bloated mp4v/HEVC uploads to
    efficient H.264 — typically 60–80% size reduction with no visible quality loss.
    Runs on GPU (h264_nvenc) if available, falls back to CPU (libx264).
    Timeout: 10 min (covers ~20 min match videos at fast preset).
    """
    import subprocess

    # Try GPU encode first (much faster on L40S)
    for vcodec in ("h264_nvenc", "libx264"):
        extra = ["-preset", "p4"] if vcodec == "h264_nvenc" else ["-preset", "fast"]
        cmd = [
            "ffmpeg", "-y", "-i", str(input_path),
            "-c:v", vcodec, *extra,
            "-crf" if vcodec == "libx264" else "-cq", "23",
            "-c:a", "aac", "-b:a", "128k",
            "-pix_fmt", "yuv420p",
            str(output_path),
        ]
        r = subprocess.run(cmd, capture_output=True, timeout=600)
        if r.returncode == 0:
            return
    raise HTTPException(500, "Video transcoding failed")
