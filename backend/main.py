"""
ProLens.ai — FastAPI Backend
Professional badminton match analysis powered by V-JEPA 2
"""
import os
import uuid
import asyncio
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse

from routers import upload, court, players, pipeline, results
from services.job_manager import JobManager

# ── Config ──────────────────────────────────────────────────────────────
BASE_DIR = Path(os.getenv("PROLENS_DATA_DIR", "/home/ubuntu/vjepa2/prolens"))
UPLOAD_DIR = BASE_DIR / "uploads"
RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR = BASE_DIR / "models"
FRONTEND_DIR = Path(os.getenv("PROLENS_FRONTEND_DIR", "/home/ubuntu/vjepa2/prolens/frontend/dist"))

# YOLO training bank — court keypoint annotations from manual corrections
YOLO_TRAINING_BANK_DIR = Path(os.getenv(
    "YOLO_TRAINING_BANK_DIR",
    "/home/ubuntu/vjepa2/prolens/experiments/exp002_auto_court_detection/training_bank",
))

# V-JEPA 2 training bank — raw + near + far videos, staged for offline annotation
VJEPA_TRAINING_BANK_DIR = Path(os.getenv(
    "VJEPA_TRAINING_BANK_DIR",
    "/home/ubuntu/vjepa2/prolens/videoPreprocessor/training_bank",
))

for d in [
    UPLOAD_DIR, RESULTS_DIR,
    YOLO_TRAINING_BANK_DIR / "images", YOLO_TRAINING_BANK_DIR / "annotations",
    VJEPA_TRAINING_BANK_DIR,
]:
    d.mkdir(parents=True, exist_ok=True)


# ── Lifespan ────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Warm up models on startup, cleanup on shutdown."""
    print("🏸 ProLens starting up...")
    # Pre-load court detection model (YOLOv8 keypoints)
    job_state_dir = BASE_DIR / "job_states"
    job_state_dir.mkdir(parents=True, exist_ok=True)
    app.state.job_manager = JobManager(persist_dir=str(job_state_dir))
    app.state.config = {
        "upload_dir": UPLOAD_DIR,
        "results_dir": RESULTS_DIR,
        "models_dir": MODELS_DIR,
        "court_model": str(MODELS_DIR / "court_kp_v6_merged" / "weights" / "best.pt"),
        "vjepa2_checkpoint": str(BASE_DIR / "runs" / "serve_v2" / "best.pt"),
        "yolo_training_bank_dir": YOLO_TRAINING_BANK_DIR,
        "vjepa_training_bank_dir": VJEPA_TRAINING_BANK_DIR,
    }
    print("✅ ProLens ready")
    yield
    print("🛑 ProLens shutting down...")


# ── App ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title="ProLens.ai",
    description="AI-powered badminton match analysis",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Dev mode: allow all origins (lock down for production)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routers ─────────────────────────────────────────────────────────────
app.include_router(upload.router, prefix="/api/upload", tags=["upload"])
app.include_router(court.router, prefix="/api/court", tags=["court"])
app.include_router(players.router, prefix="/api/players", tags=["players"])
app.include_router(pipeline.router, prefix="/api/pipeline", tags=["pipeline"])
app.include_router(results.router, prefix="/api/results", tags=["results"])


# ── Health ──────────────────────────────────────────────────────────────
@app.get("/api/health")
async def health():
    return {"status": "ok", "gpu": _check_gpu()}


def _check_gpu():
    try:
        import subprocess
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5,
        )
        if r.returncode == 0:
            parts = r.stdout.strip().split(", ")
            return {"name": parts[0], "mem_used": parts[1], "mem_total": parts[2]}
    except Exception:
        pass
    return None


# ── Serve React frontend (production) ──────────────────────────────────
if FRONTEND_DIR.exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIR / "assets"), name="assets")

    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str):
        """Catch-all: serve index.html for client-side routing."""
        file_path = FRONTEND_DIR / full_path
        if file_path.is_file():
            return FileResponse(file_path)
        return FileResponse(FRONTEND_DIR / "index.html")
