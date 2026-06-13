"""Pydantic schemas for ProLens API."""
from __future__ import annotations
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


# ── Court ───────────────────────────────────────────────────────────────
class CourtKeypoint(BaseModel):
    x: float
    y: float
    confidence: float = 0.0
    group: str = ""
    label: str = ""


class CourtDetectionResult(BaseModel):
    keypoints: list[CourtKeypoint]
    homography: list[list[float]] | None = None
    reprojection_error_m: float | None = None
    bbox: list[float] | None = None  # [x1, y1, x2, y2] court bounding box
    auto_detected: bool = True


class CourtCorrectionRequest(BaseModel):
    job_id: str | None = None  # optional — job_id comes from URL path param
    keypoints: list[CourtKeypoint]


# ── Players ─────────────────────────────────────────────────────────────
class DetectedPlayer(BaseModel):
    track_id: int
    bbox: list[float]  # [x1, y1, x2, y2]
    court_position: str  # "near" or "far"
    thumbnail_url: str | None = None


class PlayerNamingRequest(BaseModel):
    job_id: str
    players: list[PlayerInfo]


class PlayerInfo(BaseModel):
    track_id: int
    name: str
    court_position: str  # "near" or "far"


# ── Pipeline / Job ──────────────────────────────────────────────────────
class JobStatus(str, Enum):
    UPLOADED = "uploaded"
    COURT_DETECTED = "court_detected"
    COURT_CONFIRMED = "court_confirmed"
    PLAYERS_NAMED = "players_named"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class PipelinePhase(str, Enum):
    COURT_DETECTION = "court_detection"
    PLAYER_TRACKING = "player_tracking"
    RALLY_SEGMENTATION = "rally_segmentation"
    VJEPA2_CLASSIFICATION = "vjepa2_classification"
    SHOT_ANALYSIS = "shot_analysis"
    TACTICAL_FUSION = "tactical_fusion"


class JobState(BaseModel):
    job_id: str
    status: JobStatus = JobStatus.UPLOADED
    current_phase: PipelinePhase | None = None
    phase_progress: dict[str, float] = {}  # phase -> 0.0-1.0
    video_path: str | None = None
    video_meta: VideoMeta | None = None
    court: CourtDetectionResult | None = None
    players: list[PlayerInfo] = []
    error: str | None = None


class VideoMeta(BaseModel):
    filename: str
    duration_s: float
    fps: float
    width: int
    height: int
    codec: str = ""
    size_mb: float = 0.0


# ── Results ─────────────────────────────────────────────────────────────
class RallyResult(BaseModel):
    rally_id: int
    start_frame: int
    end_frame: int
    start_time_s: float
    end_time_s: float
    duration_s: float
    server: str | None = None
    winner: str | None = None
    shot_count: int = 0
    shots: list[ShotResult] = []


class ShotResult(BaseModel):
    shot_id: int
    frame: int
    time_s: float
    player: str
    shot_type: str  # "smash", "drop", "clear", "net", "drive", "lift", "serve"
    confidence: float
    shuttle_speed_kmh: float | None = None
    placement: str | None = None  # "straight", "cross"


class MatchResults(BaseModel):
    job_id: str
    video_meta: VideoMeta
    rallies: list[RallyResult]
    player_stats: dict[str, PlayerStats]
    summary: MatchSummary


class PlayerStats(BaseModel):
    name: str
    court_position: str
    total_shots: int = 0
    shot_distribution: dict[str, int] = {}  # shot_type -> count
    avg_shuttle_speed_kmh: float | None = None
    rallies_won: int = 0
    rallies_lost: int = 0
    court_coverage_pct: float | None = None


class MatchSummary(BaseModel):
    total_rallies: int
    total_shots: int
    avg_rally_duration_s: float
    longest_rally_shots: int
    match_duration_s: float
