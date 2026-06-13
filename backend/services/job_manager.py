"""Job state manager — in-memory with JSON persistence."""
import json
from pathlib import Path
from threading import Lock
from models.schemas import JobState


class JobManager:
    """Thread-safe in-memory job store with optional disk persistence."""

    def __init__(self, persist_dir: str | None = None):
        self._jobs: dict[str, JobState] = {}
        self._lock = Lock()
        self._persist_dir = Path(persist_dir) if persist_dir else None

    def get(self, job_id: str) -> JobState | None:
        with self._lock:
            state = self._jobs.get(job_id)
            if state is None and self._persist_dir:
                p = self._persist_dir / f"{job_id}.json"
                if p.exists():
                    state = JobState(**json.loads(p.read_text()))
                    self._jobs[job_id] = state
            return state

    def set(self, job_id: str, state: JobState):
        with self._lock:
            self._jobs[job_id] = state
            if self._persist_dir:
                self._persist_dir.mkdir(parents=True, exist_ok=True)
                (self._persist_dir / f"{job_id}.json").write_text(
                    state.model_dump_json(indent=2)
                )

    def delete(self, job_id: str):
        with self._lock:
            self._jobs.pop(job_id, None)
            if self._persist_dir:
                p = self._persist_dir / f"{job_id}.json"
                p.unlink(missing_ok=True)

    def list_jobs(self) -> list[JobState]:
        with self._lock:
            return list(self._jobs.values())
