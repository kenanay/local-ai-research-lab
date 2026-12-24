"""Lightweight thread-pool job manager with SQLite persistence."""

from __future__ import annotations

import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from backend.core.db import lab_db


@dataclass
class JobRecord:
    job_id: str
    name: str
    status: str = "queued"  # queued | running | completed | failed
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    result: Optional[Any] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        duration_ms: Optional[float] = None
        if self.started_at is not None and self.finished_at is not None:
            duration_ms = round((self.finished_at - self.started_at) * 1000.0, 2)
        return {
            "job_id": self.job_id,
            "name": self.name,
            "status": self.status,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_ms": duration_ms,
            "result": self.result,
            "error": self.error,
        }


class JobManager:
    """Executes CPU/GPU-heavy tasks asynchronously and persists state to SQLite."""

    def __init__(self, max_workers: int = 2) -> None:
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="lab-job")
        self._lock = threading.RLock()
        self._jobs: Dict[str, JobRecord] = {}

    def submit(self, name: str, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> JobRecord:
        job_id = str(uuid.uuid4())[:12]
        record = JobRecord(job_id=job_id, name=name)
        with self._lock:
            self._jobs[job_id] = record
        lab_db.upsert_job(record.to_dict())

        def _runner() -> None:
            with self._lock:
                record.status = "running"
                record.started_at = time.time()
                snap = record.to_dict()
            lab_db.upsert_job(snap)
            try:
                output = fn(*args, **kwargs)
                with self._lock:
                    record.result = output
                    record.status = "completed"
                    record.finished_at = time.time()
                    snap = record.to_dict()
                lab_db.upsert_job(snap)
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    record.error = str(exc)
                    record.status = "failed"
                    record.finished_at = time.time()
                    snap = record.to_dict()
                lab_db.upsert_job(snap)

        self._executor.submit(_runner)
        return record

    def get(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            record = self._jobs.get(job_id)
            if record is not None:
                return record.to_dict()
        return lab_db.get_job(job_id)

    def list_jobs(self, limit: int = 50) -> List[Dict[str, Any]]:
        return lab_db.list_jobs(limit=limit)


job_manager = JobManager(max_workers=2)
