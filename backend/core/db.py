"""SQLite persistence layer for background jobs and lab metadata."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.core.config import settings


class LabDatabase:
    """Thread-safe SQLite store for jobs and key-value lab artifacts."""

    def __init__(self, db_path: str | Path = settings.db_path) -> None:
        self.db_path = str(db_path)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    started_at REAL,
                    finished_at REAL,
                    result_json TEXT,
                    error TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS kv_store (
                    namespace TEXT NOT NULL,
                    key TEXT NOT NULL,
                    value_json TEXT NOT NULL,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (namespace, key)
                )
                """
            )
            conn.commit()

    def upsert_job(self, job_dict: Dict[str, Any]) -> None:
        result_json = (
            json.dumps(job_dict.get("result"), ensure_ascii=False, default=str)
            if job_dict.get("result") is not None
            else None
        )
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (job_id, name, status, created_at, started_at, finished_at, result_json, error)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    status=excluded.status,
                    started_at=excluded.started_at,
                    finished_at=excluded.finished_at,
                    result_json=excluded.result_json,
                    error=excluded.error
                """,
                (
                    job_dict["job_id"],
                    job_dict["name"],
                    job_dict["status"],
                    job_dict["created_at"],
                    job_dict.get("started_at"),
                    job_dict.get("finished_at"),
                    result_json,
                    job_dict.get("error"),
                ),
            )
            conn.commit()

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            return self._row_to_job(row) if row else None

    def list_jobs(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [self._row_to_job(r) for r in rows]

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> Dict[str, Any]:
        started = row["started_at"]
        finished = row["finished_at"]
        duration_ms = (
            round((finished - started) * 1000.0, 2)
            if started is not None and finished is not None
            else None
        )
        result = json.loads(row["result_json"]) if row["result_json"] else None
        return {
            "job_id": row["job_id"],
            "name": row["name"],
            "status": row["status"],
            "created_at": row["created_at"],
            "started_at": started,
            "finished_at": finished,
            "duration_ms": duration_ms,
            "result": result,
            "error": row["error"],
        }

    def set_kv(self, namespace: str, key: str, value: Any) -> None:
        payload = json.dumps(value, ensure_ascii=False, default=str)
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO kv_store (namespace, key, value_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(namespace, key) DO UPDATE SET
                    value_json=excluded.value_json,
                    updated_at=excluded.updated_at
                """,
                (namespace, key, payload, time.time()),
            )
            conn.commit()

    def get_kv(self, namespace: str, key: str) -> Optional[Any]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT value_json FROM kv_store WHERE namespace = ? AND key = ?",
                (namespace, key),
            ).fetchone()
            return json.loads(row["value_json"]) if row else None


lab_db = LabDatabase()
