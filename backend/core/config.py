"""Backend application settings loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List


def _parse_origins(raw: str | None) -> List[str]:
    if not raw:
        return ["http://localhost:3000", "http://127.0.0.1:3000"]
    origins = [item.strip() for item in raw.split(",") if item.strip() and item.strip() != "*"]
    return origins or ["http://localhost:3000", "http://127.0.0.1:3000"]


@dataclass(frozen=True)
class Settings:
    app_title: str = "Local AI Research Lab API"
    app_description: str = (
        "Local-First AI Systems Research & Learning Platform — "
        "Mimari & Geliştirme: Kenan AY (Kütahya-TÜRKİYE, 2026)"
    )
    app_version: str = "1.2.0"
    author: str = "Kenan AY"
    location: str = "Kütahya-TÜRKİYE"
    year: int = 2026
    environment: str = field(default_factory=lambda: os.getenv("APP_ENV", "local-first"))
    cors_origins: List[str] = field(
        default_factory=lambda: _parse_origins(
            os.getenv("CORS_ORIGINS") or os.getenv("ALLOWED_ORIGINS")
        )
    )
    data_root: str = field(default_factory=lambda: os.getenv("DATA_ROOT", "datasets"))
    tokenizers_dir: str = field(default_factory=lambda: os.getenv("TOKENIZERS_DIR", "tokenizers"))
    checkpoints_dir: str = field(default_factory=lambda: os.getenv("CHECKPOINTS_DIR", "checkpoints"))
    evaluations_dir: str = field(default_factory=lambda: os.getenv("EVALUATIONS_DIR", "evaluations"))
    db_path: str = field(default_factory=lambda: os.getenv("LAB_DB_PATH", "local_ai_lab.db"))
    persist_lab_state: bool = field(
        default_factory=lambda: os.getenv("PERSIST_LAB_STATE", "false").lower() in ("1", "true", "yes")
    )
    max_upload_bytes: int = field(
        default_factory=lambda: int(os.getenv("MAX_UPLOAD_MB", "25")) * 1024 * 1024
    )


settings = Settings()
