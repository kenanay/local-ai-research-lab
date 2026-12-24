"""Security and input validation utilities for file uploads and paths."""

from __future__ import annotations

import re
from pathlib import Path
from fastapi import HTTPException

from backend.core.config import settings

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._\-\u00C0-\u024F\u011E\u011F\u0130\u0131\u015E\u015F]")


def sanitize_filename(filename: str, default: str = "uploaded_file.txt") -> str:
    """Prevent path traversal and strip unsafe characters from user-supplied filenames."""
    if not filename or not filename.strip():
        return default
    # Strip any directory components (handles both POSIX and Windows separators)
    basename = Path(filename.replace("\\", "/")).name
    if basename in ("", ".", ".."):
        raise HTTPException(status_code=400, detail="Geçersiz dosya adı.")
    cleaned = _SAFE_FILENAME_RE.sub("_", basename).lstrip(".")
    if not cleaned:
        raise HTTPException(status_code=400, detail="Geçersiz dosya adı.")
    return cleaned[:200]


def validate_upload_size(content: bytes) -> None:
    """Reject uploads larger than the configured maximum size."""
    if len(content) > settings.max_upload_bytes:
        max_mb = settings.max_upload_bytes // (1024 * 1024)
        raise HTTPException(
            status_code=413,
            detail=f"Dosya boyutu izin verilen üst sınırı ({max_mb} MB) aşıyor.",
        )
