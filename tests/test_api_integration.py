"""FastAPI API integration tests covering all modular routers, security, and jobs.

Uses an in-process ASGI test client so tests exercise full FastAPI routing,
middleware (CORS), validation, and handlers without requiring external HTTP libs.
"""

import asyncio
import json
import time
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlencode

from backend.main import app
from backend.core.config import settings
from backend.core.security import sanitize_filename


class SimpleASGIClient:
    """Minimal synchronous ASGI client for FastAPI integration testing."""

    def __init__(self, asgi_app: Any) -> None:
        self.app = asgi_app

    def request(
        self,
        method: str,
        path: str,
        json_body: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Tuple[int, Dict[str, str], Any]:
        body_bytes = b""
        req_headers = {k.lower(): v for k, v in (headers or {}).items()}
        if json_body is not None:
            body_bytes = json.dumps(json_body).encode("utf-8")
            req_headers.setdefault("content-type", "application/json")
        req_headers.setdefault("host", "testserver")

        query_string = urlencode(params).encode("utf-8") if params else b""
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method.upper(),
            "scheme": "http",
            "path": path,
            "raw_path": path.encode("utf-8"),
            "query_string": query_string,
            "headers": [(k.encode("latin-1"), v.encode("latin-1")) for k, v in req_headers.items()],
            "client": ("127.0.0.1", 12345),
            "server": ("testserver", 80),
        }

        status_code = 500
        resp_headers: Dict[str, str] = {}
        chunks = []
        body_sent = False

        async def receive() -> Dict[str, Any]:
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            return {"type": "http.disconnect"}

        async def send(message: Dict[str, Any]) -> None:
            nonlocal status_code, resp_headers
            if message["type"] == "http.response.start":
                status_code = message["status"]
                resp_headers = {
                    k.decode("latin-1").lower(): v.decode("latin-1")
                    for k, v in message.get("headers", [])
                }
            elif message["type"] == "http.response.body":
                chunks.append(message.get("body", b""))

        asyncio.run(self.app(scope, receive, send))
        raw = b"".join(chunks)
        try:
            parsed = json.loads(raw.decode("utf-8")) if raw else None
        except Exception:
            parsed = raw.decode("utf-8", errors="replace")
        return status_code, resp_headers, parsed


client = SimpleASGIClient(app)


def test_root_and_health() -> None:
    status, _, body = client.request("GET", "/")
    assert status == 200
    assert body["status"] == "active"

    status, _, health = client.request("GET", "/health")
    assert status == 200
    assert health["status"] == "healthy"


def test_system_info_and_journey() -> None:
    status, _, info = client.request("GET", "/api/v1/info")
    assert status == 200
    assert "python_version" in info
    assert "device" in info

    status, _, journey = client.request("GET", "/api/v1/journey")
    assert status == 200
    assert "stages" in journey and len(journey["stages"]) > 0

    status, _, _ = client.request("GET", "/api/v1/workspace/overview")
    assert status == 200


def test_cors_no_wildcard_with_credentials() -> None:
    assert "*" not in settings.cors_origins
    status, headers, _ = client.request(
        "OPTIONS",
        "/health",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert status == 200
    assert headers.get("access-control-allow-origin") == "http://localhost:3000"


def test_filename_sanitization_prevents_traversal() -> None:
    assert sanitize_filename("../../etc/passwd") == "passwd"
    assert sanitize_filename("..\\..\\secret.txt") == "secret.txt"
    assert sanitize_filename("normal_file-1.txt") == "normal_file-1.txt"


def test_ingest_text_and_list_files() -> None:
    status, _, body = client.request(
        "POST",
        "/api/v1/data/ingest-text",
        json_body={
            "filename": "../test_integration_note.txt",
            "text": "Bu bir entegrasyon testi metnidir. Transformer ve attention mekanizmasi.",
        },
    )
    assert status == 200
    record = body.get("record", body)
    if isinstance(record, dict) and "filename" in record:
        assert ".." not in record["filename"]
        assert record["filename"] == "test_integration_note.txt"
    status, _, _ = client.request("GET", "/api/v1/data/files")
    assert status == 200


def test_tokenizer_endpoints() -> None:
    status, _, _ = client.request("GET", "/api/v1/tokenizer/models")
    assert status == 200

    status, _, enc = client.request(
        "POST",
        "/api/v1/tokenizer/encode",
        json_body={"text": "Yapay zeka sistemleri", "add_special_tokens": True},
    )
    assert status == 200
    assert "token_ids" in enc or "tokens" in enc


def test_core_ml_and_simulators_endpoints() -> None:
    status, _, _ = client.request(
        "POST",
        "/api/v1/simulators/attention",
        json_body={"tokens": ["Yapay", "zeka", "modelleri"]},
    )
    assert status == 200

    status, _, _ = client.request("GET", "/api/v1/atlas/catalog")
    assert status == 200

    status, _, _ = client.request("GET", "/api/v1/rag/stats")
    assert status == 200

    status, _, _ = client.request(
        "POST",
        "/api/v1/security/tools/validate",
        json_body={"tool_name": "read_file", "arguments": {"path": "../../etc/passwd"}},
    )
    assert status == 200


def test_async_training_job_lifecycle() -> None:
    status, _, submit = client.request(
        "POST",
        "/api/v1/training/run-async",
        json_body={"epochs": 1, "steps_per_epoch": 2, "learning_rate": 0.01},
    )
    assert status == 200
    job_id = submit["job_id"]

    final_status = None
    for _ in range(40):
        poll_status, _, poll_body = client.request("GET", f"/api/v1/jobs/{job_id}")
        assert poll_status == 200
        final_status = poll_body["status"]
        if final_status in ("completed", "failed"):
            break
        time.sleep(0.1)

    assert final_status == "completed"
    list_status, _, jobs_list = client.request("GET", "/api/v1/jobs")
    assert list_status == 200
    assert jobs_list["total"] >= 1
