"""Tests for normalization, quality, embeddings modules and SQLite persistence."""

from pathlib import Path
from src.normalization import TextNormalizer
from src.quality import DataQualityAnalyzer
from src.embeddings import EmbeddingLab
from backend.core.db import LabDatabase


def test_text_normalizer() -> None:
    norm = TextNormalizer(unicode_form="NFKC", lowercase=True)
    out, report = norm.normalize("  Merhaba\x00   Dünya!!\r\n\r\n\r\nTest  ")
    assert out == "merhaba dünya!!\n\ntest"
    assert report.removed_control_chars == 1
    assert report.collapsed_whitespace >= 2
    assert report.lowercased is True


def test_data_quality_analyzer() -> None:
    analyzer = DataQualityAnalyzer()
    good = analyzer.assess(
        "Transformer mimarisi, self-attention mekanizması sayesinde uzun dizilerdeki "
        "bağlamsal ilişkileri paralel olarak modelleyebilir."
    )
    assert good.passed is True
    assert good.score >= 0.8

    bad = analyzer.assess("12345 !!!")
    assert bad.passed is False
    assert len(bad.issues) >= 2


def test_embedding_lab_similarity() -> None:
    lab = EmbeddingLab(dim=64)
    res = lab.similarity_matrix(
        ["Transformer attention mekanizması", "Transformer attention modeli", "Mutfak yemek tarifi"]
    )
    sim = res["similarity_matrix"]
    assert sim[0][0] == 1.0
    assert sim[0][1] > sim[0][2]


def test_sqlite_lab_database(tmp_path: Path) -> None:
    db = LabDatabase(db_path=tmp_path / "test_lab.db")
    db.upsert_job(
        {
            "job_id": "job-1",
            "name": "test_job",
            "status": "completed",
            "created_at": 100.0,
            "started_at": 100.5,
            "finished_at": 101.0,
            "result": {"loss": 0.42},
            "error": None,
        }
    )
    loaded = db.get_job("job-1")
    assert loaded is not None
    assert loaded["status"] == "completed"
    assert loaded["result"]["loss"] == 0.42
    assert loaded["duration_ms"] == 500.0

    db.set_kv("mlops", "active_model", {"name": "mini-gpt", "version": 1})
    active = db.get_kv("mlops", "active_model")
    assert active is not None
    assert active["name"] == "mini-gpt"


def test_opt_in_persistence_and_report_export() -> None:
    from tests.test_api_integration import client

    # Persistence toggle + snapshot
    st, _, body = client.request("POST", "/api/v1/system/persistence", json_body={"enabled": True})
    assert st == 200 and body["enabled"] is True

    st, _, saved = client.request(
        "POST",
        "/api/v1/system/snapshots",
        json_body={"namespace": "rag", "key": "ci_test_idx", "payload": {"chunks": 12}},
    )
    assert st == 200 and saved["saved"] is True

    st, _, loaded = client.request("GET", "/api/v1/system/snapshots/rag/ci_test_idx")
    assert st == 200 and loaded["payload"]["chunks"] == 12

    # Markdown report export
    st, _, md = client.request(
        "POST",
        "/api/v1/export/report",
        json_body={
            "title": "Mini-GPT Eval Raporu",
            "category": "evaluation",
            "summary": "Perplexity ve F1 doğrulama sonuçları.",
            "metrics": {"perplexity": 14.2, "f1": 0.87},
            "format": "markdown",
        },
    )
    assert st == 200
    assert md["format"] == "markdown"
    assert "# Mini-GPT Eval Raporu" in md["content"]
    assert "`perplexity`" in md["content"]

    # JSON report export
    st, _, js = client.request(
        "POST",
        "/api/v1/export/report",
        json_body={"title": "Security Audit", "category": "security", "format": "json"},
    )
    assert st == 200 and js["format"] == "json" and js["filename"].endswith(".json")
