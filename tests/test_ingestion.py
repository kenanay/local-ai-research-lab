"""
Ingestion Modülü Birim Testleri
"""

import tempfile
import pytest
from pathlib import Path

from src.ingestion.parsers import TextParser, MarkdownParser, CSVParser, ParserRegistry
from src.ingestion.pipeline import IngestionPipeline


def test_text_parser():
    parser = TextParser()
    content = "Yapay zeka modelleri veriden öğrenir.\nİkinci satır.".encode("utf-8")
    result = parser.parse("ornek.txt", content)
    
    assert result["parser_name"] == "plain_text_parser"
    assert result["word_count"] == 7
    assert result["line_count"] == 2
    assert "Yapay zeka" in result["extracted_text"]


def test_markdown_parser():
    parser = MarkdownParser()
    content = "# Başlık\n\nBu bir test belgesidir.\n## Alt Başlık".encode("utf-8")
    result = parser.parse("doc.md", content)

    assert result["parser_name"] == "markdown_parser"
    assert result["metadata"]["header_count"] == 2


def test_csv_parser():
    parser = CSVParser()
    content = "isim,yas,sehir\nAhmet,25,Ankara\nMehmet,30,Istanbul".encode("utf-8")
    result = parser.parse("data.csv", content)

    assert result["parser_name"] == "csv_parser"
    assert result["metadata"]["row_count"] == 2
    assert "isim" in result["metadata"]["columns"]


def test_ingestion_pipeline():
    with tempfile.TemporaryDirectory() as tmpdir:
        pipeline = IngestionPipeline(data_root=tmpdir)
        sample_text = "Transformer ve Attention mekanizması araştırması."
        
        result = pipeline.ingest_file("research.txt", sample_text.encode("utf-8"))
        
        assert result["status"] == "success"
        assert result["record"]["filename"] == "research.txt"
        assert result["record"]["id"].startswith("DOC-")
        assert len(result["record"]["sha256"]) == 64
        assert "what_done" in result["pedagogy"]

        # List files
        files = pipeline.list_files()
        assert len(files) == 1
        assert files[0]["id"] == result["record"]["id"]
