"""
Ingestion Modülü

Ham veri alma (PDF, TXT, DOCX, CSV vb.), SHA-256 doğrulama,
manifest ve data lineage katmanı.
"""

from .parsers import (
    BaseParser,
    TextParser,
    MarkdownParser,
    CSVParser,
    PDFParser,
    ParserRegistry
)
from .pipeline import IngestionPipeline

__all__ = [
    "BaseParser",
    "TextParser",
    "MarkdownParser",
    "CSVParser",
    "PDFParser",
    "ParserRegistry",
    "IngestionPipeline"
]
