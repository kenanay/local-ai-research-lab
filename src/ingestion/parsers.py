"""
Veri Ingestion Parser'ları

TXT, MD, CSV, JSON ve PDF dosyalarını işleyen standart parser katmanı.
Pedagojik açıklama standardı ve metadata takibi ile uyumludur.
"""

import io
import csv
import json
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)

class BaseParser(ABC):
    """Tüm veri parser'ları için temel soyut sınıf."""
    name: str = "base_parser"
    version: str = "1.0.0"

    @abstractmethod
    def parse(self, filename: str, content: bytes) -> Dict[str, Any]:
        """
        Dosya içeriğini işler ve çıkarılmış metin ile metadata döndürür.
        """
        pass


class TextParser(BaseParser):
    """Düz metin (.txt, .log) dosyaları için parser."""
    name = "plain_text_parser"
    version = "1.1.0"

    def parse(self, filename: str, content: bytes) -> Dict[str, Any]:
        # Türkçe ve genel karakter kodlamalarını dene
        text = ""
        for encoding in ["utf-8", "utf-8-sig", "latin5", "iso-8859-9", "cp1254", "latin1"]:
            try:
                text = content.decode(encoding)
                break
            except UnicodeDecodeError:
                continue

        lines = text.splitlines()
        words = text.split()

        return {
            "parser_name": self.name,
            "parser_version": self.version,
            "extracted_text": text,
            "char_count": len(text),
            "word_count": len(words),
            "line_count": len(lines),
            "metadata": {
                "format": "plain_text",
                "preview": text[:300] + ("..." if len(text) > 300 else "")
            }
        }


class MarkdownParser(BaseParser):
    """Markdown (.md) dosyaları için yapısal parser."""
    name = "markdown_parser"
    version = "1.0.0"

    def parse(self, filename: str, content: bytes) -> Dict[str, Any]:
        text = content.decode("utf-8", errors="replace")
        lines = text.splitlines()
        headers = [line.strip() for line in lines if line.strip().startswith("#")]
        words = text.split()

        return {
            "parser_name": self.name,
            "parser_version": self.version,
            "extracted_text": text,
            "char_count": len(text),
            "word_count": len(words),
            "line_count": len(lines),
            "metadata": {
                "format": "markdown",
                "header_count": len(headers),
                "headers": headers[:10],
                "preview": text[:300] + ("..." if len(text) > 300 else "")
            }
        }


class CSVParser(BaseParser):
    """Tablosal CSV dosyaları için parser."""
    name = "csv_parser"
    version = "1.0.0"

    def parse(self, filename: str, content: bytes) -> Dict[str, Any]:
        text = content.decode("utf-8", errors="replace")
        sample = text[:2048]
        
        # Ayırıcı tespit et (virgül, noktalı virgül, tab)
        delimiter = ","
        if ";" in sample and sample.count(";") > sample.count(","):
            delimiter = ";"
        elif "\t" in sample:
            delimiter = "\t"

        reader = csv.reader(io.StringIO(text), delimiter=delimiter)
        rows = list(reader)
        headers = rows[0] if rows else []
        data_rows = rows[1:] if len(rows) > 1 else []

        summary_text = f"Sütunlar: {', '.join(headers)}\nToplam Satır: {len(data_rows)}"

        return {
            "parser_name": self.name,
            "parser_version": self.version,
            "extracted_text": summary_text,
            "char_count": len(text),
            "word_count": len(text.split()),
            "line_count": len(rows),
            "metadata": {
                "format": "csv_table",
                "delimiter": delimiter,
                "columns": headers,
                "column_count": len(headers),
                "row_count": len(data_rows),
                "sample_rows": data_rows[:3]
            }
        }


class PDFParser(BaseParser):
    """PDF dokümanları için pypdf tabanlı metin ve sayfa çıkarıcı."""
    name = "pdf_pypdf_parser"
    version = "1.2.0"

    def parse(self, filename: str, content: bytes) -> Dict[str, Any]:
        try:
            import pypdf
            reader = pypdf.PdfReader(io.BytesIO(content))
            num_pages = len(reader.pages)
            extracted_pages = []
            
            for i, page in enumerate(reader.pages):
                page_text = page.extract_text() or ""
                extracted_pages.append(f"--- Sayfa {i+1} ---\n{page_text}")

            full_text = "\n\n".join(extracted_pages)
            words = full_text.split()

            meta = reader.metadata or {}
            pdf_info = {
                "format": "pdf_document",
                "page_count": num_pages,
                "title": meta.get("/Title", "") if meta else "",
                "author": meta.get("/Author", "") if meta else "",
                "preview": full_text[:400] + ("..." if len(full_text) > 400 else "")
            }

            return {
                "parser_name": self.name,
                "parser_version": self.version,
                "extracted_text": full_text,
                "char_count": len(full_text),
                "word_count": len(words),
                "line_count": len(full_text.splitlines()),
                "metadata": pdf_info
            }
        except Exception as e:
            logger.error(f"PDF ayrıştırma hatası: {e}")
            return {
                "parser_name": self.name,
                "parser_version": self.version,
                "extracted_text": f"[PDF Metni Çıkarılamadı: {str(e)}]",
                "char_count": 0,
                "word_count": 0,
                "line_count": 0,
                "metadata": {
                    "format": "pdf_document",
                    "error": str(e)
                }
            }


class ParserRegistry:
    """Dosya uzantısına göre uygun parser'ı sağlayan fabrika sınıfı."""
    
    _parsers: Dict[str, BaseParser] = {
        ".txt": TextParser(),
        ".log": TextParser(),
        ".md": MarkdownParser(),
        ".csv": CSVParser(),
        ".pdf": PDFParser()
    }

    @classmethod
    def get_parser(cls, filename: str) -> BaseParser:
        ext = Path(filename).suffix.lower()
        return cls._parsers.get(ext, TextParser())
