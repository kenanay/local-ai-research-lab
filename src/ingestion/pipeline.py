"""
Ingestion Pipeline Modülü

Ham veri alma, SHA-256 parmak izi çıkarma, raw dizinine güvenli depolama,
manifest güncelleme ve pedagojik açıklama katmanını yönetir.
"""

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List, Optional

from .parsers import ParserRegistry

logger = logging.getLogger(__name__)

class IngestionPipeline:
    """Veri alma ve Data Lab manifest yöneticisi."""

    def __init__(self, data_root: str = "datasets"):
        self.data_root = Path(data_root)
        self.raw_docs_dir = self.data_root / "raw" / "documents"
        self.raw_tables_dir = self.data_root / "raw" / "tables"
        self.manifest_dir = self.data_root / "manifest"
        self.manifest_file = self.manifest_dir / "files.json"
        self.checksum_file = self.manifest_dir / "checksums.sha256"

        self._ensure_directories()

    def _ensure_directories(self) -> None:
        """Gerekli klasör yapısını hazırlar."""
        self.raw_docs_dir.mkdir(parents=True, exist_ok=True)
        self.raw_tables_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_dir.mkdir(parents=True, exist_ok=True)
        if not self.manifest_file.exists():
            self._save_manifest([])

    def _load_manifest(self) -> List[Dict[str, Any]]:
        """Mevcut manifest kayıtlarını okur."""
        if not self.manifest_file.exists():
            return []
        try:
            with open(self.manifest_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Manifest okuma hatası: {e}")
            return []

    def _save_manifest(self, items: List[Dict[str, Any]]) -> None:
        """Manifest dosyasını günceller."""
        with open(self.manifest_file, "w", encoding="utf-8") as f:
            json.dump(items, f, ensure_ascii=False, indent=2)

    def ingest_file(self, filename: str, content: bytes, source: str = "local_upload") -> Dict[str, Any]:
        """
        Yeni bir dosyayı sisteme kabul eder, parmak izini alır, raw havuzuna yazar ve manifest'e ekler.
        """
        # 1. SHA-256 Hash hesapla
        sha256_hash = hashlib.sha256(content).hexdigest()
        size_bytes = len(content)
        ext = Path(filename).suffix.lower()

        # 2. Medya tipi ve hedef dizin belirle
        is_table = ext in [".csv", ".tsv", ".xlsx"]
        media_type = "table" if is_table else "document"
        target_dir = self.raw_tables_dir if is_table else self.raw_docs_dir

        manifest_items = self._load_manifest()

        # Benzersiz ID üret (DOC-00000001 veya TAB-00000001)
        prefix = "TAB" if is_table else "DOC"
        matching_count = sum(1 for item in manifest_items if item.get("id", "").startswith(prefix))
        file_id = f"{prefix}-{str(matching_count + 1).padStart(8, '0') if hasattr(str, 'padStart') else str(matching_count + 1).zfill(8)}"

        # 3. Dosyayı raw dizinine sakla (ham haliyle)
        raw_filepath = target_dir / f"{file_id}_{filename}"
        with open(raw_filepath, "wb") as f:
            f.write(content)

        # 4. Parser çalıştır
        parser = ParserRegistry.get_parser(filename)
        parse_result = parser.parse(filename, content)

        # 5. Manifest kaydı oluştur
        record = {
            "id": file_id,
            "filename": filename,
            "relative_path": str(raw_filepath.relative_to(self.data_root.parent if self.data_root.is_absolute() else Path("."))),
            "media_type": media_type,
            "extension": ext,
            "sha256": sha256_hash,
            "size_bytes": size_bytes,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "source": source,
            "dataset_version": "v1.0-raw",
            "parser_name": parse_result.get("parser_name"),
            "parser_version": parse_result.get("parser_version"),
            "char_count": parse_result.get("char_count", 0),
            "word_count": parse_result.get("word_count", 0),
            "line_count": parse_result.get("line_count", 0),
            "metadata": parse_result.get("metadata", {}),
            "extracted_preview": parse_result.get("extracted_text", "")[:400]
        }

        # Tekrar kontrolü (aynı sha256 var mı?)
        existing_idx = next((i for i, item in enumerate(manifest_items) if item.get("sha256") == sha256_hash), None)
        if existing_idx is not None:
            manifest_items[existing_idx] = record
        else:
            manifest_items.append(record)

        self._save_manifest(manifest_items)

        # SHA-256 Checksum dosyasına ekle
        with open(self.checksum_file, "a", encoding="utf-8") as f:
            f.write(f"{sha256_hash}  {raw_filepath.name}\n")

        # 6. Pedagojik Açıklama Katmanı
        pedagogy = {
            "title": f"Dosya Alımı Tamamlandı: {filename}",
            "what_done": f"'{filename}' ({size_bytes:,} byte) ham veri havuzuna alındı ve {file_id} kimliği atandı.",
            "why_done": (
                "Ham verinin (raw/) bozulmadan korunması kuralı uygulandı. Dosyanın değiştirilmezliği "
                f"SHA-256 ({sha256_hash[:16]}...) parmak izi ile kilitlendi. İleride veri temizleme veya tokenizasyon "
                "hatası olsa dahi orijinal veri korunmuş olur."
            ),
            "lineage_step": f"Source ({source}) → raw/{media_type}s/ → Manifest ({self.manifest_file.name})",
            "hardware_aspect": f"Disk I/O streaming, Buffer RAM: {size_bytes} byte, Parser CPU döngüsü."
        }

        return {
            "status": "success",
            "record": record,
            "extracted_text": parse_result.get("extracted_text", ""),
            "pedagogy": pedagogy
        }

    def list_files(self) -> List[Dict[str, Any]]:
        """Manifest'teki tüm dosyaları listeler."""
        return self._load_manifest()

    def get_file(self, file_id: str) -> Optional[Dict[str, Any]]:
        """Belirli bir dosyanın manifest kaydını getirir."""
        manifest = self._load_manifest()
        for item in manifest:
            if item.get("id") == file_id:
                return item
        return None
