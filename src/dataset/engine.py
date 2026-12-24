"""
Canonical Dataset Motoru (Dataset Engine)

Ham verileri temizleme, PII maskeleme ve tekilleştirme adımlarından geçirerek
modelden bağımsız kalıcı Canonical Dataset (Parquet ve JSONL) oluşturur.
"""

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List, Optional

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.cleaning.cleaner import TextCleaner
from src.pii.redactor import PIIRedactor
from src.deduplication.dedup import Deduplicator
from src.ingestion.pipeline import IngestionPipeline

logger = logging.getLogger(__name__)


class DatasetEngine:
    """Canonical Dataset oluşturucu ve yöneticisi."""

    def __init__(self, data_root: str = "datasets"):
        self.data_root = Path(data_root)
        self.raw_dir = self.data_root / "raw"
        self.normalized_dir = self.data_root / "normalized"
        self.manifest_dir = self.data_root / "manifest"
        
        self.canonical_parquet = self.normalized_dir / "canonical.parquet"
        self.canonical_jsonl = self.normalized_dir / "canonical.jsonl"
        
        self.cleaner = TextCleaner()
        self.redactor = PIIRedactor()
        self.deduplicator = Deduplicator(similarity_threshold=0.85)

        self._ensure_directories()

    def _ensure_directories(self) -> None:
        self.normalized_dir.mkdir(parents=True, exist_ok=True)

    def build_canonical_dataset(
        self,
        raw_items: Optional[List[Dict[str, Any]]] = None,
        redact_pii: bool = True,
        deduplicate: bool = True
    ) -> Dict[str, Any]:
        """
        Ham verileri Canonical Dataset'e dönüştürür.
        Eğer raw_items verilmezse, IngestionPipeline manifest'indeki dosyaları okur.
        """
        if raw_items is None:
            pipeline = IngestionPipeline(data_root=str(self.data_root))
            manifest = pipeline.list_files()
            raw_items = []
            for file_info in manifest:
                rel_path = file_info.get("relative_path", "")
                full_path = Path(rel_path)
                if not full_path.is_absolute():
                    full_path = Path(".") / rel_path
                
                text = ""
                if full_path.exists():
                    try:
                        with open(full_path, "r", encoding="utf-8", errors="replace") as f:
                            text = f.read()
                    except Exception as e:
                        logger.warning(f"Dosya okuma hatası {full_path}: {e}")
                
                if not text:
                    text = file_info.get("extracted_preview", "")
                
                raw_items.append({
                    "id": file_info.get("id"),
                    "filename": file_info.get("filename"),
                    "text": text,
                    "source": file_info.get("source", "raw_ingest")
                })

        initial_count = len(raw_items)
        if initial_count == 0:
            return {
                "status": "warning",
                "message": "İşlenecek ham veri bulunamadı. Önce Data Lab'den dosya yükleyin.",
                "canonical_count": 0
            }

        # 1. Adım: Temizleme & PII Maskeleme
        processed_candidates = []
        total_pii_found = 0
        total_chars_removed = 0

        for idx, item in enumerate(raw_items):
            raw_text = item.get("text", "")
            
            # Temizleme
            cleaned_text, clean_stats = self.cleaner.clean(raw_text)
            total_chars_removed += clean_stats["removed_characters"]

            # PII Maskeleme
            pii_stats = {"has_pii": False, "detected_count": 0}
            if redact_pii:
                cleaned_text, pii_stats = self.redactor.redact(cleaned_text)
                total_pii_found += pii_stats["detected_count"]

            if cleaned_text.strip():
                processed_candidates.append({
                    "raw_id": item.get("id", f"RAW-{idx+1}"),
                    "filename": item.get("filename", f"file_{idx+1}"),
                    "text": cleaned_text,
                    "pii_detected": pii_stats["has_pii"],
                    "pii_count": pii_stats["detected_count"],
                    "char_count": len(cleaned_text),
                    "word_count": len(cleaned_text.split()),
                    "clean_ratio": round(len(cleaned_text) / max(len(raw_text), 1), 3)
                })

        # 2. Adım: Tekrarlayan Veri Ayıklama (Deduplication)
        dedup_stats = {"removed_count": 0, "duplicate_rate_percentage": 0.0}
        if deduplicate and processed_candidates:
            unique_candidates, dedup_stats = self.deduplicator.deduplicate(processed_candidates, text_key="text")
        else:
            unique_candidates = processed_candidates

        # 3. Adım: Canonical ID ve Metadata Atama
        canonical_records = []
        for idx, item in enumerate(unique_candidates):
            can_id = f"CAN-{str(idx + 1).zfill(8)}"
            sha256 = hashlib.sha256(item["text"].encode("utf-8")).hexdigest()
            canonical_records.append({
                "id": can_id,
                "source_id": item["raw_id"],
                "filename": item["filename"],
                "text": item["text"],
                "char_count": item["char_count"],
                "word_count": item["word_count"],
                "sha256": sha256,
                "clean_ratio": item["clean_ratio"],
                "pii_redacted": item["pii_detected"],
                "created_at": datetime.now(timezone.utc).isoformat(),
                "schema_version": "1.0.0"
            })

        # 4. Adım: Parquet ve JSONL olarak diske yazma
        if canonical_records:
            df = pd.DataFrame(canonical_records)
            df.to_parquet(self.canonical_parquet, index=False, engine="pyarrow")
            
            with open(self.canonical_jsonl, "w", encoding="utf-8") as f:
                for rec in canonical_records:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        # 5. Adım: Pedagojik Açıklama
        pedagogy = {
            "title": "Canonical Dataset Derleme Tamamlandı",
            "what_done": f"{initial_count} ham dokümandan {len(canonical_records)} adet doğrulanmış Canonical örnek üretildi.",
            "why_done": (
                "Modelden bağımsız Canonical Dataset ilkesi uygulandı. Ham veriler belirli bir model formatına "
                "(ör. sadece Llama veya Qwen) hapsedilmez; temizlenmiş, PII'dan arındırılmış ve tekilleştirilmiş "
                "evrensel bir korpus olarak saklanır. İleride hem SFT, hem Pretraining, hem de RAG için buradan derlenir."
            ),
            "clean_metrics": f"Kaldırılan gereksiz karakter: {total_chars_removed:,} | Maskelenen PII: {total_pii_found}",
            "dedup_metrics": f"Elenen kopya/benzer örnek: {dedup_stats['removed_count']} (%{dedup_stats['duplicate_rate_percentage']})",
            "storage": f"Parquet: {self.canonical_parquet.name} | JSONL: {self.canonical_jsonl.name}"
        }

        return {
            "status": "success",
            "initial_samples": initial_count,
            "canonical_samples": len(canonical_records),
            "removed_duplicates": dedup_stats["removed_count"],
            "pii_redacted_count": total_pii_found,
            "records": canonical_records,
            "pedagogy": pedagogy
        }

    def get_canonical_dataset(self) -> Dict[str, Any]:
        """Kayıtlı Canonical Dataset içeriğini ve özetini döndürür."""
        if not self.canonical_jsonl.exists():
            return {"status": "empty", "total": 0, "records": []}
        
        records = []
        with open(self.canonical_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
        
        return {
            "status": "success",
            "total": len(records),
            "records": records
        }
