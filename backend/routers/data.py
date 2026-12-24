"""Data Lab (Ingestion) and Dataset Engine & Compiler endpoints."""

import logging
from typing import Any, Dict, Literal

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from backend.core.security import sanitize_filename, validate_upload_size
from backend.core.state import app_state
from src.normalization import TextNormalizer
from src.quality import DataQualityAnalyzer

logger = logging.getLogger(__name__)
router = APIRouter(tags=["data"])

# -------------------------------------------------------------
# 4. DATA LAB / INGESTION ENDPOINTS (Faz 1)
# -------------------------------------------------------------


class TextIngestRequest(BaseModel):
    filename: str = Field(default="arastirma_notu.txt")
    text: str = Field(..., description="Alınacak ham metin")
    source: str = Field(default="ui_direct_input")


@router.post("/api/v1/data/ingest-text")
def ingest_text(req: TextIngestRequest) -> Dict[str, Any]:
    """Doğrudan metin alımı (Data Lab Ingestion)."""
    try:
        content = req.text.encode("utf-8")
        validate_upload_size(content)
        safe_name = sanitize_filename(req.filename, default="arastirma_notu.txt")
        result = app_state.ingestion_pipeline.ingest_file(
            filename=safe_name,
            content=content,
            source=req.source
        )
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Metin ingestion hatası: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/api/v1/data/ingest-file")
async def ingest_file(file: UploadFile = File(...)) -> Dict[str, Any]:
    """Dosya yükleme (PDF, TXT, MD, CSV vb.) ve SHA-256 manifest alımı."""
    try:
        content = await file.read()
        validate_upload_size(content)
        safe_name = sanitize_filename(file.filename or "uploaded_file.txt")
        result = app_state.ingestion_pipeline.ingest_file(
            filename=safe_name,
            content=content,
            source="ui_file_upload"
        )
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Dosya ingestion hatası: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/api/v1/data/files")
def list_ingested_files() -> Dict[str, Any]:
    """Manifest kayıtlı tüm ham veri dosyalarını listeler."""
    files = app_state.ingestion_pipeline.list_files()
    return {
        "status": "success",
        "total": len(files),
        "files": files
    }


@router.get("/api/v1/data/files/{file_id}")
def get_ingested_file(file_id: str) -> Dict[str, Any]:
    """Belirli bir dosyanın manifest ve özet bilgisini getirir."""
    file_record = app_state.ingestion_pipeline.get_file(file_id)
    if not file_record:
        raise HTTPException(status_code=404, detail="Dosya bulunamadı")
    return file_record


# -------------------------------------------------------------
# 5. DATASET ENGINE & COMPILER ENDPOINTS (Faz 2)
# -------------------------------------------------------------


class BuildCanonicalRequest(BaseModel):
    redact_pii: bool = Field(default=True, description="PII maskeleme uygulansın mı?")
    deduplicate: bool = Field(default=True, description="Tekrarlayan veriler elensin mi?")


@router.post("/api/v1/dataset/build-canonical")
def build_canonical_dataset(req: BuildCanonicalRequest) -> Dict[str, Any]:
    """Ingest edilen ham verileri temizler, PII maskeler ve Canonical Dataset oluşturur."""
    try:
        result = app_state.dataset_engine.build_canonical_dataset(
            redact_pii=req.redact_pii,
            deduplicate=req.deduplicate
        )
        return result
    except Exception as e:
        logger.error(f"Canonical dataset derleme hatası: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/api/v1/dataset/canonical")
def get_canonical_dataset() -> Dict[str, Any]:
    """Mevcut Canonical Dataset (Parquet/JSONL) örneklerini listeler."""
    return app_state.dataset_engine.get_canonical_dataset()


class CompileSplitsRequest(BaseModel):
    train_ratio: float = Field(default=0.8, ge=0.5, le=0.95)
    val_ratio: float = Field(default=0.1, ge=0.05, le=0.4)
    test_ratio: float = Field(default=0.1, ge=0.0, le=0.4)
    seed: int = Field(default=42)


@router.post("/api/v1/dataset/compile-splits")
def compile_splits(req: CompileSplitsRequest) -> Dict[str, Any]:
    """Canonical Dataset'i veri sızıntısını önleyecek şekilde Train/Val/Test bölümlerine ayırır."""
    try:
        result = app_state.dataset_compiler.compile_splits(
            train_ratio=req.train_ratio,
            val_ratio=req.val_ratio,
            test_ratio=req.test_ratio,
            seed=req.seed
        )
        return result
    except Exception as e:
        logger.error(f"Splits derleme hatası: {e}")
        raise HTTPException(status_code=500, detail=str(e))


class CleanPreviewRequest(BaseModel):
    text: str = Field(..., description="Temizlenecek ve maskelenecek test metni")


@router.post("/api/v1/dataset/clean-preview")
def clean_preview(req: CleanPreviewRequest) -> Dict[str, Any]:
    """Canlı Temizleme ve PII maskeleme önizleme simülatörü."""
    cleaned, clean_stats = app_state.text_cleaner.clean(req.text)
    redacted, pii_stats = app_state.pii_redactor.redact(cleaned)

    return {
        "raw_text": req.text,
        "cleaned_text": cleaned,
        "final_redacted_text": redacted,
        "cleaning_stats": clean_stats,
        "pii_stats": pii_stats
    }




class NormalizeQualityRequest(BaseModel):
    text: str = Field(..., description="Normalize edilecek ve kalitesi ölçülecek metin")
    unicode_form: Literal["NFC", "NFD", "NFKC", "NFKD"] = Field(default="NFKC")
    lowercase: bool = Field(default=False)


@router.post("/api/v1/data/normalize-quality")
def normalize_and_assess_quality(req: NormalizeQualityRequest) -> Dict[str, Any]:
    """Metni normalize eder ve Gopher/FineWeb benzeri kalite skorlarını hesaplar."""
    normalizer = TextNormalizer(unicode_form=req.unicode_form, lowercase=req.lowercase)
    normalized, norm_report = normalizer.normalize(req.text)
    quality_report = DataQualityAnalyzer().assess(normalized)
    return {
        "normalized_text": normalized,
        "normalization": norm_report.to_dict(),
        "quality": quality_report.to_dict(),
    }
