"""Tokenizer Lab (BPE training, encoding, decoding, comparison) endpoints."""

import json
import logging
from pathlib import Path
from typing import Optional, Any, Dict, List

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.core.security import sanitize_filename
from backend.core.state import app_state
from src.tokenizer.bpe import BPETokenizer
from src.tokenizer.comparison import TokenizerComparison

logger = logging.getLogger(__name__)
router = APIRouter(tags=["tokenizer"])

# -------------------------------------------------------------
# 6. TOKENIZER LAB ENDPOINTS (Faz 3)
# -------------------------------------------------------------
TOKENIZERS_DIR = app_state.tokenizers_dir
TOKENIZERS_DIR.mkdir(parents=True, exist_ok=True)

# Başlangıç için temel Türkçe korpus ile varsayılan BPE eğit
default_seed_corpus = [
    "Yapay zeka modelleri derin öğrenme ve dikkat mekanizması ile eğitilir.",
    "Transformer mimarisi büyük dil modellerinin temel yapı taşıdır.",
    "BPE tokenizer sık geçen alt kelime parçalarını birleştirir.",
    "Doğal dil işleme modelleri belirteç dizilerini vektör uzayına eşler."
]
app_state.get_bpe().train(default_seed_corpus, target_vocab_size=120, min_freq=1)
app_state.get_bpe().save("tokenizers/default-bpe")


class TokenizerTrainRequest(BaseModel):
    model_name: str = Field(default="custom-bpe")
    target_vocab_size: int = Field(default=300, ge=50, le=50000)
    min_freq: int = Field(default=2, ge=1)
    use_canonical_data: bool = Field(default=True)
    custom_texts: Optional[List[str]] = None


@router.post("/api/v1/tokenizer/train")
def train_tokenizer(req: TokenizerTrainRequest) -> Dict[str, Any]:
    """BPE Tokenizer eğitir ve tokenizers/ altına kaydeder."""
    corpus: List[str] = []
    
    if req.use_canonical_data:
        can_data = app_state.dataset_compiler.load_canonical_data()
        for item in can_data:
            if item.get("text"):
                corpus.append(item["text"])
                
    if req.custom_texts:
        corpus.extend(req.custom_texts)

    if not corpus:
        corpus = default_seed_corpus

    train_stats = app_state.get_bpe().train(
        texts=corpus,
        target_vocab_size=req.target_vocab_size,
        min_freq=req.min_freq
    )

    safe_model_name = sanitize_filename(req.model_name, default="custom-bpe")
    save_info = app_state.get_bpe().save(str(TOKENIZERS_DIR / safe_model_name))

    pedagogy = {
        "title": f"BPE Tokenizer Eğitimi Tamamlandı: {req.model_name}",
        "what_done": f"{len(corpus)} metin örneğinden {train_stats['merges_count']} adet kural birleştirilerek {train_stats['final_vocab_size']} boyutlu sözlük oluşturuldu.",
        "why_done": (
            "Karakter bazlı tokenizasyonun aşırı uzun dizilim (sequence length) maliyeti ile kelime bazlı tokenizasyonun "
            "sonsuz sözlük ve OOV (<unk>) patlaması engellendi. En sık geçen karakter ikilileri iteratif olarak birleştirilerek "
            "sabit boyutlu optimum alt-kelime (subword) sözlüğü elde edildi."
        ),
        "storage": f"Sözlük: {save_info['vocab_path']} | Kurallar: {save_info['merges_path']}"
    }

    return {
        "status": "success",
        "model_name": req.model_name,
        "corpus_samples": len(corpus),
        "stats": train_stats,
        "save_info": save_info,
        "pedagogy": pedagogy
    }


class TokenizerEncodeRequest(BaseModel):
    text: str = Field(...)
    add_special_tokens: bool = Field(default=True)


@router.post("/api/v1/tokenizer/encode")
def encode_text(req: TokenizerEncodeRequest) -> Dict[str, Any]:
    """Metni BPE tokenizer ile token dizisine, pipeline adımlarına ve token ID'lerine dönüştürür."""
    pipeline_res = app_state.get_bpe().encode_with_pipeline(req.text, add_special_tokens=req.add_special_tokens)
    return {
        "status": "success",
        "active_model": getattr(app_state.get_bpe(), "model_name", "default-bpe"),
        **pipeline_res
    }


class TokenizerDecodeRequest(BaseModel):
    token_ids: List[int] = Field(...)
    skip_special_tokens: bool = Field(default=True)


@router.post("/api/v1/tokenizer/decode")
def decode_tokens(req: TokenizerDecodeRequest) -> Dict[str, Any]:
    """Token ID dizisini metne dönüştürür."""
    decoded_text = app_state.get_bpe().decode(req.token_ids, skip_special_tokens=req.skip_special_tokens)
    return {
        "token_ids": req.token_ids,
        "decoded_text": decoded_text
    }


class TokenizerCompareRequest(BaseModel):
    text: str = Field(default="Transformer modelleri doğal dil işlemede devrim yarattı.")


@router.post("/api/v1/tokenizer/compare")
def compare_tokenizers(req: TokenizerCompareRequest) -> Dict[str, Any]:
    """Karakter, Kelime ve BPE tokenizasyonunu aynı metin üzerinde canlı karşılaştırır."""
    return TokenizerComparison.compare(req.text, trained_bpe=app_state.get_bpe())


class TokenizerSelectModelRequest(BaseModel):
    model_name: str


@router.post("/api/v1/tokenizer/select-model")
def select_tokenizer_model(req: TokenizerSelectModelRequest) -> Dict[str, Any]:
    """Aktif BPE modelini değiştirir."""
    safe_model_name = sanitize_filename(req.model_name, default="default-bpe")
    target_dir = TOKENIZERS_DIR / safe_model_name
    if not target_dir.exists() or not (target_dir / "vocab.json").exists():
        raise HTTPException(status_code=404, detail=f"Model bulunamadı: {req.model_name}")

        new_bpe = BPETokenizer()
    new_bpe.load(str(target_dir))
    new_bpe.model_name = req.model_name
    app_state.set_bpe(new_bpe)

    return {
        "status": "success",
        "active_model": req.model_name,
        "vocab_size": len(app_state.get_bpe().vocab),
        "merges_count": len(app_state.get_bpe().merges)
    }


@router.get("/api/v1/tokenizer/vocab-stats")
def get_tokenizer_vocab_stats() -> Dict[str, Any]:
    """Aktif modelin sözlük ve merge istatistiklerini getirir."""
    stats = app_state.get_bpe().get_vocab_stats()
    return {
        "status": "success",
        "model_name": getattr(app_state.get_bpe(), "model_name", "default-bpe"),
        **stats
    }


class TokenizerStepRequest(BaseModel):
    word: str = Field(default="öğrenmektedir")


@router.post("/api/v1/tokenizer/step-by-step")
def trace_tokenizer_steps(req: TokenizerStepRequest) -> Dict[str, Any]:
    """Tek bir kelimenin BPE kurallarıyla nasıl birleştiğinin adım adım izini sürer."""
    clean_word = req.word.strip().split()[0] if req.word.strip() else "model"
    steps = app_state.get_bpe().trace_merge_steps(clean_word)
    return {
        "word": clean_word,
        "total_steps": len(steps) - 1,
        "history": steps,
        "final_tokens": steps[-1]["tokens"] if steps else []
    }


@router.get("/api/v1/tokenizer/models")
def list_tokenizer_models() -> Dict[str, Any]:
    """tokenizers/ dizininde saklanan modelleri listeler."""
    models = []
    current_active = getattr(app_state.get_bpe(), "model_name", "default-bpe")
    for p in sorted(TOKENIZERS_DIR.iterdir()):
        if p.is_dir() and (p / "vocab.json").exists():
            cfg_file = p / "tokenizer_config.json"
            cfg = {}
            if cfg_file.exists():
                try:
                    with open(cfg_file, "r", encoding="utf-8") as f:
                        cfg = json.load(f)
                except Exception:
                    pass

            vocab_size = cfg.get("vocab_size")
            if not vocab_size:
                try:
                    with open(p / "vocab.json", "r", encoding="utf-8") as vf:
                        vocab_size = len(json.load(vf))
                except Exception:
                    vocab_size = "Bilinmiyor"

            merges_count = cfg.get("merges_count")
            if not merges_count and (p / "merges.txt").exists():
                try:
                    with open(p / "merges.txt", "r", encoding="utf-8") as mf:
                        merges_count = len([line for line in mf if line.strip()])
                except Exception:
                    merges_count = "Bilinmiyor"

            models.append({
                "name": p.name,
                "path": str(p),
                "vocab_size": vocab_size,
                "merges_count": merges_count,
                "is_active": (p.name == current_active)
            })
    return {
        "status": "success",
        "active_model": current_active,
        "total": len(models),
        "models": models
    }


