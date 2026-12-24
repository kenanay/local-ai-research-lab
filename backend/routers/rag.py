"""RAG (Retrieval-Augmented Generation) and Chunking Studio endpoints."""

import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.core.state import app_state
from src.rag import (
    Chunk,
    ChunkerRegistry,
    LocalDenseEmbedder,
    LocalVectorStore,
    RAGDecisionAdvisor,
    RAGEngine,
    RAGResponse,
    SearchResult,
)

logger = logging.getLogger(__name__)
router = APIRouter(tags=["rag"])

# ============================================================================
# FAZ 10: RAG (RETRIEVAL-AUGMENTED GENERATION) & CHUNKING STUDIO (BÖLÜM 34, 35 & 74)
# ============================================================================


# Önceden yüklenmiş pedagogik bilgi tabanı (Default Knowledge Base)
_DEFAULT_KNOWLEDGE_DOCS = [
    {
        "doc": "transformer_architecture.txt",
        "text": "Transformer mimarisi self-attention mekanizması üzerine kuruludur. Pre-LN mimarisinde Layer Normalization her bloğun girişine yerleştirilerek derin ağlarda gradyan akışı ve eğitim stabilitesi garanti altına alınır. RMSNorm ise ortalama çıkarma adımını atlayıp yalnızca karekök ortalama kareyi ölçekleyerek %10-50 hesaplama tasarrufu sağlar."
    },
    {
        "doc": "flash_attention_notes.txt",
        "text": "FlashAttention algoritması, standart dikkatin N x N boyutlu devasa dikkat matrisini HBM belleğe yazmasını engeller. Tiling (karolama) ve recomputation teknikleri sayesinde SRAM üzerinde blok blok hesaplama yaparak bellek trafiğini 2-4 kat hızlandırır ve O(N) bellek ayak izi sunar."
    },
    {
        "doc": "optimizer_and_training.txt",
        "text": "AdamW optimizasyon algoritması, L2 ağırlık azaltımını (weight decay) gradyan güncellemesinden ayrıştırarak (decoupled) doğrudan ağırlıklara uygular. Cosine Annealing LR scheduler ve Warmup ile birlikte kullanıldığında yerel minimumlardan kaçış ve genelleştirme başarısı belirgin şekilde artar."
    },
    {
        "doc": "minigpt_scaling.txt",
        "text": "Bölüm 32 Model Karşılaştırma sonuçlarına göre MiniGPT-20M modeli 1.2 GB VRAM ve 142 tok/s üretim hızı ile en yüksek Pareto verimlilik skoruna (75.99) sahiptir. Cihaz içi ve Edge AI uygulamaları için 20M parametre önerilirken, karmaşık doküman analizi için MiniGPT-100M (%89.8 F1) tavsiye edilir."
    },
    {
        "doc": "rag_vs_finetuning.txt",
        "text": "Bölüm 74 kararına göre veriler sık değişiyorsa veya şirket içi dokümanlardan alıntı yapılması gerekiyorsa RAG (Retrieval-Augmented Generation) kullanılmalıdır. Modelin kalıcı bir üslup, persona veya katı JSON şeması öğrenmesi gerekiyorsa SFT / LoRA fine-tuning tercih edilmelidir."
    }
]

# Varsayılan bilgi tabanını otomatik indeksle
for item in _DEFAULT_KNOWLEDGE_DOCS:
    _init_chunks = ChunkerRegistry.chunk(
        text=item["text"],
        strategy="sentence",
        chunk_size=200,
        chunk_overlap=30,
        source_doc=item["doc"]
    )
    app_state.vector_store.add_chunks(_init_chunks)


class ChunkRequest(BaseModel):
    text: str = Field(min_length=1)
    strategy: str = Field(default="sentence")
    chunk_size: int = Field(default=256, ge=32, le=2048)
    chunk_overlap: int = Field(default=32, ge=0, le=512)
    source_doc: str = Field(default="custom_document.txt")


@router.get("/api/v1/rag/strategies")
def get_chunking_strategies() -> List[str]:
    """Desteklenen 5 farklı chunking stratejisini döner."""
    return ChunkerRegistry.get_available_strategies()


@router.post("/api/v1/rag/chunk")
def run_document_chunking(req: ChunkRequest) -> Dict[str, Any]:
    """
    Bölüm 35: Belgeyi seçilen strateji (fixed, sentence, paragraph, markdown, semantic)
    ve parametrelerle dilimler.
    """
    chunks = ChunkerRegistry.chunk(
        text=req.text,
        strategy=req.strategy,
        chunk_size=req.chunk_size,
        chunk_overlap=req.chunk_overlap,
        source_doc=req.source_doc,
    )
    total_tokens = sum(c.token_count for c in chunks)
    avg_tokens = round(total_tokens / max(1, len(chunks)), 1)

    return {
        "strategy": req.strategy,
        "chunk_size": req.chunk_size,
        "chunk_overlap": req.chunk_overlap,
        "source_doc": req.source_doc,
        "total_chunks": len(chunks),
        "total_tokens": total_tokens,
        "avg_chunk_tokens": avg_tokens,
        "chunks": [c.to_dict() for c in chunks],
        "pedagogy": {
            "fixed": "Metin kelime sınırları gözetilmeksizin pencere boyutuyla dilimlenir.",
            "sentence": "Cümle sonlandırıcıları (.!?) korunarak bütünlük sağlanır.",
            "paragraph": "Paragraf ayrımına göre anlamsal bloklar oluşturulur.",
            "markdown": "Markdown başlık hiyerarşisi korunarak bölüm başlıkları saklanır.",
            "semantic": "Cümleler arası konu akışı değiştiğinde dinamik yeni chunk başlatılır."
        }.get(req.strategy, "Standart dilimleme")
    }


class IndexChunksRequest(BaseModel):
    chunks: Optional[List[Dict[str, Any]]] = None
    text_to_chunk: Optional[str] = None
    strategy: str = Field(default="sentence")
    chunk_size: int = Field(default=256)
    chunk_overlap: int = Field(default=32)
    source_doc: str = Field(default="uploaded_doc.txt")
    clear_existing: bool = Field(default=False)


@router.post("/api/v1/rag/index")
def index_chunks_into_vector_store(req: IndexChunksRequest) -> Dict[str, Any]:
    """
    Chunk'ları embed ederek yerel vektör veritabanına indeksler.
    """
    if req.clear_existing:
        app_state.vector_store.clear()

    to_add: List[Chunk] = []

    if req.chunks:
        for idx, c_dict in enumerate(req.chunks):
            to_add.append(
                Chunk(
                    id=c_dict.get("id", f"{req.source_doc}_chunk_{idx}"),
                    text=c_dict["text"],
                    source_doc=c_dict.get("source_doc", req.source_doc),
                    chunk_index=c_dict.get("chunk_index", idx),
                    start_char=c_dict.get("start_char", 0),
                    end_char=c_dict.get("end_char", len(c_dict["text"])),
                    token_count=c_dict.get("token_count", len(c_dict["text"].split())),
                    strategy=c_dict.get("strategy", req.strategy),
                    metadata=c_dict.get("metadata", {}),
                )
            )
    elif req.text_to_chunk:
        to_add = ChunkerRegistry.chunk(
            text=req.text_to_chunk,
            strategy=req.strategy,
            chunk_size=req.chunk_size,
            chunk_overlap=req.chunk_overlap,
            source_doc=req.source_doc,
        )

    indexed = app_state.vector_store.add_chunks(to_add)
    stats = app_state.vector_store.get_stats()

    return {
        "status": "success",
        "indexed_count": indexed,
        "stats": stats,
    }


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=3, ge=1, le=20)
    threshold: float = Field(default=-1.0)
    hybrid_weight: float = Field(default=0.7, ge=0.0, le=1.0)


@router.post("/api/v1/rag/search")
def search_vector_store(req: SearchRequest) -> Dict[str, Any]:
    """
    Bölüm 34: Vektör veritabanında Dense Cosine + Lexical Keyword Hibrit k-NN arama yapar.
    """
    results = app_state.vector_store.search(
        query=req.query,
        top_k=req.top_k,
        threshold=req.threshold,
        hybrid_weight=req.hybrid_weight,
    )
    return {
        "query": req.query,
        "top_k": req.top_k,
        "hybrid_weight": req.hybrid_weight,
        "results": [r.to_dict() for r in results],
        "stats": app_state.vector_store.get_stats(),
    }


class RAGGenerateRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=3, ge=1, le=10)
    threshold: float = Field(default=0.05)


@router.post("/api/v1/rag/generate")
def generate_rag_response(req: RAGGenerateRequest) -> Dict[str, Any]:
    """
    Bölüm 34: RAG destekli yanıt ve doğrudan Non-RAG yanıtlama karşılaştırması üretir.
    Kaynak alıntıları (citations), augmented prompt ve halüsinasyon risk analizi sunar.
    """
    rag_resp = app_state.rag_engine.generate(
        query=req.query,
        top_k=req.top_k,
        threshold=req.threshold,
    )
    return rag_resp.to_dict()


class DecisionRequest(BaseModel):
    data_frequency: str = Field(default="daily")
    primary_goal: str = Field(default="factual_qa")
    data_type: str = Field(default="unstructured_text")
    compute_budget: str = Field(default="low")


@router.post("/api/v1/rag/decision")
def get_rag_decision_advice(req: DecisionRequest) -> Dict[str, Any]:
    """
    Bölüm 74: RAG vs Fine-Tuning vs Pretraining vs SQL Karar Sistemi tavsiyesini döner.
    """
    return RAGDecisionAdvisor.advise(
        data_frequency=req.data_frequency,
        primary_goal=req.primary_goal,
        data_type=req.data_type,
        compute_budget=req.compute_budget,
    )


@router.get("/api/v1/rag/stats")
def get_rag_stats() -> Dict[str, Any]:
    """Vektör indeksi ve RAG motoru durum istatistikleri."""
    return app_state.vector_store.get_stats()


