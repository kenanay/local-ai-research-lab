"""Local AI Research Lab - RAG Retrieval Simulator
Bölüm 103.4 (Simulation Lab): Trade-off Dynamics in Retrieval-Augmented Generation.
Chunk Size, Overlap, Top-K, Embedding Dimensions, Vector Index Footprints (Flat, HNSW, IVF-PQ),
Context Window Budgeting, and Signal-to-Noise Ratio (SNR).
"""

from dataclasses import dataclass
from typing import Dict, Any, List, Optional
import math


@dataclass
class EmbeddingModelProfile:
    name: str
    dimension: int
    bytes_per_dim: float
    description: str


EMBEDDING_PROFILES: Dict[str, EmbeddingModelProfile] = {
    "all_minilm_l6_v2": EmbeddingModelProfile(
        name="all-MiniLM-L6-v2 (384-d)",
        dimension=384,
        bytes_per_dim=4.0,  # FP32
        description="Ultra hafif, hızlı yerel embedding modeli. CPU'da milisaniyenin altında arama yapar."
    ),
    "bge_base_en": EmbeddingModelProfile(
        name="BAAI/bge-base-en-v1.5 (768-d)",
        dimension=768,
        bytes_per_dim=4.0,
        description="Dengeli kurumsal arama modeli. Yüksek anlamsal doğruluk ve orta düzey bellek tüketimi."
    ),
    "openai_text_3_small": EmbeddingModelProfile(
        name="OpenAI text-embedding-3-small (1536-d)",
        dimension=1536,
        bytes_per_dim=4.0,
        description="Geniş anlamsal alan. Bulut API standardı; vektör veritabanı belleğini artırır."
    ),
    "openai_text_3_large": EmbeddingModelProfile(
        name="OpenAI text-embedding-3-large (3072-d)",
        dimension=3072,
        bytes_per_dim=4.0,
        description="En yüksek anlamsal ayrıştırma gücü. Büyük ölçekli kurumsal RAG sistemleri için."
    ),
}


class RAGTradeoffSimulator:
    """Simulates RAG architecture trade-offs between chunking granularity,
    vector index memory overhead, retrieval latency, and context window budget.
    """

    @classmethod
    def get_embedding_models(cls) -> Dict[str, Dict[str, Any]]:
        return {
            k: {
                "name": v.name,
                "dimension": v.dimension,
                "bytes_per_dim": v.bytes_per_dim,
                "description": v.description,
            }
            for k, v in EMBEDDING_PROFILES.items()
        }

    @classmethod
    def simulate_rag_pipeline(
        cls,
        corpus_tokens: int = 500_000,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        top_k: int = 4,
        embedding_model_key: str = "bge_base_en",
        index_type: str = "hnsw",  # "flat", "hnsw", "ivf_pq"
        llm_context_window: int = 8192,
    ) -> Dict[str, Any]:
        """Simulates end-to-end RAG parameters and trade-offs.
        
        Args:
            corpus_tokens: Total tokens in the document corpus.
            chunk_size: Target token size per chunk.
            chunk_overlap: Overlapping tokens between consecutive chunks.
            top_k: Number of chunks retrieved per query.
            embedding_model_key: Key from EMBEDDING_PROFILES.
            index_type: Vector index algorithm ('flat', 'hnsw', 'ivf_pq').
            llm_context_window: Target LLM max context token limit.
        """
        model_spec = EMBEDDING_PROFILES.get(
            embedding_model_key, EMBEDDING_PROFILES["bge_base_en"]
        )

        effective_step = max(1, chunk_size - chunk_overlap)
        num_chunks = max(1, math.ceil((corpus_tokens - chunk_overlap) / effective_step))

        # Raw Vector Memory (bytes) = num_chunks * dimension * 4 bytes (FP32)
        raw_vector_bytes = num_chunks * model_spec.dimension * model_spec.bytes_per_dim
        raw_vector_mb = raw_vector_bytes / (1024 * 1024)

        # Index Overhead based on algorithm:
        # Flat: No graph overhead (1.0x)
        # HNSW: Graph edges (M=16, efConstruction=64) adds ~1.6x - 2.0x RAM
        # IVF-PQ: Product Quantization compresses vectors by ~4x to 8x (0.2x)
        if index_type == "hnsw":
            index_multiplier = 1.75
            latency_ms = 0.5 + 0.05 * math.log2(num_chunks + 1)
        elif index_type == "ivf_pq":
            index_multiplier = 0.25
            latency_ms = 0.8 + 0.08 * math.log2(num_chunks + 1)
        else:  # flat brute-force exact L2 / Cosine
            index_multiplier = 1.0
            latency_ms = 0.001 * num_chunks  # linear scan O(N)

        total_index_ram_mb = raw_vector_mb * index_multiplier

        # Context Window Token Budget
        retrieved_tokens = top_k * chunk_size
        system_and_query_tokens = 500
        total_prompt_tokens = retrieved_tokens + system_and_query_tokens
        context_usage_pct = min(100.0, round((total_prompt_tokens / llm_context_window) * 100.0, 1))
        remaining_generation_tokens = max(0, llm_context_window - total_prompt_tokens)

        # Signal-to-Noise & Granularity Analysis
        # Granularity score: high for small chunks (128-256), low for large chunks (1024)
        granularity_score = max(10.0, min(100.0, 100.0 - ((chunk_size - 128) / 896.0) * 80.0))
        # Context coherence: low for small chunks, high for large chunks
        context_coherence_score = max(20.0, min(100.0, 20.0 + ((chunk_size - 128) / 896.0) * 80.0))

        # Noise vs Signal: as top_k increases, noise increases asymptotically
        # Ideal top_k is typically 3-5
        noise_penalty = max(0.0, (top_k - 3) * 8.0)
        signal_to_noise_pct = max(30.0, min(95.0, 92.0 - noise_penalty))

        recommendations = []
        if context_usage_pct > 75.0:
            recommendations.append(
                f"Alınan {retrieved_tokens} context token'ı LLM penceresinin %{context_usage_pct:.0f}'ini dolduruyor. "
                "Cevap üretimi (generation) için alan daraldı; Top-K'yı düşürün veya chunk size'ı küçültün."
            )
        if chunk_size < 200:
            recommendations.append(
                "Chunk boyutu çok küçük (<200 token). Cümleler arası mantıksal bağ kopabilir (Lost in the Middle / Context Fragmentation)."
            )
        elif chunk_size > 800:
            recommendations.append(
                "Chunk boyutu çok büyük (>800 token). Vektör uzayında anlamsal yoğunluk seyrelir (Semantic Dilution) ve spesifik yanıt bulma zorlaşır."
            )
        if index_type == "flat" and num_chunks > 10_000:
            recommendations.append(
                "Flat (kaba kuvvet) arama 10.000+ chunk üzerinde gecikmeyi artırır. HNSW indeksine geçerek milisaniyenin altında yanıt alın."
            )

        return {
            "corpus_tokens": corpus_tokens,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "overlap_ratio_pct": round((chunk_overlap / chunk_size) * 100.0, 1),
            "top_k": top_k,
            "embedding_model": model_spec.name,
            "embedding_dimension": model_spec.dimension,
            "index_type": index_type,
            "total_chunks_created": num_chunks,
            "index_ram_mb": round(total_index_ram_mb, 2),
            "estimated_search_latency_ms": round(latency_ms, 2),
            "context_budget": {
                "retrieved_tokens": retrieved_tokens,
                "system_prompt_tokens": system_and_query_tokens,
                "total_prompt_tokens": total_prompt_tokens,
                "llm_context_window": llm_context_window,
                "context_usage_pct": context_usage_pct,
                "remaining_tokens_for_generation": remaining_generation_tokens,
            },
            "tradeoff_metrics": {
                "granularity_score": round(granularity_score, 1),
                "context_coherence_score": round(context_coherence_score, 1),
                "signal_to_noise_pct": round(signal_to_noise_pct, 1),
            },
            "recommendations": recommendations,
        }
