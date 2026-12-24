"""
Local AI Research Lab - Faz 10: RAG (Retrieval-Augmented Generation) & Chunking Studio
"""

from src.rag.chunking import (
    Chunk,
    BaseChunker,
    FixedTokenChunker,
    SentenceChunker,
    ParagraphChunker,
    MarkdownHeadingChunker,
    SemanticChunker,
    ChunkerRegistry,
)
from src.rag.embeddings import (
    LocalDenseEmbedder,
    cosine_similarity,
    euclidean_distance,
    batch_cosine_similarity,
)
from src.rag.vector_store import (
    LocalVectorStore,
    SearchResult,
)
from src.rag.pipeline import (
    RAGEngine,
    RAGResponse,
)
from src.rag.decision import (
    RAGDecisionAdvisor,
)

__all__ = [
    "Chunk",
    "BaseChunker",
    "FixedTokenChunker",
    "SentenceChunker",
    "ParagraphChunker",
    "MarkdownHeadingChunker",
    "SemanticChunker",
    "ChunkerRegistry",
    "LocalDenseEmbedder",
    "cosine_similarity",
    "euclidean_distance",
    "batch_cosine_similarity",
    "LocalVectorStore",
    "SearchResult",
    "RAGEngine",
    "RAGResponse",
    "RAGDecisionAdvisor",
]
