"""
Local AI Research Lab - Faz 10: RAG (Retrieval-Augmented Generation)
Bölüm 34: Local Vector Store & k-NN Arama Motoru
"""

import json
import os
import re
from dataclasses import dataclass
from typing import List, Dict, Any, Optional
import numpy as np

from src.rag.chunking import Chunk
from src.rag.embeddings import LocalDenseEmbedder, batch_cosine_similarity


@dataclass
class SearchResult:
    chunk: Chunk
    score: float
    rank: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk": self.chunk.to_dict(),
            "score": round(float(self.score), 4),
            "rank": self.rank,
        }


class LocalVectorStore:
    """
    Yerel Bellek İçi Vektör Veritabanı ve Arama Motoru (FAISS-style In-Memory Vector Index):
    Chunk metinlerini ve dense embedding vektörlerini saklar, vektörize Hibrit k-NN arama yapar.
    """

    def __init__(self, embedder: Optional[LocalDenseEmbedder] = None, dim: int = 128):
        self.embedder = embedder or LocalDenseEmbedder(dim=dim)
        self.dim = self.embedder.dim
        self.chunks: List[Chunk] = []
        self.vectors: np.ndarray = np.zeros((0, self.dim), dtype=np.float32)

    def add_chunks(self, chunks: List[Chunk]) -> int:
        """
        Yeni chunk'ları embed ederek vektör indeksine ekler.
        """
        if not chunks:
            return 0

        texts = [c.text for c in chunks]
        new_vecs = self.embedder.embed_batch(texts)

        if len(self.vectors) == 0:
            self.vectors = new_vecs
        else:
            self.vectors = np.vstack([self.vectors, new_vecs])

        self.chunks.extend(chunks)
        return len(chunks)

    def search(
        self,
        query: str,
        top_k: int = 3,
        threshold: float = -1.0,
        hybrid_weight: float = 0.7,
    ) -> List[SearchResult]:
        """
        Verilen metin sorgusu için Hibrit (Dense Semantik + Lexical Keyword) arama yapar.
        hybrid_weight: 1.0 sadece dense, 0.0 sadece kelime eşleşmesi.
        """
        if len(self.chunks) == 0 or len(self.vectors) == 0:
            return []

        # 1. Dense Cosine Benzerliği
        q_vec = self.embedder.embed_text(query)
        dense_scores = batch_cosine_similarity(q_vec, self.vectors)

        # 2. Lexical Keyword Overlap
        q_words = set(re.findall(r"\w+", query.lower()))
        lexical_scores = np.zeros(len(self.chunks), dtype=np.float32)

        if q_words:
            for i, chunk in enumerate(self.chunks):
                c_words = set(re.findall(r"\w+", chunk.text.lower()))
                inter = len(q_words.intersection(c_words))
                if inter > 0:
                    lexical_scores[i] = inter / max(1, len(q_words))

        # 3. Hibrit Skor Füzyonu
        combined_scores = hybrid_weight * dense_scores + (1.0 - hybrid_weight) * lexical_scores

        # En yüksek skorlu indeksleri sırala (azalan sıra)
        ranked_indices = np.argsort(combined_scores)[::-1]

        results: List[SearchResult] = []
        rank = 1

        for idx in ranked_indices:
            score = float(combined_scores[idx])
            if score >= threshold:
                results.append(
                    SearchResult(
                        chunk=self.chunks[idx],
                        score=score,
                        rank=rank,
                    )
                )
                rank += 1
                if len(results) >= top_k:
                    break

        return results

    def clear(self) -> None:
        """İndeksi sıfırlar."""
        self.chunks = []
        self.vectors = np.zeros((0, self.dim), dtype=np.float32)

    def get_stats(self) -> Dict[str, Any]:
        """İndeks durumu ve bellek istatistikleri."""
        docs = set(c.source_doc for c in self.chunks)
        vec_bytes = self.vectors.nbytes if len(self.vectors) > 0 else 0
        return {
            "total_chunks": len(self.chunks),
            "total_documents": len(docs),
            "embedding_dim": self.dim,
            "vector_memory_bytes": vec_bytes,
            "vector_memory_kb": round(vec_bytes / 1024.0, 2),
            "documents_list": list(docs),
        }

    def export_index(self, filepath: str) -> None:
        """
        İndeksi diske JSON ve NPY olarak kaydeder.
        """
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        meta_path = filepath if filepath.endswith(".json") else f"{filepath}.json"
        vec_path = meta_path.replace(".json", ".npy")

        data = {
            "dim": self.dim,
            "chunks": [c.to_dict() for c in self.chunks],
        }

        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        np.save(vec_path, self.vectors)

    def load_index(self, filepath: str) -> bool:
        """
        Diskten kaydedilmiş indeksi geri yükler.
        """
        meta_path = filepath if filepath.endswith(".json") else f"{filepath}.json"
        vec_path = meta_path.replace(".json", ".npy")

        if not os.path.exists(meta_path) or not os.path.exists(vec_path):
            return False

        with open(meta_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.dim = data.get("dim", self.dim)
        raw_chunks = data.get("chunks", [])

        self.chunks = [
            Chunk(
                id=c["id"],
                text=c["text"],
                source_doc=c["source_doc"],
                chunk_index=c["chunk_index"],
                start_char=c["start_char"],
                end_char=c["end_char"],
                token_count=c["token_count"],
                strategy=c.get("strategy", "fixed"),
                metadata=c.get("metadata", {}),
            )
            for c in raw_chunks
        ]

        self.vectors = np.load(vec_path)
        return True
