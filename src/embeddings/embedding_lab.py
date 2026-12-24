"""Pedagogical Token Embedding & Cosine Similarity Inspector."""

from __future__ import annotations

import hashlib
import math
from typing import Any, Dict, List


class EmbeddingLab:
    """Deterministic local embedding projector for educational inspection and similarity."""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def embed_text(self, text: str) -> List[float]:
        """Project text into a unit-normalized dense vector using hashed n-gram features."""
        vec = [0.0] * self.dim
        tokens = [t for t in text.lower().split() if t]
        if not tokens:
            return vec

        for tok in tokens:
            # Word-level + character trigram hashing for semantic/morphological overlap
            features = [tok] + [tok[i : i + 3] for i in range(max(0, len(tok) - 2))]
            for feat in features:
                digest = hashlib.sha256(feat.encode("utf-8")).digest()
                idx = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                vec[idx] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec

    @staticmethod
    def cosine_similarity(a: List[float], b: List[float]) -> float:
        if len(a) != len(b) or not a:
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        if na == 0.0 or nb == 0.0:
            return 0.0
        return dot / (na * nb)

    def similarity_matrix(self, texts: List[str]) -> Dict[str, Any]:
        embeddings = [self.embed_text(t) for t in texts]
        n = len(texts)
        matrix = [
            [round(self.cosine_similarity(embeddings[i], embeddings[j]), 4) for j in range(n)]
            for i in range(n)
        ]
        return {
            "dim": self.dim,
            "texts": texts,
            "similarity_matrix": matrix,
            "vector_norms": [round(math.sqrt(sum(v * v for v in emb)), 4) for emb in embeddings],
        }
