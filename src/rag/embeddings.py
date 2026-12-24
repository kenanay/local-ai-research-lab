"""
Local AI Research Lab - Faz 10: RAG (Retrieval-Augmented Generation)
Bölüm 34: Dense Vector Embeddings & Cosine Similarity Motoru
"""

import math
import hashlib
import re
from typing import List, Union, Set
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

STOP_WORDS: Set[str] = {
    "ve", "ile", "bir", "bu", "şu", "o", "da", "de", "için", "gibi",
    "ise", "daha", "en", "çok", "her", "şey", "ama", "fakat", "lakin",
    "the", "a", "an", "and", "or", "in", "on", "at", "to", "for", "with"
}


def cosine_similarity(u: np.ndarray, v: np.ndarray) -> float:
    """
    İki vektör arasındaki Cosine Benzerliği:
        cos(theta) = (u . v) / (||u|| * ||v||)
    Aralık: [-1.0, 1.0]. Normalize vektörlerde doğrudan u . v değeridir.
    """
    norm_u = np.linalg.norm(u)
    norm_v = np.linalg.norm(v)
    if norm_u == 0.0 or norm_v == 0.0:
        return 0.0
    dot = np.dot(u, v)
    return float(np.clip(dot / (norm_u * norm_v), -1.0, 1.0))


def euclidean_distance(u: np.ndarray, v: np.ndarray) -> float:
    """
    Öklid (L2) Mesafesi:
        d(u, v) = sqrt(sum((u_i - v_i)^2))
    """
    return float(np.linalg.norm(u - v))


def batch_cosine_similarity(query_vec: np.ndarray, doc_matrix: np.ndarray) -> np.ndarray:
    """
    Sorgu vektörü ile N adet doküman vektörü matrisi arasındaki benzerlikleri vektörize hesaplar.
    query_vec: (D,)
    doc_matrix: (N, D)
    Dönüş: (N,) benzerlik skorları
    """
    if len(doc_matrix) == 0:
        return np.array([], dtype=np.float32)

    q_norm = np.linalg.norm(query_vec)
    if q_norm == 0.0:
        return np.zeros(len(doc_matrix), dtype=np.float32)

    q_unit = query_vec / q_norm
    d_norms = np.linalg.norm(doc_matrix, axis=1, keepdims=True)
    d_norms = np.where(d_norms == 0.0, 1.0, d_norms)
    d_unit = doc_matrix / d_norms

    scores = np.dot(d_unit, q_unit)
    return np.clip(scores, -1.0, 1.0)


class LocalDenseEmbedder:
    """
    Yerel Deterministik Dense Embedding Motoru:
    Harici büyük model indirme bağımlılığı olmadan, PyTorch tabanlı sözcük ve karakter n-gram projeksiyonu ile
    sabit boyutlu (dim=64/128/384) anlamsal yoğun vektörler üretir.
    """

    def __init__(self, dim: int = 128, vocab_buckets: int = 8192, seed: int = 42):
        self.dim = dim
        self.vocab_buckets = vocab_buckets
        self.seed = seed

        # Deterministik projeksiyon matrisi oluştur
        torch.manual_seed(seed)
        self.proj_table = nn.Embedding(vocab_buckets, dim)
        nn.init.normal_(self.proj_table.weight, mean=0.0, std=1.0 / math.sqrt(dim))

    def _hash_token(self, token: str) -> int:
        """Deterministik token hash fonksiyonu (MD5 tabanlı)"""
        h = int(hashlib.md5(token.lower().encode("utf-8")).hexdigest()[:8], 16)
        return h % self.vocab_buckets

    def embed_text(self, text: str) -> np.ndarray:
        """
        Tek bir metin dizisini L2-normalize edilmiş dense embedding vektörüne dönüştürür.
        Shape: (dim,)
        """
        clean = text.strip()
        if not clean:
            return np.zeros(self.dim, dtype=np.float32)

        # Kelimeleri çıkar
        words = re.findall(r"\w+", clean.lower())
        meaningful_words = [w for w in words if w not in STOP_WORDS]
        if not meaningful_words:
            meaningful_words = words

        # Trigramlar (subword / morfolojik kök analizi için)
        trigrams = [clean[i : i + 3].lower() for i in range(len(clean) - 2)]
        all_tokens = meaningful_words + trigrams[: min(64, len(trigrams))]

        if not all_tokens:
            return np.zeros(self.dim, dtype=np.float32)

        token_indices = [self._hash_token(tok) for tok in all_tokens]
        idx_tensor = torch.tensor(token_indices, dtype=torch.long)

        with torch.no_grad():
            embeddings = self.proj_table(idx_tensor)  # (K, dim)
            # Ağırlıklı ortalama (anlamlı kelimelere ve uzun terimlere yüksek katsayı ver)
            weights = torch.ones(len(all_tokens), 1)
            for i, tok in enumerate(all_tokens):
                if tok in meaningful_words:
                    # Uzun teknik terimler (FlashAttention, RMSNorm) daha yüksek bilgi taşır
                    weights[i] = 2.0 + min(len(tok) * 0.3, 3.0)

            mean_vec = torch.sum(embeddings * weights, dim=0) / torch.sum(weights)
            # L2 normalizasyonu
            unit_vec = F.normalize(mean_vec.unsqueeze(0), p=2, dim=1).squeeze(0)

        return unit_vec.cpu().numpy().astype(np.float32)

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        """
        Metin listesini matrise dönüştürür.
        Shape: (N, dim)
        """
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        vecs = [self.embed_text(t) for t in texts]
        return np.stack(vecs, axis=0)
