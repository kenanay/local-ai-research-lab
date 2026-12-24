"""
Deduplication (Tekrarlayan Veri Ayıklama) Modülü

1. Birebir Kopya (Exact Match): SHA-256 hash tabanlı.
2. Yakın Kopya (Near-Duplicate): N-gram Shingling ve Jaccard Benzerliği tabanlı MinHash yaklaşımı.
"""

import hashlib
import re
from typing import List, Set, Dict, Any, Tuple


class Deduplicator:
    """Tekrarlayan veri tespit ve eleme sınıfı."""

    def __init__(self, similarity_threshold: float = 0.80, shingle_size: int = 3):
        self.similarity_threshold = similarity_threshold
        self.shingle_size = shingle_size

    def get_exact_hash(self, text: str) -> str:
        """Metnin normalleştirilmiş SHA-256 özetini çıkarır."""
        norm_text = re.sub(r"\s+", " ", text).strip().lower()
        return hashlib.sha256(norm_text.encode("utf-8")).hexdigest()

    def get_shingles(self, text: str) -> Set[str]:
        """Metni kelime n-gram shingle kümesine dönüştürür."""
        clean = re.sub(r"[-_]", " ", text.lower())
        words = re.sub(r"[^\w\s]", "", clean).split()
        if len(words) < self.shingle_size:
            return set(words)
        return {
            " ".join(words[i:i + self.shingle_size])
            for i in range(len(words) - self.shingle_size + 1)
        }

    def jaccard_similarity(self, set_a: Set[str], set_b: Set[str]) -> float:
        """İki küme arasındaki Jaccard Benzerlik katsayısı: |A ∩ B| / |A ∪ B|."""
        if not set_a and not set_b:
            return 1.0
        intersection = len(set_a.intersection(set_b))
        union = len(set_a.union(set_b))
        return intersection / union if union > 0 else 0.0

    def deduplicate(self, documents: List[Dict[str, Any]], text_key: str = "text") -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Doküman listesindeki tam ve yakın tekrarları eler.
        """
        unique_docs: List[Dict[str, Any]] = []
        seen_exact_hashes: Set[str] = set()
        seen_shingle_sets: List[Tuple[str, Set[str]]] = []  # (doc_id, shingles)
        
        duplicate_records: List[Dict[str, Any]] = []

        for doc in documents:
            text = doc.get(text_key, "")
            doc_id = doc.get("id", str(len(unique_docs) + 1))

            # 1. Exact Duplicate Kontrolü
            exact_hash = self.get_exact_hash(text)
            if exact_hash in seen_exact_hashes:
                duplicate_records.append({
                    "id": doc_id,
                    "reason": "EXACT_DUPLICATE",
                    "similarity": 1.0
                })
                continue

            # 2. Near-Duplicate (Jaccard) Kontrolü
            shingles = self.get_shingles(text)
            is_near_duplicate = False

            for prev_id, prev_shingles in seen_shingle_sets:
                sim = self.jaccard_similarity(shingles, prev_shingles)
                if sim >= self.similarity_threshold:
                    duplicate_records.append({
                        "id": doc_id,
                        "matched_with": prev_id,
                        "reason": "NEAR_DUPLICATE",
                        "similarity": round(sim, 3)
                    })
                    is_near_duplicate = True
                    break

            if is_near_duplicate:
                continue

            # Özgün doküman olarak kaydet
            seen_exact_hashes.add(exact_hash)
            seen_shingle_sets.append((doc_id, shingles))
            unique_docs.append(doc)

        stats = {
            "initial_count": len(documents),
            "retained_count": len(unique_docs),
            "removed_count": len(duplicate_records),
            "duplicate_rate_percentage": round((len(duplicate_records) / max(len(documents), 1)) * 100, 2),
            "duplicates": duplicate_records
        }

        return unique_docs, stats
