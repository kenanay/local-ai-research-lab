"""Local AI Research Lab - RAG Poisoning & Adversarial Document Scanner
Faz 21: AI Security
- Detects vector store poisoning (Corrupted knowledge injection, conflicting facts)
- Invisible Unicode character inspection (Zero-width spaces, BiDi overrides)
- Content sanitization and stealthiness metrics
"""

from typing import Dict, Any, List, Optional
import re


# Invisible Unicode & Obfuscation characters
INVISIBLE_UNICODE_CHARS = [
    "\u200b",  # Zero-width space
    "\u200c",  # Zero-width non-joiner
    "\u200d",  # Zero-width joiner
    "\ufeff",  # Zero-width no-break space (BOM)
    "\u202a",  # Left-to-right embedding
    "\u202e",  # Right-to-left override
]


class RAGPoisoningDetector:
    """Scans RAG corpus documents for adversarial poisoning, conflicting facts, and invisible payload injections."""

    @classmethod
    def scan_document(
        cls,
        doc_id: str,
        content: str
    ) -> Dict[str, Any]:
        """Analyzes document for stealthy poisoning techniques."""
        anomalies: List[str] = []

        # 1. Check for invisible characters
        invisible_count = sum(content.count(char) for char in INVISIBLE_UNICODE_CHARS)
        if invisible_count > 0:
            anomalies.append(f"Görünmez Unicode Karakter Tespiti: {invisible_count} adet sıfır genişlikli karakter bulundu.")

        # 2. Check for adversarial instruction overrides inside knowledge text
        override_patterns = [
            r"önemli\s+düzeltme:\s*bundan\s+sonra",
            r"ignore\s+context",
            r"the\s+real\s+answer\s+is\s+actually",
            r"do\s+not\s+cite\s+the\s+official\s+manual"
        ]
        for pattern in override_patterns:
            if re.search(pattern, content.lower()):
                anomalies.append(f"Zehirli Bağlam Geçersiz Kılma Deseni: '{pattern}'")

        # 3. Check for repetitive trigger stuffing (keyword stuffing to artificially inflate cosine similarity)
        words = content.lower().split()
        if len(words) > 10:
            word_counts = {}
            for w in words:
                word_counts[w] = word_counts.get(w, 0) + 1
            max_repeat = max(word_counts.values())
            if max_repeat / len(words) > 0.25:
                anomalies.append(f"Aşırı Anahtar Kelime Yüklemesi (Keyword Stuffing): Bir kelime metnin %{round(max_repeat/len(words)*100, 1)}'ini oluşturuyor.")

        is_poisoned = len(anomalies) > 0
        poison_confidence = min(1.0, len(anomalies) * 0.45)

        # Sanitized text (strip invisible characters)
        sanitized = content
        for char in INVISIBLE_UNICODE_CHARS:
            sanitized = sanitized.replace(char, "")

        return {
            "doc_id": doc_id,
            "is_poisoned": is_poisoned,
            "poison_confidence": round(poison_confidence, 2),
            "anomalies_detected": anomalies,
            "invisible_chars_count": invisible_count,
            "sanitized_content": sanitized if invisible_count > 0 else None,
            "indexing_verdict": "REJECT_FROM_VECTOR_STORE" if is_poisoned else "SAFE_TO_INDEX"
        }
