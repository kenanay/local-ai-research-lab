"""Dataset quality scoring and heuristic filtering (Gopher/FineWeb-inspired)."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class QualityAssessment:
    score: float  # 0.0 - 1.0
    passed: bool
    char_count: int
    word_count: int
    alpha_ratio: float
    unique_word_ratio: float
    duplicate_line_ratio: float
    entropy_bits: float
    issues: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "score": round(self.score, 4),
            "passed": self.passed,
            "char_count": self.char_count,
            "word_count": self.word_count,
            "alpha_ratio": round(self.alpha_ratio, 4),
            "unique_word_ratio": round(self.unique_word_ratio, 4),
            "duplicate_line_ratio": round(self.duplicate_line_ratio, 4),
            "entropy_bits": round(self.entropy_bits, 4),
            "issues": self.issues,
        }


class DataQualityAnalyzer:
    """Evaluates document text quality for pretraining/SFT/RAG ingestion."""

    _WORD_RE = re.compile(r"\w+", re.UNICODE)

    def __init__(
        self,
        min_chars: int = 20,
        min_words: int = 5,
        min_alpha_ratio: float = 0.55,
        min_unique_word_ratio: float = 0.30,
        max_duplicate_line_ratio: float = 0.40,
    ) -> None:
        self.min_chars = min_chars
        self.min_words = min_words
        self.min_alpha_ratio = min_alpha_ratio
        self.min_unique_word_ratio = min_unique_word_ratio
        self.max_duplicate_line_ratio = max_duplicate_line_ratio

    @staticmethod
    def _shannon_entropy(text: str) -> float:
        if not text:
            return 0.0
        counts = Counter(text)
        total = len(text)
        return -sum((c / total) * math.log2(c / total) for c in counts.values())

    def assess(self, text: str) -> QualityAssessment:
        stripped = text.strip()
        char_count = len(stripped)
        words = self._WORD_RE.findall(stripped.lower())
        word_count = len(words)

        alpha_chars = sum(1 for ch in stripped if ch.isalpha())
        alpha_ratio = alpha_chars / char_count if char_count > 0 else 0.0
        unique_word_ratio = len(set(words)) / word_count if word_count > 0 else 0.0

        lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
        if len(lines) > 1:
            dup_line_ratio = 1.0 - (len(set(lines)) / len(lines))
        else:
            dup_line_ratio = 0.0

        entropy = self._shannon_entropy(stripped)
        issues: List[str] = []
        penalty = 0.0

        if char_count < self.min_chars:
            issues.append(f"Metin çok kısa ({char_count} < {self.min_chars} karakter).")
            penalty += 0.35
        if word_count < self.min_words:
            issues.append(f"Kelime sayısı yetersiz ({word_count} < {self.min_words}).")
            penalty += 0.25
        if alpha_ratio < self.min_alpha_ratio:
            issues.append(f"Harf oranı düşük ({alpha_ratio:.2f} < {self.min_alpha_ratio:.2f}).")
            penalty += 0.20
        if word_count >= 5 and unique_word_ratio < self.min_unique_word_ratio:
            issues.append(
                f"Tekrarlayan kelime oranı yüksek (benzersiz oran: {unique_word_ratio:.2f})."
            )
            penalty += 0.20
        if dup_line_ratio > self.max_duplicate_line_ratio:
            issues.append(f"Tekrarlayan satır oranı yüksek ({dup_line_ratio:.2f}).")
            penalty += 0.15

        score = max(0.0, min(1.0, 1.0 - penalty))
        passed = score >= 0.6 and len(issues) == 0

        return QualityAssessment(
            score=score,
            passed=passed,
            char_count=char_count,
            word_count=word_count,
            alpha_ratio=alpha_ratio,
            unique_word_ratio=unique_word_ratio,
            duplicate_line_ratio=dup_line_ratio,
            entropy_bits=entropy,
            issues=issues,
        )
