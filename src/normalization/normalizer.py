"""Text normalization pipeline for canonical dataset preparation."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal

UnicodeForm = Literal["NFC", "NFD", "NFKC", "NFKD"]


@dataclass
class NormalizationReport:
    original_length: int
    normalized_length: int
    unicode_form: str
    collapsed_whitespace: int
    removed_control_chars: int
    lowercased: bool
    steps_applied: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "original_length": self.original_length,
            "normalized_length": self.normalized_length,
            "char_delta": self.normalized_length - self.original_length,
            "unicode_form": self.unicode_form,
            "collapsed_whitespace": self.collapsed_whitespace,
            "removed_control_chars": self.removed_control_chars,
            "lowercased": self.lowercased,
            "steps_applied": self.steps_applied,
        }


class TextNormalizer:
    """Deterministic Unicode, whitespace, and punctuation normalizer."""

    _CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
    _MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
    _MULTI_NEWLINE_RE = re.compile(r"\n{3,}")

    def __init__(
        self,
        unicode_form: UnicodeForm = "NFKC",
        lowercase: bool = False,
        collapse_whitespace: bool = True,
        strip_control_chars: bool = True,
    ) -> None:
        self.unicode_form: UnicodeForm = unicode_form
        self.lowercase = lowercase
        self.collapse_whitespace = collapse_whitespace
        self.strip_control_chars = strip_control_chars

    def normalize(self, text: str) -> tuple[str, NormalizationReport]:
        original_len = len(text)
        steps: List[str] = []
        out = text.replace("\r\n", "\n").replace("\r", "\n")

        # 1. Unicode normalization
        out = unicodedata.normalize(self.unicode_form, out)
        steps.append(f"unicode_{self.unicode_form}")

        # 2. Control characters
        removed_ctrl = 0
        if self.strip_control_chars:
            out, removed_ctrl = self._CONTROL_RE.subn("", out)
            steps.append("strip_control_chars")

        # 3. Whitespace normalization
        collapsed = 0
        if self.collapse_whitespace:
            out, c1 = self._MULTI_SPACE_RE.subn(" ", out)
            out, c2 = self._MULTI_NEWLINE_RE.subn("\n\n", out)
            collapsed = c1 + c2
            out = "\n".join(line.strip() for line in out.split("\n")).strip()
            steps.append("collapse_whitespace")

        # 4. Optional lowercasing
        if self.lowercase:
            out = out.lower()
            steps.append("lowercase")

        report = NormalizationReport(
            original_length=original_len,
            normalized_length=len(out),
            unicode_form=self.unicode_form,
            collapsed_whitespace=collapsed,
            removed_control_chars=removed_ctrl,
            lowercased=self.lowercase,
            steps_applied=steps,
        )
        return out, report
