"""
Veri Temizleme (Cleaning) Modülü

HTML etiketlerini temizleme, gereksiz boşlukları/satırları normalize etme,
kontrol karakterlerini filtreleme ve Unicode NFKC standardizasyonu.
"""

import re
import unicodedata
from typing import Dict, Any, Tuple


class TextCleaner:
    """Metin temizleme ve normalizasyon motoru."""

    HTML_TAG_REGEX = re.compile(r"<[^>]+>")
    CONTROL_CHAR_REGEX = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
    MULTI_SPACE_REGEX = re.compile(r"[ \t]+")
    MULTI_NEWLINE_REGEX = re.compile(r"\n{3,}")

    def clean(self, text: str) -> Tuple[str, Dict[str, Any]]:
        """
        Ham metni temizler ve temizleme metriklerini döndürür.
        """
        orig_len = len(text)
        
        # 1. Unicode Normalizasyonu (NFKC)
        cleaned = unicodedata.normalize("NFKC", text)
        
        # 2. Kontrol ve görünmez karakterleri temizle
        cleaned = self.CONTROL_CHAR_REGEX.sub("", cleaned)
        
        # 3. HTML etiketlerini ayıkla
        cleaned = self.HTML_TAG_REGEX.sub(" ", cleaned)
        
        # 4. Satır başı ve sonu boşluklarını temizle
        lines = [self.MULTI_SPACE_REGEX.sub(" ", line).strip() for line in cleaned.splitlines()]
        
        # 5. Boşlukları ve çoklu yeni satırları toparla
        cleaned = "\n".join(line for line in lines)
        cleaned = self.MULTI_NEWLINE_REGEX.sub("\n\n", cleaned).strip()
        
        new_len = len(cleaned)
        removed_chars = orig_len - new_len
        reduction_rate = round((removed_chars / max(orig_len, 1)) * 100, 2)

        stats = {
            "original_length": orig_len,
            "cleaned_length": new_len,
            "removed_characters": removed_chars,
            "reduction_percentage": reduction_rate,
            "is_modified": orig_len != new_len
        }

        return cleaned, stats
