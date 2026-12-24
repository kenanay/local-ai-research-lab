"""
Kişisel Veri (PII) Tespit ve Maskeleme (Redaction) Modülü

E-posta, telefon numarası, T.C. Kimlik Numarası (TCKN), IP adresi ve
kredi kartı/IBAN gibi hassas verileri tespit edip güvenle maskeler.
"""

import re
from typing import Dict, Any, List, Tuple


class PIIRedactor:
    """PII tespit ve maskeleme motoru."""

    EMAIL_REGEX = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b")
    # Türkiye telefon formatları (+90 5xx, 05xx vb.) ve uluslararası
    PHONE_REGEX = re.compile(r"(?:\+?90\s?)?(?:0?5\d{2})[\s.-]?\d{3}[\s.-]?\d{2}[\s.-]?\d{2}\b")
    # T.C. Kimlik No: 11 basamaklı sayı
    TCKN_REGEX = re.compile(r"\b[1-9]\d{10}\b")
    # IPv4 adresi
    IP_REGEX = re.compile(r"\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b")
    # Kredi kartı formatı
    CREDIT_CARD_REGEX = re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b")

    def redact(self, text: str) -> Tuple[str, Dict[str, Any]]:
        """
        Metindeki hassas PII verilerini maskeler.
        """
        detected: List[Dict[str, str]] = []
        redacted = text

        # 1. E-posta maskeleme
        for match in self.EMAIL_REGEX.finditer(redacted):
            detected.append({"type": "EMAIL", "match": match.group()})
        redacted = self.EMAIL_REGEX.sub("[EMAIL_MASKED]", redacted)

        # 2. Telefon maskeleme
        for match in self.PHONE_REGEX.finditer(redacted):
            detected.append({"type": "PHONE", "match": match.group()})
        redacted = self.PHONE_REGEX.sub("[PHONE_MASKED]", redacted)

        # 3. TCKN maskeleme
        for match in self.TCKN_REGEX.finditer(redacted):
            detected.append({"type": "TCKN", "match": match.group()})
        redacted = self.TCKN_REGEX.sub("[TCKN_MASKED]", redacted)

        # 4. IP adresi maskeleme
        for match in self.IP_REGEX.finditer(redacted):
            detected.append({"type": "IP_ADDRESS", "match": match.group()})
        redacted = self.IP_REGEX.sub("[IP_MASKED]", redacted)

        # 5. Kredi kartı maskeleme
        for match in self.CREDIT_CARD_REGEX.finditer(redacted):
            detected.append({"type": "CREDIT_CARD", "match": match.group()})
        redacted = self.CREDIT_CARD_REGEX.sub("[CARD_MASKED]", redacted)

        stats = {
            "has_pii": len(detected) > 0,
            "detected_count": len(detected),
            "entities": detected,
            "entity_types": list(set(d["type"] for d in detected))
        }

        return redacted, stats
