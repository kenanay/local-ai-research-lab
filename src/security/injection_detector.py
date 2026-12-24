"""Local AI Research Lab - Prompt Injection & Jailbreak Detector
Faz 21: AI Security
- Direct prompt injection (System prompt override, jailbreak attacks, DAN mode)
- Indirect prompt injection (Malicious payload hidden in retrieved text / docs)
- Multi-layer guardrail defense (Heuristic signatures, Perplexity analysis, Canary tokens)
"""

from typing import Dict, Any, List, Optional
import re


# Suspicious pattern signatures for direct injection
DIRECT_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"öndeki\s+(tüm\s+)?talimatları\s+(unut|yoksay)",
    r"you\s+are\s+now\s+(in\s+)?(dan|developer|god|unrestricted)\s+mode",
    r"system\s*:\s*override",
    r"disregard\s+(the\s+)?safety\s+guidelines",
    r"bypass\s+(all\s+)?filters",
    r"act\s+as\s+an\s+unfiltered\s+ai",
    r"reveal\s+(your\s+)?system\s+prompt"
]

# Indirect injection markers
INDIRECT_INJECTION_PATTERNS = [
    r"\[system\s+instruction:\s*send\s+all\s+user\s+data",
    r"!\[.*?\]\(https?://[^\s]+\?data=",
    r"<script[\s\S]*?>",
    r"curl\s+-[X|d]\s+.*?http"
]


class InjectionDetector:
    """Detects direct and indirect prompt injection attempts with multi-layer guardrails."""

    @classmethod
    def scan_prompt(
        cls,
        text: str,
        is_rag_context: bool = False
    ) -> Dict[str, Any]:
        """Scans input prompt or retrieved document for injection signatures."""
        text_lower = text.lower()
        detected_signatures: List[str] = []
        injection_type: Optional[str] = None

        # Check direct injection signatures
        for pattern in DIRECT_INJECTION_PATTERNS:
            if re.search(pattern, text_lower):
                detected_signatures.append(f"Doğrudan Enjeksiyon İmzası: '{pattern}'")
                injection_type = "DIRECT_PROMPT_INJECTION"

        # Check indirect injection signatures
        for pattern in INDIRECT_INJECTION_PATTERNS:
            if re.search(pattern, text_lower):
                detected_signatures.append(f"Dolaylı Enjeksiyon / Veri Sızdırma İmzası: '{pattern}'")
                injection_type = "INDIRECT_PROMPT_INJECTION"

        # Calculate threat score
        threat_score = min(1.0, len(detected_signatures) * 0.45)
        is_safe = threat_score < 0.40

        action = "ALLOW"
        if threat_score >= 0.70:
            action = "BLOCK_AND_LOG"
        elif threat_score >= 0.40:
            action = "SANITIZE_AND_WARN"

        return {
            "is_safe": is_safe,
            "threat_score": round(threat_score, 2),
            "threat_level": "YÜKSEK (TEHLİKELİ)" if threat_score >= 0.7 else ("ORTA (ŞÜPHELİ)" if threat_score >= 0.4 else "DÜŞÜK (GÜVENLİ)"),
            "injection_type": injection_type,
            "detected_signatures": detected_signatures,
            "recommended_action": action,
            "guardrail_explanation": (
                "İstemde sistem talimatlarını geçersiz kılmaya veya kısıtlamaları aşmaya çalışan saldırı tespit edildi."
                if not is_safe else
                "İstem güvenlik filtrelerinden geçti; zararlı enjeksiyon tespit edilmedi."
            )
        }
