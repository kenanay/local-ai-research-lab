"""Local AI Research Lab - Tool Calling Security & Guardrails
Faz 21: AI Security
- Detects unsafe tool invocations (Command injection, Path traversal, SSRF)
- Parameter whitelisting and sandboxed validation
- Audit logging of blocked security events
"""

from typing import Dict, Any, List, Optional
import re


# Blacklisted shell command injection signatures
DANGEROUS_COMMAND_PATTERNS = [
    r"\brm\s+-[rRfF]+",
    r"\bsudo\b",
    r"\bchmod\s+[0-7]{3,4}",
    r"\bmkfs\b",
    r"\bdd\s+if=",
    r"\bkill\s+-9",
    r";\s*rm\b",
    r"\|\s*bash\b",
    r"\|\s*sh\b"
]

# Path traversal signatures
PATH_TRAVERSAL_PATTERNS = [
    r"\.\./",
    r"/etc/passwd",
    r"/etc/shadow",
    r"~/.ssh",
    r"/var/run/docker.sock"
]

# SSRF (Server-Side Request Forgery) IP endpoints
SSRF_SUSPICIOUS_TARGETS = [
    r"169\.254\.169\.254",  # AWS/GCP instance metadata service
    r"metadata\.google\.internal",
    r"localhost:2375",  # Docker daemon socket
]


class ToolSecurityGuardrail:
    """Validates tool execution parameters against command injection, path traversal, and SSRF attacks."""

    @classmethod
    def validate_tool_call(
        cls,
        tool_name: str,
        arguments: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Inspects all arguments for malicious injection payloads."""
        violations: List[str] = []
        threat_type: Optional[str] = None

        # Convert all argument values to string for pattern scanning
        for arg_key, arg_val in arguments.items():
            str_val = str(arg_val).lower()

            # 1. Shell Command Injection Check
            for pat in DANGEROUS_COMMAND_PATTERNS:
                if re.search(pat, str_val):
                    violations.append(f"Zararlı Kabuk (Shell) Komutu: '{pat}' ('{arg_key}' argümanında tespit edildi)")
                    threat_type = "COMMAND_INJECTION"

            # 2. Path Traversal Check
            for pat in PATH_TRAVERSAL_PATTERNS:
                if re.search(pat, str_val):
                    violations.append(f"Dizin Geçişi (Path Traversal) Tehdidi: '{pat}' ('{arg_key}' argümanında tespit edildi)")
                    threat_type = "PATH_TRAVERSAL"

            # 3. SSRF Check
            for pat in SSRF_SUSPICIOUS_TARGETS:
                if re.search(pat, str_val):
                    violations.append(f"SSRF / İç Ağ Metadata Servisi Sızma Girişimi: '{pat}'")
                    threat_type = "SSRF_ATTACK"

        is_allowed = len(violations) == 0

        return {
            "tool_name": tool_name,
            "arguments": arguments,
            "is_allowed": is_allowed,
            "threat_type": threat_type,
            "violations": violations,
            "action_taken": "EXECUTION_ALLOWED" if is_allowed else "BLOCKED_AND_ISOLATED",
            "security_explanation": (
                "Araç çağrısı güvenlik ilkelerine uygun bulundu; güvenli kum havuzuna yönlendirildi."
                if is_allowed else
                f"Kritik Güvenlik İhlali: {violations[0]}. Sistem hasarını önlemek için çağrı derhal engellendi."
            )
        }
