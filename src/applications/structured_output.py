"""Local AI Research Lab - Structured Output & Constrained Decoding Engine
Faz 19: AI Applications
- JSON Schema definition & Pydantic validation
- Constrained decoding (Grammar/CFG logit masking) vs Unconstrained sampling
- JSON extraction, repair (syntax fixing, missing brackets, trailing commas)
- Schema recovery and accuracy metrics
"""

from typing import Dict, Any, List, Optional
import json
import re


# Standard Pedagogical Schemas
BUILTIN_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "entity_extraction": {
        "title": "NamedEntityExtraction",
        "type": "object",
        "description": "Metinden kişi, organizasyon, konum ve tarih varlıklarını çıkarır.",
        "properties": {
            "entities": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string"},
                        "label": {"type": "string", "enum": ["PERSON", "ORG", "LOC", "DATE", "TECH"]},
                        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0}
                    },
                    "required": ["text", "label", "confidence"]
                }
            },
            "summary": {"type": "string"},
            "sentiment": {"type": "string", "enum": ["pozitif", "nötr", "negatif"]}
        },
        "required": ["entities", "sentiment"]
    },
    "classification": {
        "title": "IntentAndTopicClassification",
        "type": "object",
        "description": "Kullanıcı talebini niyet ve kategori bazında sınıflandırır.",
        "properties": {
            "intent": {"type": "string", "enum": ["bilgi_alma", "teknik_destek", "şikayet", "fatura", "genel"]},
            "category": {"type": "string", "enum": ["yapay_zeka", "donanim", "yazilim", "bulut_sistemleri"]},
            "urgency": {"type": "string", "enum": ["düşük", "orta", "yüksek", "kritik"]},
            "reasoning": {"type": "string"},
            "confidence_score": {"type": "number", "minimum": 0.0, "maximum": 1.0}
        },
        "required": ["intent", "category", "urgency", "confidence_score"]
    },
    "sql_generation": {
        "title": "StructuredSQLQuery",
        "type": "object",
        "description": "Doğal dilden güvenli parametrik SQL sorgusu üretir.",
        "properties": {
            "table_target": {"type": "string"},
            "columns": {"type": "array", "items": {"type": "string"}},
            "where_conditions": {"type": "array", "items": {"type": "string"}},
            "sql_query": {"type": "string"},
            "is_read_only": {"type": "boolean"},
            "explanation": {"type": "string"}
        },
        "required": ["table_target", "columns", "sql_query", "is_read_only"]
    }
}


class SchemaConstraintEngine:
    """Simulates Structured Outputs via Constrained Decoding (Grammar-guided Logit Masking)
    versus Unconstrained Generation with Regex Repair.
    """

    @classmethod
    def get_schemas(cls) -> Dict[str, Dict[str, Any]]:
        return BUILTIN_SCHEMAS

    @classmethod
    def repair_malformed_json(cls, raw_text: str) -> Dict[str, Any]:
        """Extracts and repairs common LLM JSON syntax corruptions:
        - Markdown ```json ... ``` code blocks
        - Unclosed curly braces or brackets
        - Trailing commas before closing braces
        - Single quotes instead of double quotes
        """
        cleaned = raw_text.strip()
        
        # 1. Extract markdown code block if present
        match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned)
        if match:
            cleaned = match.group(1).strip()
            
        # 2. Extract innermost JSON object/array
        json_start = cleaned.find("{")
        if json_start != -1:
            json_end = cleaned.rfind("}")
            if json_end != -1 and json_end > json_start:
                cleaned = cleaned[json_start : json_end + 1]

        # 3. Replace single quotes around keys/values with double quotes
        cleaned = re.sub(r"(?<=[{\s,])'([^']+)'(?=\s*:)", r'"\1"', cleaned)
        cleaned = re.sub(r":\s*'([^']*)'", r': "\1"', cleaned)

        # 4. Remove trailing commas before closing braces/brackets
        cleaned = re.sub(r",\s*([}\]])", r"\1", cleaned)

        # 5. Fix missing closing brackets
        open_curlies = cleaned.count("{") - cleaned.count("}")
        if open_curlies > 0:
            cleaned += "}" * open_curlies

        open_squares = cleaned.count("[") - cleaned.count("]")
        if open_squares > 0:
            cleaned += "]" * open_squares

        try:
            parsed = json.loads(cleaned)
            return {
                "success": True,
                "repaired_text": cleaned,
                "parsed_data": parsed,
                "error": None
            }
        except Exception as e:
            return {
                "success": False,
                "repaired_text": cleaned,
                "parsed_data": None,
                "error": str(e)
            }

    @classmethod
    def validate_against_schema(cls, data: Dict[str, Any], schema: Dict[str, Any]) -> Dict[str, Any]:
        """Validates dictionary data against JSON Schema requirements and enums."""
        errors: List[str] = []
        required_keys = schema.get("required", [])

        # Check required fields
        for key in required_keys:
            if key not in data:
                errors.append(f"Zorunlu alan eksik: '{key}'")

        # Check property constraints and enums
        properties = schema.get("properties", {})
        for prop_name, prop_spec in properties.items():
            if prop_name in data:
                val = data[prop_name]
                expected_type = prop_spec.get("type")

                # Type check
                if expected_type == "string" and not isinstance(val, str):
                    errors.append(f"'{prop_name}' alanı string olmalı, {type(val).__name__} bulundu.")
                elif expected_type == "number" and not isinstance(val, (int, float)):
                    errors.append(f"'{prop_name}' alanı sayısal olmalı, {type(val).__name__} bulundu.")
                elif expected_type == "boolean" and not isinstance(val, bool):
                    errors.append(f"'{prop_name}' alanı boolean olmalı, {type(val).__name__} bulundu.")
                elif expected_type == "array" and not isinstance(val, list):
                    errors.append(f"'{prop_name}' alanı liste (array) olmalı, {type(val).__name__} bulundu.")

                # Enum check
                if "enum" in prop_spec and val not in prop_spec["enum"]:
                    errors.append(f"'{prop_name}' değeri '{val}', izin verilen enum listesinde yok: {prop_spec['enum']}")

        return {
            "is_valid": len(errors) == 0,
            "errors": errors,
            "valid_fields_count": len([k for k in properties.keys() if k in data and not any(k in err for err in errors)]),
            "total_schema_fields": len(properties)
        }

    @classmethod
    def simulate_constrained_decoding(
        cls,
        schema_key: str,
        unconstrained_tokens: int = 150,
        enforce_cfg: bool = True
    ) -> Dict[str, Any]:
        """Simulates constrained grammar-guided logit masking versus unconstrained generation.
        
        In constrained decoding (Outlines / llama.cpp grammar / JSON-mode):
        - Logits for tokens violating JSON syntax are masked to -infinity.
        - JSON validity is guaranteed to be 100%.
        - Latency overhead is minimal (finite state machine state transitions).
        """
        schema = BUILTIN_SCHEMAS.get(schema_key, BUILTIN_SCHEMAS["entity_extraction"])

        if enforce_cfg:
            # Constrained Grammar Masking (100% valid)
            sample_output = {
                "entity_extraction": {
                    "entities": [
                        {"text": "Yann LeCun", "label": "PERSON", "confidence": 0.98},
                        {"text": "Meta AI", "label": "ORG", "confidence": 0.99},
                        {"text": "Paris", "label": "LOC", "confidence": 0.95}
                    ],
                    "sentiment": "pozitif",
                    "summary": "Meta AI araştırmacısı Yann LeCun Paris konferansında açık kaynak modelleri sundu."
                },
                "classification": {
                    "intent": "teknik_destek",
                    "category": "yapay_zeka",
                    "urgency": "yüksek",
                    "reasoning": "Kullanıcı model fine-tuning sırasında CUDA bellek hatası (OOM) alıyor.",
                    "confidence_score": 0.94
                },
                "sql_generation": {
                    "table_target": "gpu_clusters",
                    "columns": ["cluster_id", "total_gpus", "interconnect_type"],
                    "where_conditions": ["total_gpus >= 8"],
                    "sql_query": "SELECT cluster_id, total_gpus, interconnect_type FROM gpu_clusters WHERE total_gpus >= 8;",
                    "is_read_only": True,
                    "explanation": "8 veya daha fazla GPU'ya sahip tüm hesaplama kümelerini listeler."
                }
            }.get(schema_key, {})

            validity_pct = 100.0
            rejection_count = 0
            decoding_mode = "Gramer Kısıtlı Kod Çözme (Constrained CFG / Finite State Machine Masking)"
            overhead_ms_per_token = 0.15
        else:
            # Unconstrained generation (may produce invalid JSON or markdown wrappers)
            sample_output = {
                "raw_text": "İşte istediğiniz JSON çıktısı:\n```json\n{\n  \"intent\": \"teknik_destek\",\n  \"category\": \"bilinmeyen_kategori\",\n  \"urgency\": \"acil\",,\n}\n```"
            }
            validity_pct = 78.5
            rejection_count = 3
            decoding_mode = "Kısıtlamasız Üretim + Post-Processing Regex Repair"
            overhead_ms_per_token = 0.0

        total_latency_ms = round(unconstrained_tokens * (12.0 + overhead_ms_per_token), 2)

        return {
            "schema_key": schema_key,
            "schema_title": schema["title"],
            "enforce_cfg": enforce_cfg,
            "decoding_mode": decoding_mode,
            "validity_pct": validity_pct,
            "rejections_or_repairs": rejection_count,
            "total_tokens": unconstrained_tokens,
            "estimated_latency_ms": total_latency_ms,
            "sample_output": sample_output,
            "guarantees": [
                "100% JSON sözdizimi doğruluğu (Parantez ve tırnak kapanışları garantilidir)" if enforce_cfg else "Sözdizimi hatası riski mevcuttur (Post-parse repair gerekir)",
                "Şema tipleri ve 'enum' kısıtları logit maskeleme ile zorlanır" if enforce_cfg else "Enum harici halüsinasyon değerler üretilebilir",
                "Downstream servisler ve veri tabanları için anında deserialization uyumu"
            ]
        }
