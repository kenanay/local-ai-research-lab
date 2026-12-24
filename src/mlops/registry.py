"""Local AI Research Lab - Model Registry & Lineage Engine
Faz 20: Production / MLOps
- Model versioning & governance (DEVELOPMENT, STAGING, PRODUCTION, ARCHIVED)
- Lineage tracking (base model, dataset hash, training config)
- Performance scorecard and deployment readiness gates
"""

from typing import Dict, Any, List, Optional
from datetime import datetime
import hashlib


class ModelRegistry:
    """Manages versioned models, lineage, and lifecycle stage transitions."""

    _models: Dict[str, Dict[str, Any]] = {
        "mini_gpt_v1.0.0": {
            "model_id": "mini_gpt_v1.0.0",
            "model_name": "MiniGPT-Turkish-Base",
            "version": "1.0.0",
            "stage": "ARCHIVED",
            "created_at": "2026-09-01T10:00:00Z",
            "parameters_m": 85.0,
            "lineage": {
                "base_model": "scratch",
                "dataset_checksum": "sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                "training_steps": 10000,
                "learning_rate": 0.0003
            },
            "metrics": {
                "eval_loss": 2.45,
                "perplexity": 11.59,
                "latency_p95_ms": 18.2,
                "throughput_tokens_sec": 1420
            },
            "tags": ["baseline", "pretrain"]
        },
        "mini_gpt_v1.1.0": {
            "model_id": "mini_gpt_v1.1.0",
            "model_name": "MiniGPT-Turkish-Instruct",
            "version": "1.1.0",
            "stage": "PRODUCTION",
            "created_at": "2026-10-01T14:30:00Z",
            "parameters_m": 85.0,
            "lineage": {
                "base_model": "mini_gpt_v1.0.0",
                "dataset_checksum": "sha256:7f83b1657ff1fc53b92dc18148a1d65dfc2d4b1fa3d677284addd200126d9069",
                "training_steps": 2500,
                "learning_rate": 0.00005
            },
            "metrics": {
                "eval_loss": 1.78,
                "perplexity": 5.93,
                "latency_p95_ms": 17.5,
                "throughput_tokens_sec": 1480
            },
            "tags": ["sft", "instruct", "active_champion"]
        },
        "mini_gpt_v1.2.0_rc1": {
            "model_id": "mini_gpt_v1.2.0_rc1",
            "model_name": "MiniGPT-Turkish-DPO",
            "version": "1.2.0-rc1",
            "stage": "STAGING",
            "created_at": "2026-10-15T09:15:00Z",
            "parameters_m": 85.0,
            "lineage": {
                "base_model": "mini_gpt_v1.1.0",
                "dataset_checksum": "sha256:c2b1897b2d0755f1be6b8e888e2287c71d6d84f475f3a0937a3d344ff9d02008",
                "training_steps": 800,
                "learning_rate": 0.00001
            },
            "metrics": {
                "eval_loss": 1.42,
                "perplexity": 4.14,
                "latency_p95_ms": 17.1,
                "throughput_tokens_sec": 1510
            },
            "tags": ["dpo", "alignment", "candidate"]
        }
    }

    @classmethod
    def list_models(cls) -> List[Dict[str, Any]]:
        return list(cls._models.values())

    @classmethod
    def get_model(cls, model_id: str) -> Optional[Dict[str, Any]]:
        return cls._models.get(model_id)

    @classmethod
    def register_model(
        cls,
        model_name: str,
        version: str,
        parameters_m: float,
        base_model: str,
        metrics: Dict[str, float],
        tags: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """Registers a new model version into the registry in DEVELOPMENT stage."""
        model_id = f"{model_name.lower().replace(' ', '_')}_v{version}"
        lineage_hash = hashlib.sha256(f"{model_id}-{datetime.utcnow().isoformat()}".encode()).hexdigest()

        entry = {
            "model_id": model_id,
            "model_name": model_name,
            "version": version,
            "stage": "DEVELOPMENT",
            "created_at": datetime.utcnow().isoformat() + "Z",
            "parameters_m": parameters_m,
            "lineage": {
                "base_model": base_model,
                "dataset_checksum": f"sha256:{lineage_hash[:32]}",
                "training_steps": 1000,
                "learning_rate": 0.0001
            },
            "metrics": metrics,
            "tags": tags or ["custom", "candidate"]
        }
        cls._models[model_id] = entry
        return entry

    @classmethod
    def transition_stage(
        cls,
        model_id: str,
        target_stage: str
    ) -> Dict[str, Any]:
        """Transitions a model between lifecycle stages with governance checks:
        DEVELOPMENT -> STAGING -> PRODUCTION -> ARCHIVED
        """
        valid_stages = ["DEVELOPMENT", "STAGING", "PRODUCTION", "ARCHIVED"]
        if target_stage not in valid_stages:
            return {"success": False, "error": f"Geçersiz aşama '{target_stage}'. Geçerli aşamalar: {valid_stages}"}

        model = cls._models.get(model_id)
        if not model:
            return {"success": False, "error": f"Model bulunamadı: '{model_id}'"}

        current_stage = model["stage"]

        # Governance readiness gate for PRODUCTION:
        if target_stage == "PRODUCTION":
            metrics = model.get("metrics", {})
            if metrics.get("perplexity", 999.0) > 10.0:
                return {
                    "success": False,
                    "error": f"Yönetişim Engeli: Model perplexity ({metrics.get('perplexity')}) > 10.0 eşiğinden yüksek olduğu için doğrudan PRODUCTION aşamasına geçirilemez."
                }
            # Demote current production model to ARCHIVED
            for m in cls._models.values():
                if m["stage"] == "PRODUCTION" and m["model_id"] != model_id:
                    m["stage"] = "ARCHIVED"

        model["stage"] = target_stage
        return {
            "success": True,
            "model_id": model_id,
            "previous_stage": current_stage,
            "new_stage": target_stage,
            "timestamp": datetime.utcnow().isoformat() + "Z"
        }
