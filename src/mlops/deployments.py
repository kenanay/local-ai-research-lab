"""Local AI Research Lab - Deployments & Canary Rollout Engine
Faz 20: Production / MLOps
- Blue/Green zero-downtime deployment cutover
- Canary rollouts with weighted traffic splitting (A/B testing)
- Automated metric evaluation and instant rollback trigger
"""

from typing import Dict, Any, List, Optional
import random


class DeploymentManager:
    """Simulates production LLM deployments, Canary traffic routing, and automated rollback."""

    _active_deployment: Dict[str, Any] = {
        "deployment_id": "dep_prod_current",
        "strategy": "canary",
        "stable_model": "mini_gpt_v1.1.0",
        "canary_model": "mini_gpt_v1.2.0_rc1",
        "traffic_split": {"stable_pct": 90.0, "canary_pct": 10.0},
        "status": "HEALTHY",
        "rollback_thresholds": {
            "max_error_rate_pct": 2.0,
            "max_p95_latency_ms": 30.0,
            "max_perplexity_spike": 8.0
        }
    }

    @classmethod
    def get_deployment_status(cls) -> Dict[str, Any]:
        return cls._active_deployment

    @classmethod
    def update_traffic_split(
        cls,
        canary_pct: float
    ) -> Dict[str, Any]:
        """Adjusts Canary traffic percentage (0% to 100%)."""
        if canary_pct < 0.0 or canary_pct > 100.0:
            return {"error": "Canary oranı 0 ile 100 arasında olmalıdır."}

        stable_pct = round(100.0 - canary_pct, 1)
        cls._active_deployment["traffic_split"] = {
            "stable_pct": stable_pct,
            "canary_pct": canary_pct
        }
        if canary_pct == 100.0:
            # Full promotion
            cls._active_deployment["stable_model"] = cls._active_deployment["canary_model"]
            cls._active_deployment["strategy"] = "blue_green"
            cls._active_deployment["status"] = "PROMOTED_TO_PRODUCTION"

        return {
            "traffic_split": cls._active_deployment["traffic_split"],
            "status": cls._active_deployment["status"]
        }

    @classmethod
    def simulate_canary_evaluation(
        cls,
        sample_requests: int = 1000,
        inject_canary_anomaly: bool = False
    ) -> Dict[str, Any]:
        """Simulates incoming production requests routed through Canary split.
        Compares Stable vs Canary telemetry and evaluates automated rollback rules.
        """
        canary_pct = cls._active_deployment["traffic_split"]["canary_pct"]
        canary_requests = int(sample_requests * (canary_pct / 100.0))
        stable_requests = sample_requests - canary_requests

        # Stable Metrics (Clean baseline)
        stable_latency_p95 = round(17.5 + random.uniform(-0.5, 0.8), 2)
        stable_error_rate = 0.08
        stable_perplexity = 5.93

        # Canary Metrics (Optional injected anomaly)
        if inject_canary_anomaly:
            canary_latency_p95 = round(48.2 + random.uniform(2.0, 5.0), 2)  # Latency breach
            canary_error_rate = 3.85  # Error rate breach (>2.0%)
            canary_perplexity = 9.40
            health = "ANOMALY_DETECTED"
            rollback_triggered = True
            rollback_reason = "Canary hata oranı (%3.85 > %2.0) ve P95 gecikme süresi (48.2ms > 30.0ms) güvenlik eşiklerini aştı."
        else:
            canary_latency_p95 = round(16.9 + random.uniform(-0.4, 0.5), 2)
            canary_error_rate = 0.04
            canary_perplexity = 4.14
            health = "HEALTHY"
            rollback_triggered = False
            rollback_reason = None

        # Execute rollback if triggered
        if rollback_triggered:
            cls._active_deployment["traffic_split"] = {"stable_pct": 100.0, "canary_pct": 0.0}
            cls._active_deployment["status"] = "ROLLED_BACK_TO_STABLE"
        else:
            cls._active_deployment["status"] = "HEALTHY"

        return {
            "total_requests": sample_requests,
            "stable_evaluation": {
                "model": cls._active_deployment["stable_model"],
                "requests_served": stable_requests,
                "error_rate_pct": stable_error_rate,
                "latency_p95_ms": stable_latency_p95,
                "perplexity": stable_perplexity
            },
            "canary_evaluation": {
                "model": cls._active_deployment["canary_model"],
                "requests_served": canary_requests,
                "error_rate_pct": canary_error_rate,
                "latency_p95_ms": canary_latency_p95,
                "perplexity": canary_perplexity
            },
            "system_health": health,
            "rollback_triggered": rollback_triggered,
            "rollback_reason": rollback_reason,
            "current_traffic_split": cls._active_deployment["traffic_split"]
        }
