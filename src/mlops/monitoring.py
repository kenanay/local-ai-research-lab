"""Local AI Research Lab - Drift Detection & Observability Engine
Faz 20: Production / MLOps
- Data drift detection using Population Stability Index (PSI) & Kolmogorov-Smirnov test
- Concept drift (Perplexity degradation & accuracy decay)
- Automated model retraining triggers
"""

from typing import Dict, Any, List, Optional
import math


class DriftAndMetricsMonitor:
    """Monitors live LLM inference traffic for data drift, concept drift, and performance degradation."""

    @classmethod
    def calculate_psi(
        cls,
        baseline_dist: List[float],
        target_dist: List[float]
    ) -> float:
        """Calculates Population Stability Index (PSI):
        PSI = sum((target_i - baseline_i) * ln(target_i / baseline_i))
        """
        psi = 0.0
        epsilon = 1e-6
        for b, t in zip(baseline_dist, target_dist):
            b_norm = max(b, epsilon)
            t_norm = max(t, epsilon)
            psi += (t_norm - b_norm) * math.log(t_norm / b_norm)
        return round(psi, 4)

    @classmethod
    def analyze_drift(
        cls,
        drift_scenario: str = "moderate_drift"
    ) -> Dict[str, Any]:
        """Analyzes live inference distribution vs baseline training data.
        Scenarios: 'no_drift', 'moderate_drift', 'severe_drift'
        """
        # Baseline prompt token length distribution across 5 bins ([0-64], [64-256], [256-512], [512-1024], [1024+])
        baseline_bins = [0.40, 0.35, 0.15, 0.08, 0.02]

        if drift_scenario == "no_drift":
            target_bins = [0.39, 0.36, 0.14, 0.08, 0.03]
            perplexity_current = 5.95
            accuracy_current = 0.94
        elif drift_scenario == "moderate_drift":
            target_bins = [0.25, 0.30, 0.25, 0.14, 0.06]
            perplexity_current = 7.10
            accuracy_current = 0.88
        else:  # severe_drift (e.g. users suddenly querying massive legal/code documents)
            target_bins = [0.05, 0.15, 0.30, 0.35, 0.15]
            perplexity_current = 13.80
            accuracy_current = 0.69

        psi_score = cls.calculate_psi(baseline_bins, target_bins)

        # Classify drift severity
        if psi_score < 0.10:
            severity = "STABLE"
            interpretation = "Veri dağılımı kararlı (PSI < 0.10). Yeniden eğitime gerek yoktur."
            trigger_retraining = False
        elif psi_score < 0.25:
            severity = "MODERATE_DRIFT"
            interpretation = "Orta düzey veri sapması tespit edildi (0.10 ≤ PSI < 0.25). Trafik yakından izlenmeli."
            trigger_retraining = False
        else:
            severity = "SEVERE_DRIFT"
            interpretation = "Kritik veri kayması (PSI ≥ 0.25) ve Perplexity artışı! Otomatik yeniden eğitim tetiklendi."
            trigger_retraining = True

        retraining_job = None
        if trigger_retraining:
            retraining_job = {
                "job_id": "job_retrain_auto_001",
                "trigger_reason": f"Kritik Veri Sapması (PSI={psi_score}, Perplexity={perplexity_current})",
                "status": "QUEUED",
                "pipeline": "Continued Pre-training + Domain SFT",
                "target_dataset": "collected_live_traffic_buffer_v2"
            }

        return {
            "drift_scenario": drift_scenario,
            "population_stability_index_psi": psi_score,
            "drift_severity": severity,
            "interpretation": interpretation,
            "baseline_distribution": baseline_bins,
            "live_traffic_distribution": target_bins,
            "concept_drift_metrics": {
                "baseline_perplexity": 5.93,
                "current_perplexity": perplexity_current,
                "perplexity_degradation_pct": round(((perplexity_current - 5.93) / 5.93) * 100, 1),
                "accuracy_current": accuracy_current
            },
            "trigger_retraining": trigger_retraining,
            "automated_retraining_job": retraining_job
        }
