"""Unit Tests for Faz 20: Production / MLOps Lab (Bölüm 106)
Verifies:
- Model Registry lifecycle, versioning, and governance gates
- Blue/Green and Canary deployment traffic splitting and auto-rollback
- Data and Concept Drift detection (PSI) and automated retraining trigger
"""

import pytest
from src.mlops import (
    ModelRegistry,
    DeploymentManager,
    DriftAndMetricsMonitor,
    ExperimentTracker,
    DatasetRegistry,
    AsyncJobWorker,
)


def test_model_registry_lifecycle_and_governance():
    """Verify registry listing, model registration, and stage governance."""
    models = ModelRegistry.list_models()
    assert len(models) >= 3

    # Fetch specific model
    m_prod = ModelRegistry.get_model("mini_gpt_v1.1.0")
    assert m_prod is not None
    assert m_prod["stage"] == "PRODUCTION"

    # Register new model
    new_model = ModelRegistry.register_model(
        model_name="MiniGPT-New-Exp",
        version="2.0.0-alpha",
        parameters_m=120.0,
        base_model="mini_gpt_v1.1.0",
        metrics={"eval_loss": 1.25, "perplexity": 3.49}
    )
    assert new_model["stage"] == "DEVELOPMENT"
    assert new_model["model_id"] == "minigpt-new-exp_v2.0.0-alpha"

    # Governance check: high perplexity blocked from production
    bad_model = ModelRegistry.register_model(
        model_name="Bad-Perplexity-Model",
        version="0.0.1",
        parameters_m=50.0,
        base_model="scratch",
        metrics={"eval_loss": 5.0, "perplexity": 148.0}
    )
    blocked_res = ModelRegistry.transition_stage(bad_model["model_id"], "PRODUCTION")
    assert blocked_res["success"] is False
    assert "Yönetişim Engeli" in blocked_res["error"]

    # Valid transition to STAGING then PRODUCTION
    stg_res = ModelRegistry.transition_stage(new_model["model_id"], "STAGING")
    assert stg_res["success"] is True
    assert stg_res["new_stage"] == "STAGING"

    prod_res = ModelRegistry.transition_stage(new_model["model_id"], "PRODUCTION")
    assert prod_res["success"] is True
    assert prod_res["new_stage"] == "PRODUCTION"

    # Invalid stage transition
    inv_res = ModelRegistry.transition_stage(new_model["model_id"], "INVALID_STAGE")
    assert inv_res["success"] is False

    # Nonexistent model
    none_res = ModelRegistry.transition_stage("nonexistent_id", "STAGING")
    assert none_res["success"] is False


def test_canary_deployment_and_auto_rollback():
    """Verify Canary traffic splitting, healthy evaluation, and anomaly-triggered rollback."""
    status = DeploymentManager.get_deployment_status()
    assert "traffic_split" in status

    # Adjust traffic split
    split_res = DeploymentManager.update_traffic_split(20.0)
    assert split_res["traffic_split"]["canary_pct"] == 20.0
    assert split_res["traffic_split"]["stable_pct"] == 80.0

    # Invalid split percentage
    bad_split = DeploymentManager.update_traffic_split(150.0)
    assert "error" in bad_split

    # Simulate healthy evaluation
    healthy_eval = DeploymentManager.simulate_canary_evaluation(
        sample_requests=1000,
        inject_canary_anomaly=False
    )
    assert healthy_eval["system_health"] == "HEALTHY"
    assert healthy_eval["rollback_triggered"] is False
    assert healthy_eval["canary_evaluation"]["error_rate_pct"] < 1.0

    # Simulate anomalous canary -> automated rollback
    anomaly_eval = DeploymentManager.simulate_canary_evaluation(
        sample_requests=1000,
        inject_canary_anomaly=True
    )
    assert anomaly_eval["system_health"] == "ANOMALY_DETECTED"
    assert anomaly_eval["rollback_triggered"] is True
    assert "Canary hata oranı" in anomaly_eval["rollback_reason"]
    # Traffic must be rolled back to 100% stable
    assert anomaly_eval["current_traffic_split"]["canary_pct"] == 0.0
    assert anomaly_eval["current_traffic_split"]["stable_pct"] == 100.0

    # Promote to 100%
    prom_res = DeploymentManager.update_traffic_split(100.0)
    assert prom_res["status"] == "PROMOTED_TO_PRODUCTION"


def test_drift_monitoring_and_retraining_trigger():
    """Verify PSI calculation, drift classification, and retraining trigger."""
    # 1. No drift scenario
    no_drift = DriftAndMetricsMonitor.analyze_drift("no_drift")
    assert no_drift["drift_severity"] == "STABLE"
    assert no_drift["population_stability_index_psi"] < 0.10
    assert no_drift["trigger_retraining"] is False

    # 2. Moderate drift
    mod_drift = DriftAndMetricsMonitor.analyze_drift("moderate_drift")
    assert mod_drift["drift_severity"] == "MODERATE_DRIFT"
    assert 0.10 <= mod_drift["population_stability_index_psi"] < 0.25
    assert mod_drift["trigger_retraining"] is False

    # 3. Severe drift scenario
    sev_drift = DriftAndMetricsMonitor.analyze_drift("severe_drift")
    assert sev_drift["drift_severity"] == "SEVERE_DRIFT"
    assert sev_drift["population_stability_index_psi"] >= 0.25
    assert sev_drift["trigger_retraining"] is True
    assert sev_drift["automated_retraining_job"] is not None
    assert sev_drift["automated_retraining_job"]["status"] == "QUEUED"


def test_experiment_tracker_and_reproducibility():
    """Verify experiment tracking, reproducibility manifests, and comparison (Bölüm 43, 44)."""
    exps = ExperimentTracker.list_experiments()
    assert len(exps) >= 2

    # Get single experiment
    e1 = ExperimentTracker.get_experiment("EXP-2026-0041")
    assert e1 is not None
    assert e1["reproducibility"]["random_seed"] == 42
    assert "dataset_hash" in e1["reproducibility"]
    assert len(e1["metrics_history"]) == 5

    # Create new experiment
    new_exp = ExperimentTracker.create_experiment(
        name="MiniGPT-Exp-Test",
        parameters={"learning_rate": 0.0002, "batch_size": 16},
        seed=100
    )
    assert "EXP-2026-" in new_exp["experiment_id"]
    assert new_exp["reproducibility"]["random_seed"] == 100

    # Compare two experiments
    comp = ExperimentTracker.compare_experiments("EXP-2026-0041", "EXP-2026-0042")
    assert "comparison_summary" in comp
    assert comp["comparison_summary"]["delta_perplexity"] < 0  # 4.14 < 5.93
    assert comp["comparison_summary"]["relative_improvement_pct"] > 0
    assert comp["comparison_summary"]["winner"] == "EXP-2026-0042"

    # Nonexistent comparison
    bad_comp = ExperimentTracker.compare_experiments("EXP-2026-0041", "NONEXISTENT")
    assert "error" in bad_comp


def test_dataset_registry_governance():
    """Verify SemVer dataset registry, checksums, and governance tags (Bölüm 46, 47, 49)."""
    datasets = DatasetRegistry.list_datasets()
    assert len(datasets) >= 3

    d1 = DatasetRegistry.get_dataset("dataset-v1.0.0")
    assert d1 is not None
    assert d1["version"] == "1.0.0"
    assert d1["privacy_scope"] == "PUBLIC"
    assert d1["training_allowed"] is True
    assert d1["pii_redacted"] is True
    assert "sha256:" in d1["sha256"]


def test_async_job_worker():
    """Verify Job/Worker task listing and queue submission (Bölüm 50.1)."""
    jobs = AsyncJobWorker.list_jobs()
    assert len(jobs) >= 3

    # Submit new background job
    new_job = AsyncJobWorker.submit_job(
        job_type="DATASET_EXPORT",
        name="Parquet Veri Dışa Aktarımı"
    )
    assert new_job["status"] == "PENDING"
    assert new_job["progress_pct"] == 0
    assert "job_dataset_export_" in new_job["job_id"]
