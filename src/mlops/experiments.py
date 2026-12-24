"""Local AI Research Lab - Experiment Tracker, Reproducibility & Job Engine
Faz 20: Production / MLOps (Bölüm 43, 44, 46, 50)
- Experiment Tracking & Reproducibility Manifest (Seed, Python, PyTorch, Device, Dataset Hash)
- Dataset Registry with SemVer versioning & data governance
- Asynchronous Job/Worker execution simulator
"""

from typing import Dict, Any, List, Optional
from datetime import datetime
import hashlib
import platform
import uuid


class ExperimentTracker:
    """Manages ML experiments, tracking, metrics history, and reproducibility manifests."""

    _experiments: Dict[str, Dict[str, Any]] = {
        "EXP-2026-0041": {
            "experiment_id": "EXP-2026-0041",
            "name": "MiniGPT-Pretrain-Baseline",
            "created_at": "2026-10-01T08:00:00Z",
            "status": "COMPLETED",
            "reproducibility": {
                "random_seed": 42,
                "python_version": platform.python_version(),
                "pytorch_version": "2.4.0",
                "device": "NVIDIA A100-SXM4-80GB",
                "dataset_hash": "sha256:7f83b1657ff1fc53b92dc18148a1d65dfc2d4b1fa3d677284addd200126d9069",
                "config_hash": "sha256:9a8f3b2c1d0e4f5a6b7c8d9e0f1a2b3c4d5e6f7a8b9c0d1e2f3a4b5c6d7e8f9a",
                "git_commit": "c8a1f49"
            },
            "parameters": {
                "model_architecture": "Mini-GPT (Pre-LN)",
                "d_model": 512,
                "n_layers": 8,
                "n_heads": 8,
                "batch_size": 32,
                "learning_rate": 0.0003,
                "optimizer": "AdamW (betas=[0.9, 0.95], wd=0.1)",
                "precision": "bfloat16"
            },
            "metrics_history": [
                {"step": 0, "train_loss": 8.42, "eval_loss": 8.39, "perplexity": 4402.0, "lr": 0.00001},
                {"step": 500, "train_loss": 4.12, "eval_loss": 4.25, "perplexity": 70.1, "lr": 0.00030},
                {"step": 1000, "train_loss": 2.85, "eval_loss": 2.94, "perplexity": 18.9, "lr": 0.00028},
                {"step": 2000, "train_loss": 2.10, "eval_loss": 2.22, "perplexity": 9.2, "lr": 0.00015},
                {"step": 3000, "train_loss": 1.74, "eval_loss": 1.78, "perplexity": 5.93, "lr": 0.00003}
            ],
            "final_metrics": {
                "train_loss": 1.74,
                "eval_loss": 1.78,
                "perplexity": 5.93,
                "total_duration_sec": 3420,
                "tokens_per_sec": 1480
            },
            "tags": ["baseline", "pretrain", "production_candidate"]
        },
        "EXP-2026-0042": {
            "experiment_id": "EXP-2026-0042",
            "name": "MiniGPT-LoRA-Adaptation",
            "created_at": "2026-10-12T14:30:00Z",
            "status": "COMPLETED",
            "reproducibility": {
                "random_seed": 1337,
                "python_version": platform.python_version(),
                "pytorch_version": "2.4.0",
                "device": "NVIDIA RTX 4090 (24GB)",
                "dataset_hash": "sha256:c2b1897b2d0755f1be6b8e888e2287c71d6d84f475f3a0937a3d344ff9d02008",
                "config_hash": "sha256:1a2b3c4d5e6f7a8b9c0d1e2f3a4b5c6d7e8f9a0b1c2d3e4f5a6b7c8d9e0f1a2b",
                "git_commit": "e3f2b10"
            },
            "parameters": {
                "base_model": "EXP-2026-0041",
                "lora_rank": 8,
                "lora_alpha": 16.0,
                "target_modules": ["q_proj", "v_proj"],
                "batch_size": 16,
                "learning_rate": 0.0002,
                "optimizer": "AdamW 8-bit",
                "precision": "bfloat16"
            },
            "metrics_history": [
                {"step": 0, "train_loss": 1.78, "eval_loss": 1.78, "perplexity": 5.93, "lr": 0.00002},
                {"step": 200, "train_loss": 1.55, "eval_loss": 1.58, "perplexity": 4.85, "lr": 0.00020},
                {"step": 500, "train_loss": 1.41, "eval_loss": 1.45, "perplexity": 4.26, "lr": 0.00010},
                {"step": 800, "train_loss": 1.36, "eval_loss": 1.42, "perplexity": 4.14, "lr": 0.00001}
            ],
            "final_metrics": {
                "train_loss": 1.36,
                "eval_loss": 1.42,
                "perplexity": 4.14,
                "total_duration_sec": 840,
                "tokens_per_sec": 1510
            },
            "tags": ["lora", "sft", "instruction"]
        }
    }

    @classmethod
    def list_experiments(cls) -> List[Dict[str, Any]]:
        return list(cls._experiments.values())

    @classmethod
    def get_experiment(cls, exp_id: str) -> Optional[Dict[str, Any]]:
        return cls._experiments.get(exp_id)

    @classmethod
    def create_experiment(
        cls,
        name: str,
        parameters: Dict[str, Any],
        seed: int = 42,
        device: str = "MPS / CUDA Auto",
        tags: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """Creates and logs a new reproducible experiment."""
        exp_num = len(cls._experiments) + 43
        exp_id = f"EXP-2026-00{exp_num}"
        config_hash = hashlib.sha256(f"{exp_id}-{parameters}".encode()).hexdigest()

        entry = {
            "experiment_id": exp_id,
            "name": name,
            "created_at": datetime.utcnow().isoformat() + "Z",
            "status": "RUNNING",
            "reproducibility": {
                "random_seed": seed,
                "python_version": platform.python_version(),
                "pytorch_version": "2.4.0",
                "device": device,
                "dataset_hash": f"sha256:{config_hash[:32]}",
                "config_hash": f"sha256:{config_hash[32:]}",
                "git_commit": "HEAD-local"
            },
            "parameters": parameters,
            "metrics_history": [
                {"step": 0, "train_loss": 7.50, "eval_loss": 7.60, "perplexity": 1998.0, "lr": 0.00001},
                {"step": 100, "train_loss": 3.80, "eval_loss": 3.90, "perplexity": 49.4, "lr": parameters.get("learning_rate", 0.0002)},
                {"step": 200, "train_loss": 2.20, "eval_loss": 2.35, "perplexity": 10.5, "lr": 0.00010}
            ],
            "final_metrics": {
                "train_loss": 2.20,
                "eval_loss": 2.35,
                "perplexity": 10.5,
                "total_duration_sec": 300,
                "tokens_per_sec": 1350
            },
            "tags": tags or ["custom_run"]
        }
        cls._experiments[exp_id] = entry
        return entry

    @classmethod
    def compare_experiments(
        cls,
        exp_id_a: str,
        exp_id_b: str
    ) -> Dict[str, Any]:
        """Compares two experiments side-by-side with parameter and metric deltas."""
        exp_a = cls._experiments.get(exp_id_a)
        exp_b = cls._experiments.get(exp_id_b)
        if not exp_a or not exp_b:
            return {"error": "Karşılaştırılacak deneylerden biri veya ikisi bulunamadı."}

        ppl_a = exp_a["final_metrics"]["perplexity"]
        ppl_b = exp_b["final_metrics"]["perplexity"]
        delta_ppl = round(ppl_b - ppl_a, 2)
        pct_improvement = round(((ppl_a - ppl_b) / ppl_a) * 100.0, 1)

        return {
            "experiment_a": {
                "id": exp_a["experiment_id"],
                "name": exp_a["name"],
                "perplexity": ppl_a,
                "eval_loss": exp_a["final_metrics"]["eval_loss"],
                "device": exp_a["reproducibility"]["device"],
                "seed": exp_a["reproducibility"]["random_seed"]
            },
            "experiment_b": {
                "id": exp_b["experiment_id"],
                "name": exp_b["name"],
                "perplexity": ppl_b,
                "eval_loss": exp_b["final_metrics"]["eval_loss"],
                "device": exp_b["reproducibility"]["device"],
                "seed": exp_b["reproducibility"]["random_seed"]
            },
            "comparison_summary": {
                "delta_perplexity": delta_ppl,
                "relative_improvement_pct": pct_improvement,
                "winner": exp_b["experiment_id"] if ppl_b < ppl_a else exp_a["experiment_id"],
                "pedagogical_insight": (
                    f"{exp_b['name']} deneyi, {exp_a['name']} deneyine kıyasla Perplexity değerini %{pct_improvement} iyileştirmiştir."
                    if pct_improvement > 0 else
                    f"{exp_a['name']} deneyi daha düşük Perplexity ile üstündür."
                )
            }
        }


class DatasetRegistry:
    """Manages versioned SemVer datasets, checksums, and governance tags (Bölüm 46, 47, 49)."""

    _datasets: Dict[str, Dict[str, Any]] = {
        "dataset-v1.0.0": {
            "dataset_id": "dataset-v1.0.0",
            "name": "Turkish-AI-Foundations-Base",
            "version": "1.0.0",
            "created_at": "2026-09-10T12:00:00Z",
            "samples_count": 25000,
            "total_tokens_m": 12.5,
            "sha256": "sha256:7f83b1657ff1fc53b92dc18148a1d65dfc2d4b1fa3d677284addd200126d9069",
            "format": "Parquet (Snappy Compressed)",
            "privacy_scope": "PUBLIC",
            "license": "CC-BY-4.0",
            "training_allowed": True,
            "pii_redacted": True,
            "changelog": "İlk kararlı pre-training veri tabanı."
        },
        "dataset-v1.1.0": {
            "dataset_id": "dataset-v1.1.0",
            "name": "Turkish-AI-Foundations-Instruct",
            "version": "1.1.0",
            "created_at": "2026-10-02T16:00:00Z",
            "samples_count": 32000,
            "total_tokens_m": 16.2,
            "sha256": "sha256:c2b1897b2d0755f1be6b8e888e2287c71d6d84f475f3a0937a3d344ff9d02008",
            "format": "JSONL (ChatML Formatted)",
            "privacy_scope": "PUBLIC",
            "license": "Apache-2.0",
            "training_allowed": True,
            "pii_redacted": True,
            "changelog": "SFT talimat çiftleri ve çok turlu diyalog verisi eklendi."
        },
        "dataset-v2.0.0": {
            "dataset_id": "dataset-v2.0.0",
            "name": "Turkish-AI-Enterprise-DPO",
            "version": "2.0.0",
            "created_at": "2026-10-15T11:00:00Z",
            "samples_count": 45000,
            "total_tokens_m": 24.0,
            "sha256": "sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            "format": "Parquet + DPO Pair Schema",
            "privacy_scope": "INTERNAL",
            "license": "Proprietary / Lab Use Only",
            "training_allowed": True,
            "pii_redacted": True,
            "changelog": "İkili tercih çiftleri (chosen vs rejected) ve DPO hizalama şemasına geçiş."
        }
    }

    @classmethod
    def list_datasets(cls) -> List[Dict[str, Any]]:
        return list(cls._datasets.values())

    @classmethod
    def get_dataset(cls, dataset_id: str) -> Optional[Dict[str, Any]]:
        return cls._datasets.get(dataset_id)


class AsyncJobWorker:
    """Simulates background Job/Worker tasks (Bölüm 50.1)."""

    _jobs: List[Dict[str, Any]] = [
        {
            "job_id": "job_ingest_001",
            "job_type": "DATASET_INGESTION",
            "name": "PDF & TXT Toplu İçe Aktarım",
            "status": "COMPLETED",
            "progress_pct": 100,
            "created_at": "2026-10-16T18:00:00Z",
            "duration_sec": 14.2,
            "logs": ["12 dosya okundu", "SHA-256 doğrulandı", "Parquet çıktısı oluşturuldu"]
        },
        {
            "job_id": "job_tokenize_002",
            "job_type": "TOKENIZER_TRAIN",
            "name": "BPE Vocab İnşası (32K)",
            "status": "COMPLETED",
            "progress_pct": 100,
            "created_at": "2026-10-16T18:05:00Z",
            "duration_sec": 28.5,
            "logs": ["32000 merge kuralı hesaplandı", "Özel tokenlar hizalandı"]
        },
        {
            "job_id": "job_train_003",
            "job_type": "MODEL_TRAINING",
            "name": "MiniGPT 5000 Adım Eğitimi",
            "status": "RUNNING",
            "progress_pct": 68,
            "created_at": "2026-10-17T02:00:00Z",
            "duration_sec": 1240.0,
            "logs": ["Adım 3400/5000", "Eval Loss: 1.76", "Checkpoint kaydedildi"]
        }
    ]

    @classmethod
    def list_jobs(cls) -> List[Dict[str, Any]]:
        return cls._jobs

    @classmethod
    def submit_job(
        cls,
        job_type: str,
        name: str
    ) -> Dict[str, Any]:
        """Submits a new async job into the worker queue."""
        new_job = {
            "job_id": f"job_{job_type.lower()}_{uuid.uuid4().hex[:6]}",
            "job_type": job_type,
            "name": name,
            "status": "PENDING",
            "progress_pct": 0,
            "created_at": datetime.utcnow().isoformat() + "Z",
            "duration_sec": 0.0,
            "logs": ["Kuyruğa alındı (Worker bekleniyor)"]
        }
        cls._jobs.insert(0, new_job)
        return new_job
