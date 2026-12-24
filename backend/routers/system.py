"""System, health, Guided Journey, Workspace overview, and background Job endpoints."""

import json
import logging
import platform
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.core.config import settings
from backend.core.db import lab_db
from backend.core.jobs import job_manager

logger = logging.getLogger(__name__)
router = APIRouter(tags=["system"])

@router.get("/")
def root() -> Dict[str, Any]:
    """API ana karşılama endpoint'i."""
    return {
        "message": "Local AI Research Lab API",
        "version": settings.app_version,
        "status": "active",
        "platform": "AI Systems Research & Learning Platform",
        "architect_and_developer": settings.author,
        "location": settings.location,
        "year": settings.year,
        "docs": "/docs"
    }


@router.get("/health")
def health_check() -> Dict[str, str]:
    """Sağlık kontrolü endpoint'i."""
    return {
        "status": "healthy",
        "service": "Local AI Research Lab API",
        "environment": "local-first"
    }


@router.get("/api/v1/info")
def system_info() -> Dict[str, Any]:
    """Sistem, donanım ve compute durum bilgisi."""
    info: Dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "os": platform.system(),
        "arch": platform.machine(),
        "pytorch_installed": False,
        "device": "cpu",
        "cuda_available": False,
        "mps_available": False,
    }

    try:
        import torch
        info["pytorch_installed"] = True
        info["pytorch_version"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        
        # Apple Silicon MPS kontrolü
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            info["mps_available"] = True
            info["device"] = "mps (Apple Silicon Metal)"
        elif torch.cuda.is_available():
            info["device"] = "cuda"
            info["cuda_version"] = torch.version.cuda
            info["gpu_count"] = torch.cuda.device_count()
            info["gpu_name"] = torch.cuda.get_device_name(0)
        else:
            info["device"] = "cpu"
    except ImportError:
        info["pytorch_version"] = "Yükleniyor / Kurulu değil"

    return info


# -------------------------------------------------------------
# 1. GUIDED JOURNEY ENDPOINT
# -------------------------------------------------------------
@router.get("/api/v1/journey")
def get_journey_stages() -> Dict[str, Any]:
    """Uygulama Planı v1.2'ye uygun aşamalı öğrenme yol haritası."""
    stages = [
        {
            "id": 1,
            "title": "Aşama 1: Ham Veri & Ingestion",
            "category": "Data",
            "summary": "TXT, PDF, DOCX, CSV formatlarının sisteme alınması ve manifest oluşturulması.",
            "formula": r"\text{SHA-256}(D) \to \text{Manifest ID}",
            "hardware": "Disk I/O, RAM streaming, Parser overhead",
            "code_module": "src.ingestion",
            "key_concepts": ["Raw Ingestion", "SHA-256 Hash", "Parser Metadata", "Data Lineage"],
            "difficulty": "Başlangıç"
        },
        {
            "id": 2,
            "title": "Aşama 2: Veri Formatları & Canonical Dataset",
            "category": "Data",
            "summary": "Ham verinin normalize edilmesi, temizleme, deduplication ve immutable versiyonlama.",
            "formula": r"D_{\text{raw}} \xrightarrow{\text{Clean \& Dedup}} D_{\text{canonical}} \xrightarrow{\text{Compile}} D_{\text{model}}",
            "hardware": "Parquet columnar storage, Arrow Zero-Copy memory",
            "code_module": "src.dataset & src.normalization",
            "key_concepts": ["MinHash LSH", "Parquet/JSONL", "PII Redaction", "Compiler Abstraction"],
            "difficulty": "Başlangıç"
        },
        {
            "id": 3,
            "title": "Aşama 3: Tokenizer & Vocab İnşası",
            "category": "NLP Foundations",
            "summary": "Metnin karakter, kelime ve BPE (Byte Pair Encoding) ile tamsayı token ID'lerine dönüştürülmesi.",
            "formula": r"\text{Tokens} = \text{Tokenizer}(T) \in \mathbb{Z}^{L}, \quad |V| = \text{Vocab Size}",
            "hardware": "CPU Regex cache, Vocab lookup table",
            "code_module": "src.tokenizer",
            "key_concepts": ["BPE Subword", "WordPiece", "Vocab Alignment", "Special Tokens"],
            "difficulty": "Orta"
        },
        {
            "id": 4,
            "title": "Aşama 4: Tensor & Compute Temelleri",
            "category": "Linear Algebra & Systems",
            "summary": "Boyutlar (Batch, Sequence, Dim), Matris çarpımı (GEMM), Stride ve Memory Layout.",
            "formula": r"Y = X W^T + b, \quad X \in \mathbb{R}^{B \times L \times D}",
            "hardware": "SRAM, Cache L1/L2/L3, HBM / DRAM Memory Bandwidth",
            "code_module": "src.tensor",
            "key_concepts": ["Row-major vs Col-major", "GEMM", "Broadcasting", "FLOPs / Byte"],
            "difficulty": "Orta"
        },
        {
            "id": 5,
            "title": "Aşama 5: Neural Network & Backpropagation",
            "category": "Deep Learning Core",
            "summary": "İleri geçiş, kayıp fonksiyonu (Cross-Entropy), Gradyan inişi ve Otomatik Türevleme.",
            "formula": r"W \leftarrow W - \eta \cdot \frac{\partial \mathcal{L}}{\partial W}, \quad \mathcal{L} = -\sum y_i \log \hat{y}_i",
            "hardware": "Compute bound vs Memory bound, Gradient Buffer",
            "code_module": "src.model & src.training",
            "key_concepts": ["Autograd", "AdamW", "Activation Functions (GELU/Swish)", "Loss Landscape"],
            "difficulty": "Orta"
        },
        {
            "id": 6,
            "title": "Aşama 6: Embedding & Pozisyon Kodlaması",
            "category": "Transformer Block",
            "summary": "Token ID'lerinden sürekli vektör uzayına geçiş ve sıralama bilgisinin eklenmesi.",
            "formula": r"E = \text{Embedding}(X) + \text{PosEncoding}, \quad \text{RoPE / Sinusoidal}",
            "hardware": "Embedding Table Lookup, Memory Bandwidth Heavy",
            "code_module": "src.embeddings",
            "key_concepts": ["Learned Positional", "RoPE (Rotary)", "Vector Distance", "Cosine Similarity"],
            "difficulty": "İleri"
        },
        {
            "id": 7,
            "title": "Aşama 7: Scaled Dot-Product & Multi-Head Attention",
            "category": "Transformer Block",
            "summary": "Kelimeler arası anlamsal dikkat ağırlıklarının $Q, K, V$ matrisleri ile hesaplanması.",
            "formula": r"\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V",
            "hardware": "O(N^2) Bellek karmaşıklığı, FlashAttention tiled SRAM I/O",
            "code_module": "src.attention",
            "key_concepts": ["Query-Key-Value", "Causal Masking", "MHA / MQA / GQA", "Softmax Scaling"],
            "difficulty": "İleri"
        },
        {
            "id": 8,
            "title": "Aşama 8: Transformer Blokları & Mini-GPT",
            "category": "Model Architecture",
            "summary": "Residual bağlantılar, RMSNorm/LayerNorm, Feed-Forward Network ve Causal Decoder mimarisi.",
            "formula": r"x^{(l+1)} = x^{(l)} + \text{MHA}(\text{LN}(x^{(l)})) + \text{FFN}(\text{LN}(\dots))",
            "hardware": "KV Cache, Activation Recomputation, Parameter Footprint",
            "code_module": "src.transformer & src.model",
            "key_concepts": ["Pre-LayerNorm", "Residual Stream", "MLP Expansion", "Weight Tying"],
            "difficulty": "İleri"
        },
        {
            "id": 9,
            "title": "Aşama 9: Pretraining & Loss Optimization",
            "category": "Training",
            "summary": "Next-token prediction hedefi, öğrenme oranı takvimi (Warmup + Cosine Decay), Checkpoint.",
            "formula": r"\mathcal{L}_{\text{NTP}} = - \frac{1}{N} \sum_{t=1}^N \log P(x_t \mid x_{<t}; \theta)",
            "hardware": "Mixed Precision (bfloat16/float16), Gradient Accumulation",
            "code_module": "src.training",
            "key_concepts": ["Perplexity", "Gradient Clipping", "Warmup Cosine Decay", "Checkpointing"],
            "difficulty": "Uzman"
        },
        {
            "id": 10,
            "title": "Aşama 10: Model Değerlendirme & Benchmark",
            "category": "Evaluation",
            "summary": "Perplexity, BLEU, ROUGE ve Cross-Entropy metrikleri ile model kalitesi doğrulama.",
            "formula": r"\text{PPL} = \exp\left(-\frac{1}{N} \sum_{i=1}^N \log P(w_i \mid w_{<i})\right)",
            "hardware": "GPU Evaluation Forward Pass, Memory-efficient scoring",
            "code_module": "src.evaluation",
            "key_concepts": ["Perplexity", "BLEU-4", "ROUGE-L", "Evaluation Benchmark"],
            "difficulty": "Orta"
        },
        {
            "id": 11,
            "title": "Aşama 11: Retrieval-Augmented Generation (RAG)",
            "category": "RAG Systems",
            "summary": "Belge parçalama, gömme (embedding), vektör benzerliği ve bağlam penceresi sentezi.",
            "formula": r"\text{sim}(q, d) = \frac{q \cdot d}{\|q\| \|d\|}, \quad P(y \mid x, \text{TopK}(D))",
            "hardware": "Vector Index Memory (HNSW/IVF-PQ), Cosine GEMV",
            "code_module": "src.rag",
            "key_concepts": ["Semantic Chunking", "Dense Embeddings", "HNSW Index", "Context Synthesis"],
            "difficulty": "Orta"
        },
        {
            "id": 12,
            "title": "Aşama 12: Fine-Tuning & Adaptasyon (LoRA/QLoRA)",
            "category": "Adaptation",
            "summary": "Düşük dereceli adaptasyon (LoRA: W + BA), NF4 kuantizasyon ve SFT talimat eğitimi.",
            "formula": r"W_{\text{eff}} = W_0 + \frac{\alpha}{r} B A, \quad B \in \mathbb{R}^{d \times r}, A \in \mathbb{R}^{r \times k}",
            "hardware": "VRAM tasarrufu (%80+), Dondurulmuş temel ağırlıklar",
            "code_module": "src.finetuning",
            "key_concepts": ["LoRA Rank", "Alpha Scaling", "NF4 Double Quantization", "SFT Instruction"],
            "difficulty": "İleri"
        },
        {
            "id": 13,
            "title": "Aşama 13: Çok Modlu Modeller (Multimodal / VLM)",
            "category": "Multimodal AI",
            "summary": "Görüntü yamalama (Patchify), Vision Transformer ve Multimodal Projeksiyon katmanı.",
            "formula": r"Z_{\text{vis}} = \text{MLP}(\text{VisionEncoder}(\text{Patchify}(I))) \in \mathbb{R}^{N_p \times D_{\text{text}}}",
            "hardware": "Vision ViT compute, Cross-attention KV footprint",
            "code_module": "src.multimodal",
            "key_concepts": ["Patch Projection", "ViT Architecture", "Multimodal Connector", "VQA"],
            "difficulty": "İleri"
        },
        {
            "id": 14,
            "title": "Aşama 14: Model Boyutlandırma & Dağıtık Temeller",
            "category": "Distributed Systems",
            "summary": "Megatron-LM bellek formülleri, Chinchilla ölçekleme yasası (C = 6ND) ve paralellik.",
            "formula": r"C \approx 6 N D, \quad D_{\text{optimal}} \approx 20 N",
            "hardware": "NVLink vs InfiniBand, FLOPs Roofline modeli",
            "code_module": "src.distributed",
            "key_concepts": ["Chinchilla Scaling", "Megatron Memory Formula", "DDP vs FSDP", "Comm Overhead"],
            "difficulty": "Uzman"
        },
        {
            "id": 15,
            "title": "Aşama 15: Mimari Atlası (Architecture Atlas)",
            "category": "Model Architectures",
            "summary": "Transformer ötesi: SSM (Mamba), Mixture-of-Experts (MoE), Vision Transformer ve RNN/LSTM.",
            "formula": r"h_t = \bar{A} h_{t-1} + \bar{B} x_t, \quad y_t = \bar{C} h_t + \bar{D} x_t",
            "hardware": "Linear state memory, MoE routing all-to-all communication",
            "code_module": "src.atlas",
            "key_concepts": ["State Space Models (SSM)", "Mamba Selective Scan", "Sparse MoE Routing", "Linear Attention"],
            "difficulty": "Uzman"
        },
        {
            "id": 16,
            "title": "Aşama 16: Post-Training Lab",
            "category": "Alignment & Optimization",
            "summary": "Continued Pre-training, ChatML maskeleme, Direct Preference Optimization (DPO) ve model sıkıştırma.",
            "formula": r"\mathcal{L}_{\text{DPO}} = -\log \sigma \left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)",
            "hardware": "Reference model VRAM caching, Pairwise gradient compute",
            "code_module": "src.post_training",
            "key_concepts": ["Continued Pre-training", "ChatML SFT Masking", "DPO Alignment", "Pruning & Distillation"],
            "difficulty": "Uzman"
        },
        {
            "id": 17,
            "title": "Aşama 17: Inference & Serving Lab",
            "category": "Inference & Systems",
            "summary": "Prefill vs Decode fazları, KV Cache bütçesi, Greed/Top-P/Top-K/Min-P örnekleme ve Continuous Batching.",
            "formula": r"\text{KV Cache Size} = 2 \times B \times L \times n_{\text{layers}} \times n_{\text{heads}} \times d_{\text{head}} \times \text{bytes}",
            "hardware": "Memory-bound Decode phase, TTFT vs ITL gecikme optimizasyonu",
            "code_module": "src.inference & src.serving",
            "key_concepts": ["Prefill vs Decode", "PagedAttention", "Sampling Strategies", "Continuous Batching"],
            "difficulty": "Uzman"
        },
        {
            "id": 18,
            "title": "Aşama 18: Systems & Simulation Lab",
            "category": "Hardware & Systems",
            "summary": "Uçtan uca Disk -> RAM -> PCIe/NVLink -> VRAM veri yolu, FlashAttention SRAM tiling ve Kuantizasyon SQNR.",
            "formula": r"\text{SRAM Tiling}: O(N) \text{ Memory} \text{ vs } O(N^2) \text{ Standard MHA}",
            "hardware": "Pinned Memory DMA, Async CUDA Streams, HBM Bandwidth",
            "code_module": "src.systems & src.simulators",
            "key_concepts": ["DMA Transfers", "FlashAttention Tiling", "FP8/INT4 Quantization", "VRAM Breakdown"],
            "difficulty": "Uzman"
        },
        {
            "id": 19,
            "title": "Aşama 19: Distributed AI Lab",
            "category": "High Performance Computing",
            "summary": "Context Parallelism (Ring Attention / DeepSpeed Ulysses), MoE Expert Parallelism ve 4D Paralel Mesh.",
            "formula": r"\text{World Size} = DP \times TP \times PP \times CP",
            "hardware": "Hierarchical Interconnect (NVLink intra-node vs InfiniBand inter-node)",
            "code_module": "src.distributed.advanced_parallel",
            "key_concepts": ["Context Parallelism", "MoE All-to-All Dispatch", "4D Parallel Mesh", "Strategy Advisor"],
            "difficulty": "Uzman"
        },
        {
            "id": 20,
            "title": "Aşama 20: AI Applications Lab",
            "category": "Applied AI & Agents",
            "summary": "Gramer kısıtlı JSON çıktısı (Constrained Decoding), Şema onarımı, Paralel Araç Çağrısı, Çok adımlı DAG ve ReAct.",
            "formula": r"\text{CFG Logit Masking}: \text{logits}[t \notin \mathcal{V}_{\text{valid}}] = -\infty",
            "hardware": "Logit masking latency, Tool sandbox execution",
            "code_module": "src.applications",
            "key_concepts": ["Constrained CFG Decoding", "Function Calling", "DAG Workflow Orchestrator", "ReAct / Reflection"],
            "difficulty": "İleri"
        },
        {
            "id": 21,
            "title": "Aşama 21: Production MLOps & AI Security",
            "category": "Operations & Security",
            "summary": "Model Registry & Yönetişim, Canary/Blue-Green ve Otomatik Rollback, PSI Veri Kayması, Prompt Injection ve DP-SGD.",
            "formula": r"\text{PSI} = \sum (T_i - B_i) \cdot \ln\left(\frac{T_i}{B_i}\right), \quad \text{DP-SGD } (\epsilon, \delta)",
            "hardware": "Canary traffic routing, Differential Privacy noise injection, Sandbox isolation",
            "code_module": "src.mlops & src.security",
            "key_concepts": ["Model Registry", "Canary Deployment", "PSI Drift Monitoring", "Prompt Injection Defense", "Tool Guardrails"],
            "difficulty": "Uzman"
        }
    ]
    return {
        "status": "success",
        "total_stages": len(stages),
        "stages": stages
    }



# -------------------------------------------------------------
# 3. WORKSPACE ENDPOINT
# -------------------------------------------------------------
@router.get("/api/v1/workspace/overview")
def get_workspace_overview() -> Dict[str, Any]:
    """Workspace hedefleri, mevcut dataset ve model durumları."""
    return {
        "execution_targets": [
            {
                "id": "target-local-cpu",
                "name": "Local CPU",
                "type": "Local",
                "status": "ready",
                "current": True,
                "cores": 8,
                "memory": "16 GB Unified"
            },
            {
                "id": "target-apple-mps",
                "name": "Apple Silicon Metal (MPS)",
                "type": "Local GPU Acceleration",
                "status": "ready",
                "current": False,
                "driver": "Metal Performance Shaders"
            },
            {
                "id": "target-remote-cuda",
                "name": "Remote GPU (SSH / Cloud VM)",
                "type": "Remote",
                "status": "configurable",
                "current": False,
                "host": "remote-ai-node.internal"
            },
            {
                "id": "target-cluster",
                "name": "Cluster (Slurm / Kubernetes)",
                "type": "Distributed",
                "status": "offline",
                "current": False,
                "nodes": 4
            }
        ],
        "datasets": [
            {
                "id": "ds-01",
                "name": "AI Research Papers Corpus",
                "format": "Parquet",
                "samples": 12450,
                "size_mb": 42.8,
                "lineage": "raw/pdf -> normalized -> canonical",
                "status": "canonical"
            },
            {
                "id": "ds-02",
                "name": "Mini-GPT Pretraining Corpus",
                "format": "JSONL",
                "samples": 85000,
                "size_mb": 115.2,
                "lineage": "wikipedia_tr -> cleaned -> tokenized",
                "status": "compiled"
            }
        ],
        "models": [
            {
                "id": "model-mini-gpt",
                "name": "Mini-GPT v0.1",
                "architecture": "Causal Decoder Transformer",
                "params": "12.4M",
                "context": 512,
                "layers": 6,
                "heads": 8,
                "status": "Ready for Training"
            }
        ]
    }




# -------------------------------------------------------------
# BACKGROUND JOB STATUS ENDPOINTS
# -------------------------------------------------------------
@router.get("/api/v1/jobs")
def list_background_jobs(limit: int = 50) -> Dict[str, Any]:
    """Arka planda çalışan veya tamamlanan görevleri listeler."""
    jobs = job_manager.list_jobs(limit=limit)
    return {"total": len(jobs), "jobs": jobs}


@router.get("/api/v1/jobs/{job_id}")
def get_background_job(job_id: str) -> Dict[str, Any]:
    """Belirli bir arka plan görevinin durumunu ve sonucunu döner."""
    job = job_manager.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Görev bulunamadı.")
    return job


# -------------------------------------------------------------
# OPT-IN SQLITE PERSISTENCE (RAG / MLOPS SNAPSHOTS)
# -------------------------------------------------------------
_persistence_enabled: bool = settings.persist_lab_state


class PersistenceConfigRequest(BaseModel):
    enabled: bool = Field(..., description="RAG/MLOps durumlarının SQLite'a kalıcı yazılmasını açar/kapatır.")


class SnapshotSaveRequest(BaseModel):
    namespace: Literal["rag", "mlops", "experiments"] = Field(default="experiments")
    key: str = Field(..., min_length=1, max_length=120)
    payload: Dict[str, Any] = Field(default_factory=dict)


@router.get("/api/v1/system/persistence")
def get_persistence_status() -> Dict[str, Any]:
    """Seçimli SQLite kalıcılık durumunu döner."""
    return {
        "enabled": _persistence_enabled,
        "db_path": settings.db_path,
        "env_var": "PERSIST_LAB_STATE",
    }


@router.post("/api/v1/system/persistence")
def set_persistence_status(req: PersistenceConfigRequest) -> Dict[str, Any]:
    """RAG/MLOps kalıcılığını çalışma zamanında açar veya kapatır."""
    global _persistence_enabled
    _persistence_enabled = req.enabled
    return {"enabled": _persistence_enabled, "db_path": settings.db_path}


@router.post("/api/v1/system/snapshots")
def save_lab_snapshot(req: SnapshotSaveRequest) -> Dict[str, Any]:
    """Kalıcılık açıksa RAG/MLOps/Deney durumunu SQLite'a kaydeder."""
    if not _persistence_enabled:
        return {
            "saved": False,
            "reason": "PERSIST_LAB_STATE kapalı. Etkinleştirmek için /api/v1/system/persistence kullanın.",
        }
    lab_db.set_kv(req.namespace, req.key, req.payload)
    return {"saved": True, "namespace": req.namespace, "key": req.key}


@router.get("/api/v1/system/snapshots/{namespace}/{key}")
def load_lab_snapshot(namespace: str, key: str) -> Dict[str, Any]:
    """SQLite'ta kayıtlı bir lab anlık görüntüsünü yükler."""
    data = lab_db.get_kv(namespace, key)
    if data is None:
        raise HTTPException(status_code=404, detail="Kayıtlı snapshot bulunamadı.")
    return {"namespace": namespace, "key": key, "payload": data}


# -------------------------------------------------------------
# EXPERIMENT & RESEARCH REPORT EXPORT ENDPOINT
# -------------------------------------------------------------
class ReportExportRequest(BaseModel):
    title: str = Field(default="Local AI Research Lab Deney Raporu", min_length=1, max_length=200)
    category: str = Field(default="general", description="training | evaluation | security | rag | systems")
    summary: str = Field(default="")
    metrics: Dict[str, Any] = Field(default_factory=dict)
    details: Dict[str, Any] = Field(default_factory=dict)
    format: Literal["markdown", "json"] = Field(default="markdown")


@router.post("/api/v1/export/report")
def export_research_report(req: ReportExportRequest) -> Dict[str, Any]:
    """Deney, değerlendirme veya güvenlik çıktılarını Markdown veya JSON rapor olarak dışa aktarır."""
    timestamp = datetime.now(timezone.utc).isoformat()
    safe_slug = "".join(c if c.isalnum() or c in "-_" else "_" for c in req.title.lower())[:60].strip("_") or "report"

    if req.format == "json":
        payload = {
            "title": req.title,
            "category": req.category,
            "generated_at": timestamp,
            "platform": f"{settings.app_title} v{settings.app_version}",
            "summary": req.summary,
            "metrics": req.metrics,
            "details": req.details,
        }
        return {
            "format": "json",
            "filename": f"{safe_slug}.json",
            "content": json.dumps(payload, indent=2, ensure_ascii=False, default=str),
            "data": payload,
        }

    md_lines = [
        f"# {req.title}",
        "",
        f"- **Kategori:** `{req.category}`",
        f"- **Tarih (UTC):** `{timestamp}`",
        f"- **Platform:** {settings.app_title} v{settings.app_version}",
        "",
    ]
    if req.summary:
        md_lines.extend(["## Özet", "", req.summary, ""])
    if req.metrics:
        md_lines.extend(["## Metrikler", "", "| Metrik | Değer |", "| --- | --- |"])
        for k, v in req.metrics.items():
            md_lines.append(f"| `{k}` | `{v}` |")
        md_lines.append("")
    if req.details:
        md_lines.extend(
            [
                "## Teknik Ayrıntılar",
                "",
                "```json",
                json.dumps(req.details, indent=2, ensure_ascii=False, default=str),
                "```",
                "",
            ]
        )

    return {
        "format": "markdown",
        "filename": f"{safe_slug}.md",
        "content": "\n".join(md_lines),
    }
