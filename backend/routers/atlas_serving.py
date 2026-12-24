"""Architecture Atlas, Inference Engine, and Serving Lab endpoints."""

import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.atlas import (
    ATLAS_CATALOG,
    ArchitectureComparator,
    ArchitectureSimulator,
    ArchitectureSpec,
)
from src.inference import (
    INFERENCE_MODEL_PRESETS,
    KVCacheAnalyzer,
    ModelInferenceConfig,
    PrefillDecodeSimulator,
    SamplingConfig,
    SamplingSimulator,
)
from src.serving import (
    DEFAULT_BENCHMARK_REQUESTS,
    RUNTIME_CATALOG,
    BatchRequest,
    ContinuousBatchingSimulator,
    RuntimeSpec,
    ServingMetricsEngine,
)

logger = logging.getLogger(__name__)
router = APIRouter(tags=["atlas-serving"])

# ============================================================================
# FAZ 14: ARCHITECTURE ATLAS ENDPOINTS (BÖLÜM 100)
# ============================================================================

@router.get("/api/v1/atlas/catalog")
def get_atlas_catalog() -> List[Dict[str, Any]]:
    """Architecture Atlas'taki tüm 10 temel yapay zeka mimarisinin özet kataloğunu döndürür."""
    return ArchitectureComparator.get_all_summaries()


@router.get("/api/v1/atlas/architecture/{arch_id}")
def get_atlas_architecture_detail(arch_id: str) -> Dict[str, Any]:
    """Seçilen mimarinin tüm matematiksel, pedagojik ve kod detaylarını döndürür."""
    if arch_id not in ATLAS_CATALOG:
        raise HTTPException(status_code=404, detail=f"Architecture '{arch_id}' not found in Atlas.")
    spec = ATLAS_CATALOG[arch_id]
    return {
        "id": spec.id,
        "name": spec.name,
        "acronym": spec.acronym,
        "category": spec.category,
        "invention_year": spec.invention_year,
        "pioneers": spec.pioneers,
        "problem_statement": spec.problem_statement,
        "core_idea": spec.core_idea,
        "math_formulation": spec.math_formulation,
        "complexity_time": spec.complexity_time,
        "complexity_space": spec.complexity_space,
        "inductive_bias": spec.inductive_bias,
        "key_advantages": spec.key_advantages,
        "limitations": spec.limitations,
        "dominant_use_cases": spec.dominant_use_cases,
        "comparison_with_transformer": spec.comparison_with_transformer,
        "pytorch_snippet": spec.pytorch_snippet,
        "reference_papers": spec.reference_papers,
        "default_parameters": spec.default_parameters,
    }


class AtlasSimulateRequest(BaseModel):
    arch_id: str = Field(default="mlp")
    params: Dict[str, Any] = Field(default_factory=dict)


@router.post("/api/v1/atlas/simulate")
def simulate_atlas_architecture(req: AtlasSimulateRequest) -> Dict[str, Any]:
    """Seçilen mimari üzerinde parametrik matematiksel ileri geçiş simülasyonu çalıştırır."""
    aid = req.arch_id.lower()
    p = req.params

    if aid == "mlp":
        return ArchitectureSimulator.simulate_mlp(
            in_features=p.get("in_features", 128),
            hidden_features=p.get("hidden_features", 512),
            out_features=p.get("out_features", 64),
            batch_size=p.get("batch_size", 2),
            activation=p.get("activation", "gelu")
        )
    elif aid == "cnn":
        return ArchitectureSimulator.simulate_cnn(
            in_channels=p.get("in_channels", 3),
            out_channels=p.get("out_channels", 32),
            kernel_size=p.get("kernel_size", 3),
            stride=p.get("stride", 1),
            padding=p.get("padding", 1),
            img_size=p.get("img_size", 32),
            batch_size=p.get("batch_size", 2)
        )
    elif aid in ("rnn_lstm", "lstm", "rnn"):
        return ArchitectureSimulator.simulate_lstm(
            input_dim=p.get("input_dim", 64),
            hidden_dim=p.get("hidden_dim", 128),
            seq_len=p.get("seq_len", 16),
            batch_size=p.get("batch_size", 2)
        )
    elif aid == "vit":
        return ArchitectureSimulator.simulate_vit(
            img_size=p.get("img_size", 224),
            patch_size=p.get("patch_size", 16),
            in_channels=p.get("in_channels", 3),
            embed_dim=p.get("embed_dim", 384),
            num_heads=p.get("num_heads", 6)
        )
    elif aid == "vae":
        return ArchitectureSimulator.simulate_vae(
            input_dim=p.get("input_dim", 784),
            hidden_dim=p.get("hidden_dim", 256),
            latent_dim=p.get("latent_dim", 32),
            batch_size=p.get("batch_size", 2)
        )
    elif aid == "gan":
        return ArchitectureSimulator.simulate_gan(
            z_dim=p.get("z_dim", 64),
            img_dim=p.get("img_dim", 784),
            batch_size=p.get("batch_size", 4)
        )
    elif aid == "diffusion":
        return ArchitectureSimulator.simulate_diffusion(
            timesteps=p.get("timesteps", 1000),
            current_step=p.get("current_step", 500)
        )
    elif aid == "gnn":
        return ArchitectureSimulator.simulate_gnn(
            num_nodes=p.get("num_nodes", 6),
            in_features=p.get("in_features", 16),
            out_features=p.get("out_features", 32)
        )
    elif aid == "moe":
        return ArchitectureSimulator.simulate_moe(
            num_experts=p.get("num_experts", 8),
            top_k=p.get("top_k", 2),
            num_tokens=p.get("num_tokens", 4),
            hidden_dim=p.get("hidden_dim", 512)
        )
    elif aid in ("ssm_mamba", "ssm", "mamba"):
        return ArchitectureSimulator.simulate_ssm_mamba(
            seq_len=p.get("seq_len", 8),
            d_model=p.get("d_model", 64),
            d_state=p.get("d_state", 16)
        )
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported architecture id: '{aid}'")


class AtlasCompareRequest(BaseModel):
    arch_ids: List[str] = Field(default_factory=lambda: ["vit", "ssm_mamba", "moe"])


@router.post("/api/v1/atlas/compare")
def compare_atlas_architectures(req: AtlasCompareRequest) -> Dict[str, Any]:
    """Seçilen mimariler arasında karşılaştırmalı radar puanlarını ve matris analizini üretir."""
    return ArchitectureComparator.compare_architectures(req.arch_ids)



# -------------------------------------------------------------
# 20. INFERENCE & SERVING LAB ENDPOINTS (Faz 16 / Bölüm 33.2 - 33.4)
# -------------------------------------------------------------

@router.get("/api/v1/inference/models")
def get_inference_models() -> Dict[str, Any]:
    """Inference ve KV Cache analizi için hazır model mimari katalogunu döner."""
    return {
        "models": {
            k: {
                "name": v.name,
                "attention_type": v.attention_type,
                "num_layers": v.num_layers,
                "num_query_heads": v.num_heads,
                "num_kv_heads": v.num_kv_heads,
                "head_dim": v.head_dim,
                "hidden_dim": v.hidden_dim,
                "vocab_size": v.vocab_size,
                "dtype_bytes": v.dtype_bytes,
            }
            for k, v in INFERENCE_MODEL_PRESETS.items()
        }
    }


class KVCacheAnalyzeRequest(BaseModel):
    model_key: str = Field(default="llama3_8b")
    batch_size: int = Field(default=1)
    context_lengths: List[int] = Field(default_factory=lambda: [1024, 2048, 4096, 8192, 16384, 32768])
    block_size: int = Field(default=16)


@router.post("/api/v1/inference/kv-cache/analyze")
def analyze_kv_cache(req: KVCacheAnalyzeRequest) -> Dict[str, Any]:
    """MHA vs GQA vs MQA KV Cache ölçeklenmesini ve PagedAttention blok tasarrufunu hesaplar."""
    cfg = INFERENCE_MODEL_PRESETS.get(req.model_key, INFERENCE_MODEL_PRESETS["llama3_8b"])
    footprint = KVCacheAnalyzer.analyze_kv_cache_footprint(
        cfg, context_lengths=req.context_lengths, batch_size=req.batch_size
    )
    paged_sim = KVCacheAnalyzer.simulate_paged_attention_allocation(
        num_requests=4,
        prompt_lens=[150, 420, 95, 680],
        max_tokens_per_request=[1024, 1024, 1024, 1024],
        block_size=req.block_size,
        bytes_per_token=footprint["bytes_per_token"],
    )
    return {
        "footprint": footprint,
        "paged_attention": paged_sim,
    }


class PrefillDecodeRequest(BaseModel):
    model_name: str = Field(default="Llama-3-8B")
    prompt_len: int = Field(default=1024)
    gen_len: int = Field(default=256)
    gpu_tflops_fp16: float = Field(default=312.0)
    gpu_mem_bandwidth_gb_s: float = Field(default=2039.0)
    model_params_billion: float = Field(default=8.0)


@router.post("/api/v1/inference/prefill-decode/simulate")
def simulate_prefill_decode(req: PrefillDecodeRequest) -> Dict[str, Any]:
    """Prefill (Compute-Bound) ve Decode (Memory Bandwidth-Bound) fiziksel faz analizini simüle eder."""
    return PrefillDecodeSimulator.simulate_phases(
        model_name=req.model_name,
        prompt_len=req.prompt_len,
        gen_len=req.gen_len,
        gpu_tflops_fp16=req.gpu_tflops_fp16,
        gpu_mem_bandwidth_gb_s=req.gpu_mem_bandwidth_gb_s,
        model_params_billion=req.model_params_billion,
    )


class SamplingSimRequest(BaseModel):
    temperature: float = Field(default=0.7)
    top_k: int = Field(default=40)
    top_p: float = Field(default=0.90)
    min_p: float = Field(default=0.05)
    repetition_penalty: float = Field(default=1.15)
    seed: Optional[int] = Field(default=42)
    custom_vocab: Optional[List[str]] = Field(default=None)
    custom_logits: Optional[List[float]] = Field(default=None)
    context_token_ids: Optional[List[int]] = Field(default_factory=lambda: [0])


@router.post("/api/v1/inference/sampling/simulate")
def simulate_sampling(req: SamplingSimRequest) -> Dict[str, Any]:
    """Temperature, Repetition Penalty, Top-K, Top-P, Min-P filtreleme hattını ve token seçimini simüle eder."""
    vocab = req.custom_vocab or [
        "kalp", "kriz", "göğüs", "ağrısı", "doktor", "hastane", "ilaç", "tedavi", "acil", "nabız"
    ]
    logits = req.custom_logits or [4.5, 4.2, 3.8, 3.5, 2.1, 1.9, 0.5, -0.2, -1.0, -2.5]
    cfg = SamplingConfig(
        temperature=req.temperature,
        top_k=req.top_k,
        top_p=req.top_p,
        min_p=req.min_p,
        repetition_penalty=req.repetition_penalty,
        seed=req.seed,
    )
    return SamplingSimulator.simulate_sampling_step(
        vocab=vocab,
        base_logits=logits,
        context_token_ids=req.context_token_ids or [],
        config=cfg,
    )


class BeamSearchRequest(BaseModel):
    beam_width: int = Field(default=3)
    num_steps: int = Field(default=3)
    length_penalty_alpha: float = Field(default=0.6)


@router.post("/api/v1/inference/beam-search/simulate")
def simulate_beam_search_endpoint(req: BeamSearchRequest) -> Dict[str, Any]:
    """Çok adımlı Beam Search aday genişletme ağacını ve log-probability skorlamasını simüle eder."""
    return SamplingSimulator.simulate_beam_search(
        beam_width=req.beam_width,
        num_steps=req.num_steps,
        length_penalty_alpha=req.length_penalty_alpha,
    )


class BatchingSimRequest(BaseModel):
    max_batch_size: int = Field(default=4)
    custom_requests: Optional[List[Dict[str, Any]]] = Field(default=None)


@router.post("/api/v1/serving/continuous-batching/simulate")
def simulate_continuous_batching_endpoint(req: BatchingSimRequest) -> Dict[str, Any]:
    """Geleneksel Static Batching ile vLLM tarzı Continuous Batching'i kafa kafaya karşılaştırır."""
    return ContinuousBatchingSimulator.compare_batching_strategies(
        requests_data=req.custom_requests,
        max_batch_size=req.max_batch_size,
    )


@router.get("/api/v1/serving/runtimes")
def get_serving_runtimes() -> Dict[str, Any]:
    """PyTorch, llama.cpp, vLLM, TensorRT-LLM ve MLX mimari karşılaştırma dökümünü döner."""
    return {
        "runtimes": ServingMetricsEngine.get_runtime_comparison_matrix()
    }


class StreamingSimRequest(BaseModel):
    prompt: str = Field(default="FlashAttention algoritmasını kısaca özetle.")
    response_text: str = Field(
        default="FlashAttention, GPU SRAM ve HBM bellek hiyerarşisini tiling (bloklama) ve online softmax yöntemiyle optimize ederek O(N^2) bellek ihtiyacını O(N)'e indirir."
    )
    target_tps: float = Field(default=45.0)
    base_ttft_ms: float = Field(default=120.0)


@router.post("/api/v1/serving/streaming/simulate")
def simulate_streaming_endpoint(req: StreamingSimRequest) -> Dict[str, Any]:
    """Server-Sent Events (SSE) token akışını, TTFT ve ITL metriklerini simüle eder."""
    return ServingMetricsEngine.simulate_streaming_response(
        prompt=req.prompt,
        response_text=req.response_text,
        target_tps=req.target_tps,
        base_ttft_ms=req.base_ttft_ms,
    )


