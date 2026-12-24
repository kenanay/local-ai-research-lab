"""Simulators, Systems Bottleneck, and Distributed Scaling Lab endpoints."""

import logging
import math
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.distributed import (
    INTERCONNECT_CATALOG,
    SCALE_PRESETS,
    CollectiveCommunicationSimulator,
    ContextParallelismSimulator,
    DistributedDecisionAdvisor,
    ExpertParallelismSimulator,
    GPUClusterConfig,
    InterconnectProfile,
    ModelScaleConfig,
    ModelScalingEngine,
    MultiNodeOrchestrator,
    ParallelStrategySimulator,
)
from src.simulators import (
    EMBEDDING_PROFILES,
    GPU_CLUSTER_PROFILES,
    NUMERIC_FORMATS,
    AttentionComplexitySimulator,
    QuantizationSimulator,
    RAGTradeoffSimulator,
    TrainingScaleSimulator,
    VRAMMemorySimulator,
)
from src.systems import (
    HARDWARE_PROFILES,
    MEMORY_TIERS,
    GPUHardwareProfile,
    MemoryHierarchyTier,
    MemoryPathSimulator,
    SystemsBottleneckAnalyzer,
)

logger = logging.getLogger(__name__)
router = APIRouter(tags=["systems-simulators"])

# -------------------------------------------------------------
# 2. LAB & SIMULATOR ENDPOINTS
# -------------------------------------------------------------
class AttentionSimRequest(BaseModel):
    tokens: List[str] = Field(default=["Yapay", "zeka", "modelleri", "düşünür", "mü?"])
    dim: int = Field(default=8, ge=4, le=64)
    temperature: float = Field(default=1.0, gt=0.0)
    causal: bool = Field(default=True)


@router.post("/api/v1/simulators/attention")
def simulate_attention(req: AttentionSimRequest) -> Dict[str, Any]:
    """Scaled Dot-Product Attention interaktif hesaplama simülatörü."""
    tokens = req.tokens
    n = len(tokens)
    d_k = req.dim
    scale = math.sqrt(d_k)

    # Deterministik sentetik Q ve K vektörleri üretelim (token semantiğini simüle etmek için)
    import hashlib
    def token_hash_vec(token: str, salt: str, dim: int) -> List[float]:
        h = hashlib.sha256(f"{token}_{salt}".encode()).hexdigest()
        raw = [((int(h[i:i+4], 16) / 65535.0) * 2.0 - 1.0) for i in range(0, min(len(h)-4, dim*4), 4)]
        # Normalize
        norm = math.sqrt(sum(x*x for x in raw)) or 1.0
        return [round(x / norm, 4) for x in raw[:dim]]

    q_vecs = [token_hash_vec(t, "query", d_k) for t in tokens]
    k_vecs = [token_hash_vec(t, "key", d_k) for t in tokens]

    # Q * K^T hesapla
    raw_scores = []
    scaled_scores = []
    attn_weights = []

    for i in range(n):
        q_row = q_vecs[i]
        row_raw = []
        row_scaled = []
        for j in range(n):
            if req.causal and j > i:
                dot = -1e9  # Masked future tokens
            else:
                dot = sum(q_row[k] * k_vecs[j][k] for k in range(d_k))
            row_raw.append(round(dot, 4) if dot > -1e8 else -999.0)
            scaled = (dot / scale) / req.temperature if dot > -1e8 else -1e9
            row_scaled.append(scaled)
        
        raw_scores.append(row_raw)
        
        # Softmax hesapla
        max_val = max(row_scaled)
        exps = [math.exp(v - max_val) if v > -1e8 else 0.0 for v in row_scaled]
        sum_exp = sum(exps) or 1.0
        row_weights = [round(exp_v / sum_exp, 4) for exp_v in exps]
        attn_weights.append(row_weights)

    return {
        "tokens": tokens,
        "sequence_length": n,
        "dim": d_k,
        "scale_factor": round(scale, 4),
        "causal_mask": req.causal,
        "raw_scores": raw_scores,
        "attention_matrix": attn_weights,
        "formula": r"\text{softmax}\left(\frac{Q K^T}{\sqrt{" + str(d_k) + r"}}\right)",
        "explanation": "Her satır bir Query kelimesinin, önceki Key kelimelerine verdiği dikkat yüzdesini temsil eder."
    }


class TokenizerSimRequest(BaseModel):
    text: str = Field(default="Yapay zeka sistemleri derin öğrenme ile çalışır.")


@router.post("/api/v1/simulators/tokenizer")
def simulate_tokenizer(req: TokenizerSimRequest) -> Dict[str, Any]:
    """Kelime, karakter ve BPE parçalama simülasyonu."""
    text = req.text
    
    # 1. Karakter bazlı
    char_tokens = list(text)
    
    # 2. Basit kelime bazlı
    words = text.split()
    
    # 3. Örnek BPE / Subword parçalama simülasyonu
    subwords = []
    for word in words:
        if len(word) > 5:
            mid = len(word) // 2
            subwords.append(word[:mid])
            subwords.append("##" + word[mid:])
        else:
            subwords.append(word)

    # Sentetik ID eşlemesi (hash tabanlı deterministik)
    token_details = []
    for idx, token in enumerate(subwords):
        t_id = (abs(hash(token)) % 32000) + 100
        byte_len = len(token.encode('utf-8'))
        token_details.append({
            "token": token,
            "id": t_id,
            "bytes": byte_len,
            "color_index": idx % 8
        })

    return {
        "text": text,
        "character_count": len(char_tokens),
        "word_count": len(words),
        "subword_token_count": len(subwords),
        "compression_ratio": round(len(char_tokens) / max(len(subwords), 1), 2),
        "tokens": token_details,
        "explanation": "BPE (Byte Pair Encoding) sık geçen alt kelime parçalarını birleştirerek sözlük boyutunu optimize eder."
    }


class MemoryCalcRequest(BaseModel):
    parameters_billion: float = Field(default=7.0, ge=0.01, le=100.0)
    precision: str = Field(default="bfloat16")  # float32, bfloat16, int8, int4
    context_length: int = Field(default=4096, ge=128, le=131072)
    batch_size: int = Field(default=1, ge=1, le=128)
    n_layers: int = Field(default=32, ge=1, le=128)
    n_heads: int = Field(default=32, ge=1, le=128)
    d_model: int = Field(default=4096, ge=64, le=16384)


@router.post("/api/v1/simulators/gpu-memory")
def calculate_gpu_memory(req: MemoryCalcRequest) -> Dict[str, Any]:
    """Model ağırlıkları ve KV Cache için VRAM tüketim simülatörü."""
    bytes_per_param = {
        "float32": 4.0,
        "bfloat16": 2.0,
        "float16": 2.0,
        "int8": 1.0,
        "int4": 0.5
    }.get(req.precision, 2.0)

    # 1. Model Ağırlığı Belleği (GB)
    weights_gb = (req.parameters_billion * 1e9 * bytes_per_param) / (1024**3)

    # 2. KV Cache Belleği (GB): 2 * layers * heads * (d_model / heads) * context * batch * bytes_per_element
    #    = 2 * n_layers * d_model * context_length * batch_size * 2 bytes (genelde fp16)
    kv_cache_bytes = 2 * req.n_layers * req.d_model * req.context_length * req.batch_size * 2
    kv_cache_gb = kv_cache_bytes / (1024**3)

    # 3. CUDA/MPS Runtime Overhead (yaklaşık 1.2 GB)
    overhead_gb = 1.2

    total_inference_vram = weights_gb + kv_cache_gb + overhead_gb
    total_training_vram = weights_gb * 4 + kv_cache_gb * 2 + overhead_gb  # Optimizer states (Adam: 8 bytes/param) + Gradients

    return {
        "model_parameters": f"{req.parameters_billion}B",
        "precision": req.precision,
        "context_length": req.context_length,
        "batch_size": req.batch_size,
        "weights_memory_gb": round(weights_gb, 2),
        "kv_cache_memory_gb": round(kv_cache_gb, 2),
        "runtime_overhead_gb": overhead_gb,
        "total_inference_vram_gb": round(total_inference_vram, 2),
        "estimated_training_vram_gb": round(total_training_vram, 2),
        "can_run_on_16gb_mac": total_inference_vram < 14.0,
        "can_run_on_24gb_gpu": total_inference_vram < 22.0
    }



# ============================================================================
# FAZ 13: SCALING & DISTRIBUTED TRAINING LAB ENDPOINTS (BÖLÜM 42-45, 70, 91, 102)
# ============================================================================

@router.get("/api/v1/scale/model-presets")
def get_scale_model_presets() -> Dict[str, Any]:
    """Model ölçekleme önayarlarını (10M -> 1B), parametre kırılımlarını ve donanım kataloglarını döndürür."""
    presets = ModelScalingEngine.get_presets()
    breakdowns = {
        k: ModelScalingEngine.calculate_parameter_breakdown(SCALE_PRESETS[k])
        for k in SCALE_PRESETS
    }
    return {
        "presets": presets,
        "breakdowns": breakdowns,
        "hardware_profiles": SystemsBottleneckAnalyzer.get_hardware_catalog(),
        "interconnects": CollectiveCommunicationSimulator.get_interconnect_catalog(),
    }


class ScaleMemoryProfileRequest(BaseModel):
    model_name: str = Field(default="300M")
    batch_size: int = Field(default=4)
    seq_len: int = Field(default=2048)
    precision: str = Field(default="bf16")
    optimizer: str = Field(default="adamw")
    gradient_checkpointing: bool = Field(default=False)
    zero_stage: int = Field(default=0)
    world_size: int = Field(default=1)


@router.post("/api/v1/scale/memory-profile")
def calculate_scale_memory_profile(req: ScaleMemoryProfileRequest) -> Dict[str, Any]:
    """Seçilen model ve hiperparametreler için hassas VRAM ayak izi ve donanım önerisi hesaplar."""
    config = SCALE_PRESETS.get(req.model_name, SCALE_PRESETS["300M"])
    return ModelScalingEngine.estimate_vram(
        config=config,
        batch_size=req.batch_size,
        seq_len=req.seq_len,
        precision=req.precision,
        optimizer=req.optimizer,
        gradient_checkpointing=req.gradient_checkpointing,
        zero_stage=req.zero_stage,
        world_size=req.world_size,
    )


class SimulateParallelRequest(BaseModel):
    model_name: str = Field(default="300M")
    num_gpus: int = Field(default=4)
    global_batch_size: int = Field(default=32)
    seq_len: int = Field(default=2048)
    precision: str = Field(default="bf16")


@router.post("/api/v1/scale/simulate-parallel")
def simulate_distributed_parallel(req: SimulateParallelRequest) -> Dict[str, Any]:
    """DDP, ZeRO-1, ZeRO-2, ZeRO-3 FSDP, Tensor Parallel ve Pipeline Parallel stratejilerini karşılaştırır."""
    comparison = ParallelStrategySimulator.compare_all_strategies(
        model_name=req.model_name,
        num_gpus=req.num_gpus,
        global_batch=req.global_batch_size,
        seq_len=req.seq_len,
        precision=req.precision,
    )
    return {
        "model_name": req.model_name,
        "num_gpus": req.num_gpus,
        "global_batch_size": req.global_batch_size,
        "seq_len": req.seq_len,
        "precision": req.precision,
        "strategies": comparison,
    }


class CommBenchmarkRequest(BaseModel):
    data_size_mb: float = Field(default=600.0)
    world_size: int = Field(default=8)
    primitive: str = Field(default="all_reduce")
    interconnect_key: str = Field(default="nvlink_3")


@router.post("/api/v1/scale/comm-benchmark")
def benchmark_communication_interconnects(req: CommBenchmarkRequest) -> Dict[str, Any]:
    """Ring All-Reduce adım adım halka izini ve tüm ara bağlantı (PCIe, NVLink, InfiniBand) sürelerini hesaplar."""
    trace = CollectiveCommunicationSimulator.simulate_ring_allreduce_steps(
        world_size=min(req.world_size, 8),
        tensor_elements=16,
    )
    comm_time = CollectiveCommunicationSimulator.calculate_communication_time(
        data_size_mb=req.data_size_mb,
        world_size=req.world_size,
        interconnect_key=req.interconnect_key,
        primitive=req.primitive,
    )
    full_benchmark = CollectiveCommunicationSimulator.benchmark_interconnects_across_hardware(
        data_size_mb=req.data_size_mb,
        world_size=req.world_size,
    )
    return {
        "single_calculation": comm_time,
        "ring_trace": trace,
        "all_interconnects_benchmark": full_benchmark,
    }


class RooflineAnalysisRequest(BaseModel):
    batch_size: int = Field(default=4)
    seq_len: int = Field(default=2048)
    hidden_dim: int = Field(default=1024)
    hardware_key: str = Field(default="a100_80gb")
    tensor_size_mb: float = Field(default=512.0)


@router.post("/api/v1/scale/roofline-analysis")
def analyze_systems_roofline(req: RooflineAnalysisRequest) -> Dict[str, Any]:
    """Transformer katmanları için Aritmetik Yoğunluk (Roofline) ve Pinned Memory analizi yapar."""
    layers_profile = SystemsBottleneckAnalyzer.analyze_standard_transformer_layers(
        batch_size=req.batch_size,
        seq_len=req.seq_len,
        hidden_dim=req.hidden_dim,
        hardware_key=req.hardware_key,
    )
    pinned_test = SystemsBottleneckAnalyzer.evaluate_pinned_memory_transfer(
        tensor_size_mb=req.tensor_size_mb,
        is_pinned=True,
    )
    paged_test = SystemsBottleneckAnalyzer.evaluate_pinned_memory_transfer(
        tensor_size_mb=req.tensor_size_mb,
        is_pinned=False,
    )
    return {
        "hardware_key": req.hardware_key,
        "layers_profile": layers_profile,
        "pinned_memory_comparison": {
            "pinned": pinned_test,
            "paged": paged_test,
        }
    }



# ============================================================================
# FAZ 17: SYSTEMS & SIMULATION LAB ENDPOINTS (BÖLÜM 102 & 103)
# ============================================================================

@router.get("/api/v1/systems/memory-hierarchy")
def get_memory_hierarchy_endpoint() -> Dict[str, Any]:
    """Fiziksel depolamadan Tensor Çekirdeklerine kadar katmanlı bellek hiyerarşisini döner."""
    return {
        "tiers": MemoryPathSimulator.get_memory_hierarchy()
    }


class PipelineSimRequest(BaseModel):
    batch_size_bytes: float = Field(default=67108864.0)  # 64 MB
    interconnect_type: str = Field(default="pcie_gen4_x16")
    use_pinned_memory: bool = Field(default=True)
    use_async_stream: bool = Field(default=True)
    num_workers: int = Field(default=4)
    preprocess_time_ms_per_batch: float = Field(default=8.0)
    gpu_compute_time_ms: float = Field(default=12.0)


@router.post("/api/v1/systems/pipeline-simulate")
def simulate_memory_pipeline(req: PipelineSimRequest) -> Dict[str, Any]:
    """Disk -> RAM -> CPU DataLoader -> PCIe -> VRAM -> GPU veri yolunu ve darboğazını simüle eder."""
    return MemoryPathSimulator.simulate_data_transfer_pipeline(
        batch_size_bytes=req.batch_size_bytes,
        interconnect_type=req.interconnect_type,
        use_pinned_memory=req.use_pinned_memory,
        use_async_stream=req.use_async_stream,
        num_workers=req.num_workers,
        preprocess_time_ms_per_batch=req.preprocess_time_ms_per_batch,
        gpu_compute_time_ms=req.gpu_compute_time_ms,
    )


class VRAMEstimateRequest(BaseModel):
    model_params_b: float = Field(default=7.0)
    precision: str = Field(default="bf16")
    optimizer: str = Field(default="adamw_fp32")
    batch_size: int = Field(default=4)
    sequence_length: int = Field(default=2048)
    num_layers: int = Field(default=32)
    hidden_size: int = Field(default=4096)
    num_heads: int = Field(default=32)
    activation_checkpointing: str = Field(default="none")
    is_training: bool = Field(default=True)
    use_kv_cache: bool = Field(default=False)


@router.post("/api/v1/simulators/vram-estimate")
def estimate_vram_endpoint(req: VRAMEstimateRequest) -> Dict[str, Any]:
    """Megatron-LM aktivasyon formülleriyle model ağırlıkları, gradyanlar, optimizer ve KV cache VRAM ayak izini hesaplar."""
    return VRAMMemorySimulator.estimate_vram(
        model_params_b=req.model_params_b,
        precision=req.precision,
        optimizer=req.optimizer,
        batch_size=req.batch_size,
        sequence_length=req.sequence_length,
        num_layers=req.num_layers,
        hidden_size=req.hidden_size,
        num_heads=req.num_heads,
        activation_checkpointing=req.activation_checkpointing,
        is_training=req.is_training,
        use_kv_cache=req.use_kv_cache,
    )


class AttentionComplexityRequest(BaseModel):
    batch_size: int = Field(default=1)
    num_heads: int = Field(default=32)
    hidden_size: int = Field(default=4096)
    num_layers: int = Field(default=32)
    precision_bytes: float = Field(default=2.0)
    sequence_lengths: Optional[List[int]] = Field(default=None)


@router.post("/api/v1/simulators/attention-complexity")
def simulate_attention_complexity_endpoint(req: AttentionComplexityRequest) -> Dict[str, Any]:
    """Standart Quadratic MHA, FlashAttention (SRAM Tiling) ve Doğrusal Dikkat karmaşıklıklarını karşılaştırır."""
    return AttentionComplexitySimulator.analyze_sequence_scaling(
        batch_size=req.batch_size,
        num_heads=req.num_heads,
        hidden_size=req.hidden_size,
        num_layers=req.num_layers,
        precision_bytes=req.precision_bytes,
        sequence_lengths=req.sequence_lengths,
    )


@router.get("/api/v1/simulators/quantization/formats")
def get_quantization_formats_catalog() -> Dict[str, Any]:
    """FP32, BF16, FP16, FP8 E4M3/E5M2, INT8, INT4 ve NF4 formatlarının mimari katalogunu döner."""
    return {
        "formats": QuantizationSimulator.get_formats_catalog()
    }


class QuantizationCompareRequest(BaseModel):
    model_params_b: float = Field(default=7.0)


@router.post("/api/v1/simulators/quantization/compare")
def compare_quantization_endpoint(req: QuantizationCompareRequest) -> Dict[str, Any]:
    """Seçilen model boyutu için tüm sayısal formatların bellek ayak izi, sıkıştırma ve SQNR değerlerini karşılaştırır."""
    return QuantizationSimulator.compare_model_sizes(model_params_b=req.model_params_b)


class TrainingScaleRequest(BaseModel):
    model_params_b: float = Field(default=7.0)
    tokens_billions: float = Field(default=2000.0)
    gpu_type: str = Field(default="h100_80gb")
    gpu_count: int = Field(default=64)
    custom_mfu_pct: Optional[float] = Field(default=None)
    datacenter_pue: float = Field(default=1.2)


@router.post("/api/v1/simulators/training-scale")
def simulate_training_scale_endpoint(req: TrainingScaleRequest) -> Dict[str, Any]:
    """C=6ND formülü, Chinchilla scaling laws, GPU cluster süresi, enerji ve bulut maliyetini simüle eder."""
    return TrainingScaleSimulator.analyze_scale(
        model_params_b=req.model_params_b,
        tokens_billions=req.tokens_billions,
        gpu_type=req.gpu_type,
        gpu_count=req.gpu_count,
        custom_mfu_pct=req.custom_mfu_pct,
        datacenter_pue=req.datacenter_pue,
    )


@router.get("/api/v1/simulators/rag/models")
def get_rag_models_catalog() -> Dict[str, Any]:
    """RAG simülatörü için önceden tanımlı embedding modellerini döner."""
    return {
        "models": RAGTradeoffSimulator.get_embedding_models()
    }


class RAGSimulateRequest(BaseModel):
    corpus_tokens: int = Field(default=500_000)
    chunk_size: int = Field(default=512)
    chunk_overlap: int = Field(default=64)
    top_k: int = Field(default=4)
    embedding_model_key: str = Field(default="bge_base_en")
    index_type: str = Field(default="hnsw")
    llm_context_window: int = Field(default=8192)


@router.post("/api/v1/simulators/rag/simulate")
def simulate_rag_endpoint(req: RAGSimulateRequest) -> Dict[str, Any]:
    """Chunk boyutu, overlap, Top-K, vektör indeksi RAM ve bağlam penceresi bütçesi ödünleşimlerini simüle eder."""
    return RAGTradeoffSimulator.simulate_rag_pipeline(
        corpus_tokens=req.corpus_tokens,
        chunk_size=req.chunk_size,
        chunk_overlap=req.chunk_overlap,
        top_k=req.top_k,
        embedding_model_key=req.embedding_model_key,
        index_type=req.index_type,
        llm_context_window=req.llm_context_window,
    )


# ============================================================================
# FAZ 18: ADVANCED DISTRIBUTED AI LAB (BÖLÜM 104) ENDPOINTS
# ============================================================================

class ContextParallelSimulateRequest(BaseModel):
    model_name: str = Field(default="300M")
    cp_size: int = Field(default=4, ge=1, le=64)
    seq_len: int = Field(default=32768, ge=1024, le=1048576)
    batch_size: int = Field(default=1, ge=1)
    precision: str = Field(default="bf16")
    algorithm: str = Field(default="ring_attention")  # ring_attention or deepseek_ulysses


@router.post("/api/v1/distributed/context-parallel/simulate")
def simulate_context_parallel(req: ContextParallelSimulateRequest) -> Dict[str, Any]:
    """Ring Attention ve DeepSpeed Ulysses algoritmalarıyla Context Parallelism (CP) simülasyonu yapar."""
    config = SCALE_PRESETS.get(req.model_name, SCALE_PRESETS["300M"])
    return ContextParallelismSimulator.simulate_cp(
        model_config=config,
        cp_size=req.cp_size,
        seq_len=req.seq_len,
        batch_size=req.batch_size,
        precision=req.precision,
        algorithm=req.algorithm,
    )


class ExpertParallelSimulateRequest(BaseModel):
    total_experts: int = Field(default=8, ge=2, le=256)
    top_k: int = Field(default=2, ge=1, le=8)
    ep_size: int = Field(default=4, ge=1, le=64)
    tokens_per_batch: int = Field(default=4096, ge=128)
    hidden_dim: int = Field(default=4096, ge=512)
    moe_intermediate_dim: int = Field(default=14336, ge=1024)
    precision: str = Field(default="bf16")
    capacity_factor: float = Field(default=1.25, ge=1.0, le=3.0)


@router.post("/api/v1/distributed/expert-parallel/simulate")
def simulate_expert_parallel(req: ExpertParallelSimulateRequest) -> Dict[str, Any]:
    """Mixture-of-Experts (MoE) mimarileri için Expert Parallelism ve All-to-All haberleşmesini simüle eder."""
    return ExpertParallelismSimulator.simulate_moe_ep(
        total_experts=req.total_experts,
        top_k=req.top_k,
        ep_size=req.ep_size,
        tokens_per_batch=req.tokens_per_batch,
        hidden_dim=req.hidden_dim,
        moe_intermediate_dim=req.moe_intermediate_dim,
        precision=req.precision,
        capacity_factor=req.capacity_factor,
    )


class MultiNodeDecomposeRequest(BaseModel):
    total_nodes: int = Field(default=2, ge=1, le=128)
    gpus_per_node: int = Field(default=8, ge=1, le=16)
    tp_size: int = Field(default=2, ge=1, le=16)
    pp_size: int = Field(default=2, ge=1, le=64)
    cp_size: int = Field(default=1, ge=1, le=32)
    dp_size: Optional[int] = Field(default=None)


@router.post("/api/v1/distributed/multi-node/decompose")
def decompose_multi_node_mesh(req: MultiNodeDecomposeRequest) -> Dict[str, Any]:
    """Çok düğümlü GPU kümelerini 4D paralel mesh'e (DP x TP x PP x CP) ayrıştırır ve hiyerarşik topolojiyi denetler."""
    return MultiNodeOrchestrator.decompose_4d_mesh(
        total_nodes=req.total_nodes,
        gpus_per_node=req.gpus_per_node,
        tp_size=req.tp_size,
        pp_size=req.pp_size,
        cp_size=req.cp_size,
        dp_size=req.dp_size,
    )


class DistributedAdviseRequest(BaseModel):
    model_params_b: float = Field(default=7.0, ge=0.1, le=2000.0)
    seq_len: int = Field(default=2048, ge=128, le=1048576)
    batch_size: int = Field(default=4, ge=1)
    is_moe: bool = Field(default=False)
    gpu_memory_gb: float = Field(default=24.0, ge=4.0, le=192.0)
    num_gpus_available: int = Field(default=4, ge=1, le=1024)


@router.post("/api/v1/distributed/decision/advise")
def advise_distributed_strategy(req: DistributedAdviseRequest) -> Dict[str, Any]:
    """Bölüm 104 karar ağacı mantığıyla donanım ve model gereksinimlerine göre en uygun paralel stratejiyi önerir."""
    return DistributedDecisionAdvisor.advise(
        model_params_b=req.model_params_b,
        seq_len=req.seq_len,
        batch_size=req.batch_size,
        is_moe=req.is_moe,
        gpu_memory_gb=req.gpu_memory_gb,
        num_gpus_available=req.num_gpus_available,
    )


