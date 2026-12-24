"""Core ML Labs: Tensor/NN, Attention, Transformer Block, and Mini-GPT endpoints."""

import logging
from typing import Optional, Any, Dict, List

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.core.state import app_state
from src.embeddings import EmbeddingLab
from src.attention.attention_ops import (
    AttentionOps,
    FlashAttentionPedagogy,
    MultiHeadAttentionOps,
)
from src.model.mini_gpt import GenerationSimulator, MiniGPT, MiniGPTConfig, SamplingEngine
from src.tensor.nn_ops import NNOps
from src.tensor.tensor_ops import TensorOps
from src.transformer.transformer_block import (
    FeedForwardOps,
    LayerNormOps,
    PositionalEncodingOps,
    TransformerBlockOps,
)

logger = logging.getLogger(__name__)
router = APIRouter(tags=["core-ml"])

# -------------------------------------------------------------
# 7. TENSOR & NEURAL NETWORK LAB ENDPOINTS (Faz 4)
# -------------------------------------------------------------

class TensorInspectRequest(BaseModel):
    shape: List[int] = Field(default=[2, 4, 8])
    dtype_str: str = Field(default="float32")
    simulate_transpose: bool = Field(default=False)


@router.post("/api/v1/tensor/inspect")
def inspect_tensor(req: TensorInspectRequest) -> Dict[str, Any]:
    """Tensör rank, shape, stride, contiguous ve bellek footprint analizini yapar."""
    return TensorOps.inspect_tensor(
        shape=req.shape,
        dtype_str=req.dtype_str,
        simulate_transpose=req.simulate_transpose
    )


class TensorBroadcastingRequest(BaseModel):
    shape_a: List[int] = Field(default=[3, 1])
    shape_b: List[int] = Field(default=[1, 4])


@router.post("/api/v1/tensor/broadcasting")
def check_broadcasting(req: TensorBroadcastingRequest) -> Dict[str, Any]:
    """İki tensörün shape'ini broadcasting kurallarına göre adım adım simüle eder."""
    return TensorOps.check_broadcasting(req.shape_a, req.shape_b)


class TensorGemmRequest(BaseModel):
    matrix_a: List[List[float]] = Field(default=[[1.0, 2.0], [3.0, 4.0]])
    matrix_b: List[List[float]] = Field(default=[[5.0, 6.0], [7.0, 8.0]])
    bias: Optional[List[float]] = None


@router.post("/api/v1/tensor/gemm")
def simulate_gemm(req: TensorGemmRequest) -> Dict[str, Any]:
    """C = A x B + bias matris çarpımını çalıştırır, hücre adımlarını döner."""
    try:
        return TensorOps.simulate_gemm(req.matrix_a, req.matrix_b, req.bias)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


class TensorBenchmarkRequest(BaseModel):
    m: int = Field(default=256, ge=16, le=2048)
    k: int = Field(default=256, ge=16, le=2048)
    n: int = Field(default=256, ge=16, le=2048)


@router.post("/api/v1/tensor/benchmark-gemm")
def benchmark_gemm(req: TensorBenchmarkRequest) -> Dict[str, Any]:
    """CPU vs Apple Silicon Metal (MPS) GEMM hızlandırma benchmark'ını çalıştırır."""
    return TensorOps.benchmark_gemm(m=req.m, k=req.k, n=req.n)


class TensorActivationsRequest(BaseModel):
    inputs: List[float] = Field(default=[-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0])


@router.post("/api/v1/tensor/activations")
def compute_activations(req: TensorActivationsRequest) -> Dict[str, Any]:
    """ReLU, GELU ve Softmax aktivasyonlarını ve yerel türevlerini hesaplar."""
    return NNOps.compute_activations(req.inputs)


class TensorLinearFwdBwdRequest(BaseModel):
    input_vector: List[float] = Field(default=[1.0, 2.0])
    target_vector: List[float] = Field(default=[3.0])
    learning_rate: float = Field(default=0.05, ge=0.001, le=1.0)


@router.post("/api/v1/tensor/linear-forward-backward")
def linear_forward_backward(req: TensorLinearFwdBwdRequest) -> Dict[str, Any]:
    """Tek bir Linear katman üzerinde Forward, MSE Loss, Backward gradyanlar ve SGD parametre güncellemesini simüle eder."""
    return NNOps.simulate_linear_forward_backward(
        input_vector=req.input_vector,
        target_vector=req.target_vector,
        learning_rate=req.learning_rate
    )


class TensorFFNRequest(BaseModel):
    d_model: int = Field(default=4, ge=2, le=64)
    sequence_length: int = Field(default=3, ge=1, le=16)


@router.post("/api/v1/tensor/ffn-simulate")
def ffn_simulate(req: TensorFFNRequest) -> Dict[str, Any]:
    """Transformer standart 2 katmanlı FFN bloğunu (d_model -> 4*d_model -> d_model) simüle eder."""
    return NNOps.simulate_transformer_ffn(
        d_model=req.d_model,
        sequence_length=req.sequence_length
    )


# -------------------------------------------------------------
# 8. ATTENTION & MULTI-HEAD ATTENTION LAB ENDPOINTS (Faz 5)
# -------------------------------------------------------------

class AttentionPipelineRequest(BaseModel):
    tokens: List[str] = Field(default=["Kütahya", "eğitim", "okul", "öğrenci"])
    d_model: int = Field(default=4, ge=2, le=64)
    d_k: int = Field(default=4, ge=2, le=64)
    causal: bool = Field(default=True)
    temperature: float = Field(default=1.0, gt=0.0, le=10.0)


@router.post("/api/v1/attention/simulate-pipeline")
def simulate_attention_pipeline(req: AttentionPipelineRequest) -> Dict[str, Any]:
    """13 aşamalı Scaled Dot-Product Attention pipeline hesaplamasını çalıştırır."""
    try:
        return AttentionOps.simulate_pipeline(
            tokens=req.tokens,
            d_model=req.d_model,
            d_k=req.d_k,
            causal=req.causal,
            temperature=req.temperature
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


class MHARequest(BaseModel):
    tokens: List[str] = Field(default=["Kütahya", "eğitim", "okul", "öğrenci"])
    d_model: int = Field(default=8, ge=2, le=64)
    num_heads: int = Field(default=2, ge=1, le=16)
    causal: bool = Field(default=True)


@router.post("/api/v1/attention/multi-head")
def simulate_multi_head_attention(req: MHARequest) -> Dict[str, Any]:
    """Multi-Head Attention (MHA) kafalara ayrılma, bağımsız dikkat ve Concat projeksiyonunu simüle eder."""
    try:
        return MultiHeadAttentionOps.simulate_mha(
            tokens=req.tokens,
            d_model=req.d_model,
            num_heads=req.num_heads,
            causal=req.causal
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


class FlashCompareRequest(BaseModel):
    sequence_length: int = Field(default=1024, ge=32, le=32768)
    d_model: int = Field(default=64, ge=16, le=512)


@router.post("/api/v1/attention/flash-comparison")
def compare_flash_attention(req: FlashCompareRequest) -> Dict[str, Any]:
    """Standart Attention ile FlashAttention arasındaki bellek ayak izi ve HBM/SRAM farkını karşılaştırır."""
    return FlashAttentionPedagogy.compare_mechanisms(
        seq_len=req.sequence_length,
        d_model=req.d_model
    )


# ==========================================
# FAZ 6: TRANSFORMER LAB API ENDPOINTS
# ==========================================

class TransformerBlockRequest(BaseModel):
    tokens: List[str] = Field(default=["Yapay", "zeka", "modelleri", "öğrenir"])
    d_model: int = Field(default=8, ge=2, le=128)
    num_heads: int = Field(default=2, ge=1, le=16)
    d_ff: Optional[int] = Field(default=None)
    norm_type: str = Field(default="pre_ln")  # 'pre_ln', 'post_ln', 'rmsnorm'
    activation: str = Field(default="gelu")  # 'gelu', 'relu'
    pos_encoding: str = Field(default="sinusoidal")  # 'sinusoidal', 'learned'
    seed: int = Field(default=42)


@router.post("/api/v1/transformer/simulate-block")
def simulate_transformer_block(req: TransformerBlockRequest) -> Dict[str, Any]:
    """Transformer bloğunun adım adım ileri geçişini (Pre-LN, Post-LN, RMSNorm) simüle eder."""
    try:
        return TransformerBlockOps.simulate_block(
            tokens=req.tokens,
            d_model=req.d_model,
            num_heads=req.num_heads,
            d_ff=req.d_ff,
            norm_type=req.norm_type,
            activation=req.activation,
            pos_encoding_type=req.pos_encoding,
            seed=req.seed,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


class NormCompareRequest(BaseModel):
    layers: int = Field(default=16, ge=2, le=64)
    d_model: int = Field(default=64, ge=16, le=512)


@router.post("/api/v1/transformer/compare-norms")
def compare_transformer_norms(req: NormCompareRequest) -> Dict[str, Any]:
    """Pre-LN, Post-LN ve RMSNorm mimarilerinin katman derinliğine bağlı gradyan akışı ve varyans analizi."""
    return TransformerBlockOps.compare_norms_across_depth(
        layers=req.layers,
        d_model=req.d_model
    )


class ModelSpecsRequest(BaseModel):
    vocab_size: int = Field(default=32000, ge=100)
    max_seq_len: int = Field(default=2048, ge=64)
    d_model: int = Field(default=768, ge=32)
    num_heads: int = Field(default=12, ge=1)
    num_layers: int = Field(default=12, ge=1)
    d_ff: Optional[int] = Field(default=None)
    weight_tying: bool = Field(default=True)
    norm_type: str = Field(default="rmsnorm")


@router.post("/api/v1/transformer/calculate-specs")
def calculate_transformer_specs(req: ModelSpecsRequest) -> Dict[str, Any]:
    """Bir Transformer modelinin katman, dikkat ve FFN parametre dökümünü ve VRAM bellek ayak izini hesaplar."""
    return TransformerBlockOps.calculate_model_specs(
        vocab_size=req.vocab_size,
        max_seq_len=req.max_seq_len,
        d_model=req.d_model,
        num_heads=req.num_heads,
        num_layers=req.num_layers,
        d_ff=req.d_ff,
        weight_tying=req.weight_tying,
        norm_type=req.norm_type
    )


class RoPERequest(BaseModel):
    seq_len: int = Field(default=8, ge=2, le=128)
    d_model: int = Field(default=8, ge=4, le=128)


@router.post("/api/v1/transformer/rope-preview")
def preview_rope_encoding(req: RoPERequest) -> Dict[str, Any]:
    """RoPE (Rotary Position Embedding) açı ve dönme matrislerini hesaplar."""
    return PositionalEncodingOps.rope_preview(
        seq_len=req.seq_len,
        d_model=req.d_model
    )


# ==========================================
# FAZ 7: MINI-GPT (CAUSAL LM) API ENDPOINTS
# ==========================================

# Global cached Mini-GPT model instance


class GenerateTextRequest(BaseModel):
    prompt: str = Field(default="yapay zeka", min_length=1)
    max_new_tokens: int = Field(default=16, ge=1, le=128)
    temperature: float = Field(default=0.8, ge=0.01, le=5.0)
    top_k: int = Field(default=10, ge=0, le=128)
    top_p: float = Field(default=0.9, ge=0.05, le=1.0)
    repetition_penalty: float = Field(default=1.1, ge=1.0, le=5.0)
    seed: int = Field(default=42)


@router.post("/api/v1/model/generate")
def generate_text_endpoint(req: GenerateTextRequest) -> Dict[str, Any]:
    """Mini-GPT ile adım adım oto-regresif metin üretir ve aday dağılımlarını döner."""
    return GenerationSimulator.generate_text(
        prompt=req.prompt,
        model=app_state.default_mini_gpt,
        max_new_tokens=req.max_new_tokens,
        temperature=req.temperature,
        top_k=req.top_k,
        top_p=req.top_p,
        repetition_penalty=req.repetition_penalty,
        seed=req.seed,
    )


class ForwardStepRequest(BaseModel):
    text: str = Field(default="yapay zeka", min_length=1)
    temperature: float = Field(default=1.0, ge=0.01, le=5.0)
    top_k: int = Field(default=10, ge=0, le=128)
    top_p: float = Field(default=0.9, ge=0.05, le=1.0)


@router.post("/api/v1/model/forward-step")
def inspect_forward_step(req: ForwardStepRequest) -> Dict[str, Any]:
    """Metin için sonraki token olasılık dağılımını, logit değerlerini ve dikkat haritasını döner."""
    tokens = app_state.default_mini_gpt.encode(req.text)
    if not tokens:
        tokens = [app_state.default_mini_gpt.char_to_id.get(" ", 0)]

    logits, intermediates = app_state.default_mini_gpt.forward(tokens, return_intermediates=True)
    last_logits = logits[-1]

    # Sample info
    selected_id, sample_meta = SamplingEngine.sample_next_token(
        logits=last_logits,
        temperature=req.temperature,
        top_k=req.top_k,
        top_p=req.top_p,
        past_tokens=tokens,
    )

    for cand in sample_meta["top_candidates"]:
        cand["token_str"] = app_state.default_mini_gpt.decode([cand["token_id"]])
        if cand["token_str"] == " ":
            cand["token_str"] = "␣ (Boşluk)"
        elif cand["token_str"] == "\n":
            cand["token_str"] = "↵ (Alt Satır)"

    selected_char = app_state.default_mini_gpt.decode([selected_id])
    if selected_char == " ":
        selected_char = "␣ (Boşluk)"
    elif selected_char == "\n":
        selected_char = "↵ (Alt Satır)"

    return {
        "text": req.text,
        "tokens": tokens,
        "token_count": len(tokens),
        "selected_token_id": selected_id,
        "selected_token_str": selected_char,
        "selected_probability": sample_meta["selected_probability"],
        "entropy": sample_meta["entropy"],
        "top_candidates": sample_meta["top_candidates"],
        "attention_map": intermediates["layer_attentions"][-1] if intermediates else [],
        "hidden_norms": intermediates["layer_hidden_norms"] if intermediates else [],
    }


class LossEvalRequest(BaseModel):
    text: str = Field(default="yapay zeka modelleri derin öğrenme ile eğitilir.", min_length=2)


@router.post("/api/v1/model/loss-eval")
def evaluate_loss(req: LossEvalRequest) -> Dict[str, Any]:
    """Girdi metni üzerinde Cross-Entropy kaybı ve Perplexity hesaplar."""
    tokens = app_state.default_mini_gpt.encode(req.text)
    return app_state.default_mini_gpt.compute_loss(tokens)




class EmbeddingSimilarityRequest(BaseModel):
    texts: List[str] = Field(
        default=["Yapay zeka modelleri", "Derin öğrenme mimarisi", "Hava durumu tahmini"],
        min_length=2,
        max_length=16,
    )
    dim: int = Field(default=64, ge=16, le=256)


@router.post("/api/v1/embeddings/similarity")
def compute_embedding_similarity(req: EmbeddingSimilarityRequest) -> Dict[str, Any]:
    """Metinler için yerel embedding projeksiyonu ve kosinüs benzerlik matrisi hesaplar."""
    lab = EmbeddingLab(dim=req.dim)
    return lab.similarity_matrix(req.texts)
