"""Local AI Research Lab - Model Scaling & VRAM Calculation Engine
Bölüm 42, 70, 91 & Faz 13: Model Parameter Scaling (10M -> 300M -> 1B)
and Exact Hardware VRAM / RAM Profiling for Training & Inference.
"""

from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional
import math


@dataclass
class ModelScaleConfig:
    name: str
    target_params: str
    num_layers: int
    hidden_dim: int
    num_heads: int
    intermediate_dim: int
    vocab_size: int = 50257
    max_seq_len: int = 2048
    num_key_value_heads: Optional[int] = None  # GQA support
    description: str = ""

    def __post_init__(self):
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_heads


# Standard reference architectures for research lab
SCALE_PRESETS: Dict[str, ModelScaleConfig] = {
    "10M": ModelScaleConfig(
        name="Micro-GPT 10M",
        target_params="10M",
        num_layers=6,
        hidden_dim=256,
        num_heads=4,
        intermediate_dim=1024,
        vocab_size=32000,
        max_seq_len=1024,
        description="Eğitim dinamiklerini, optimizasyon adımlarını ve veri boru hattını CPU/GPU'da hızlıca test etmek için hafif ölçek."
    ),
    "50M": ModelScaleConfig(
        name="Mini-GPT 50M",
        target_params="50M",
        num_layers=8,
        hidden_dim=512,
        num_heads=8,
        intermediate_dim=2048,
        vocab_size=50257,
        max_seq_len=2048,
        description="Tek bir tüketici GPU'sunda (RTX 3060/4060 veya Apple Silicon) rahatça eğitilebilen ideal orta ölçek."
    ),
    "100M": ModelScaleConfig(
        name="Base-GPT 100M",
        target_params="100M",
        num_layers=12,
        hidden_dim=768,
        num_heads=12,
        intermediate_dim=3072,
        vocab_size=50257,
        max_seq_len=2048,
        description="GPT-2 Small ve RoBERTa-Base eşdeğeri. Sözdizimsel ve anlamsal kalıpları yakalama yeteneğine sahip standart temel model."
    ),
    "300M": ModelScaleConfig(
        name="Medium-GPT 300M",
        target_params="300M",
        num_layers=24,
        hidden_dim=1024,
        num_heads=16,
        intermediate_dim=4096,
        vocab_size=50257,
        max_seq_len=2048,
        description="GPT-2 Medium eşdeğeri (Bölüm 70 hedefi). FSDP veya DDP ile çoklu GPU senkronizasyonu testleri için mükemmel aday."
    ),
    "1B": ModelScaleConfig(
        name="Large-GPT 1B",
        target_params="1B",
        num_layers=32,
        hidden_dim=2048,
        num_heads=16,
        intermediate_dim=8192,
        vocab_size=50257,
        max_seq_len=2048,
        description="Bölüm 42 & 70 nihai hedefi (1 Milyar Parametre). Bellek parçalama (ZeRO/FSDP) ve Tensor Parallelism gerektiren büyük ölçek."
    ),
}


class ModelScalingEngine:
    """Calculates detailed parameter counts, FLOPs per token, and comprehensive VRAM usage.
    
    Pedagogical principles:
    - Weight Memory = Params * BytesPerParam
    - Gradient Memory = Params * BytesPerParam (in training)
    - Optimizer Memory (AdamW) = 2 states * FP32 (8 bytes) + Master Weights (4 bytes in mixed precision)
    - Activation Memory = f(BatchSize, SeqLen, Layers, HiddenDim)
    - KV Cache Memory = 2 * BatchSize * Layers * KV_Heads * HeadDim * SeqLen * Bytes
    """

    PRECISION_BYTES = {
        "fp32": 4.0,
        "tf32": 4.0,
        "fp16": 2.0,
        "bf16": 2.0,
        "int8": 1.0,
        "int4": 0.5,
    }

    @classmethod
    def get_presets(cls) -> Dict[str, Dict[str, Any]]:
        return {
            k: {
                "name": cfg.name,
                "target_params": cfg.target_params,
                "num_layers": cfg.num_layers,
                "hidden_dim": cfg.hidden_dim,
                "num_heads": cfg.num_heads,
                "intermediate_dim": cfg.intermediate_dim,
                "vocab_size": cfg.vocab_size,
                "max_seq_len": cfg.max_seq_len,
                "description": cfg.description,
            }
            for k, cfg in SCALE_PRESETS.items()
        }

    @classmethod
    def calculate_parameter_breakdown(cls, config: ModelScaleConfig) -> Dict[str, Any]:
        """Calculates exact parameter counts across all architectural subcomponents."""
        L = config.num_layers
        d = config.hidden_dim
        v = config.vocab_size
        h = config.num_heads
        d_ff = config.intermediate_dim
        d_k = d // h

        # 1. Embeddings: Token Embedding + Positional Embedding
        token_emb_params = v * d
        pos_emb_params = config.max_seq_len * d
        total_emb_params = token_emb_params + pos_emb_params

        # 2. Self-Attention per layer: Wq, Wk, Wv (each d x d) and Wo (d x d) + biases
        # (Assuming standard MHA where num_kv_heads == num_heads)
        kv_heads = config.num_key_value_heads or h
        d_kv = kv_heads * d_k
        attn_wq = d * d
        attn_wk = d * d_kv
        attn_wv = d * d_kv
        attn_wo = d * d
        attn_biases = d + d_kv + d_kv + d
        layer_attn_params = attn_wq + attn_wk + attn_wv + attn_wo + attn_biases
        total_attn_params = layer_attn_params * L

        # 3. Feed-Forward Network (FFN / SwiGLU) per layer:
        # Standard GPT uses 2 linear layers: W1 (d x d_ff) + W2 (d_ff x d)
        # SwiGLU uses 3 linear layers: W_gate, W_up (each d x d_ff), W_down (d_ff x d)
        ffn_w1 = d * d_ff
        ffn_w2 = d_ff * d
        ffn_biases = d_ff + d
        layer_ffn_params = ffn_w1 + ffn_w2 + ffn_biases
        total_ffn_params = layer_ffn_params * L

        # 4. Layer Normalizations: 2 per block (pre-attn, pre-ffn) + 1 final norm
        # Each LayerNorm has 2 * d parameters (weight + bias)
        layer_norms_per_block = 2 * (2 * d)
        final_norm = 2 * d
        total_norm_params = (layer_norms_per_block * L) + final_norm

        # 5. LM Head (tied or untied; standard GPT-2 ties with token embedding, modern often unties)
        # We calculate untied for upper-bound safety
        lm_head_params = d * v

        # Grand Total Parameters (with weight tying option)
        total_params_untied = total_emb_params + total_attn_params + total_ffn_params + total_norm_params + lm_head_params
        total_params_tied = total_emb_params + total_attn_params + total_ffn_params + total_norm_params

        # Approximate FLOPs per forward pass token: ~ 2 * P (2 ops per multiply-accumulate)
        # Backward pass takes ~ 4 * P, total train step: ~ 6 * P FLOPs/token
        flops_per_token_forward = 2 * total_params_untied
        flops_per_token_train = 6 * total_params_untied

        return {
            "total_params": total_params_untied,
            "total_params_million": round(total_params_untied / 1e6, 2),
            "total_params_tied": total_params_tied,
            "embeddings": {
                "token_embedding": token_emb_params,
                "pos_embedding": pos_emb_params,
                "total": total_emb_params,
                "pct": round(total_emb_params / total_params_untied * 100, 2)
            },
            "attention": {
                "per_layer": layer_attn_params,
                "total": total_attn_params,
                "pct": round(total_attn_params / total_params_untied * 100, 2)
            },
            "ffn": {
                "per_layer": layer_ffn_params,
                "total": total_ffn_params,
                "pct": round(total_ffn_params / total_params_untied * 100, 2)
            },
            "layer_norms": {
                "total": total_norm_params,
                "pct": round(total_norm_params / total_params_untied * 100, 2)
            },
            "lm_head": {
                "total": lm_head_params,
                "pct": round(lm_head_params / total_params_untied * 100, 2)
            },
            "flops": {
                "forward_per_token": flops_per_token_forward,
                "train_step_per_token": flops_per_token_train,
                "train_step_gflops": round(flops_per_token_train / 1e9, 4),
            }
        }

    @classmethod
    def estimate_vram(
        cls,
        config: ModelScaleConfig,
        batch_size: int = 4,
        seq_len: int = 1024,
        precision: str = "bf16",
        optimizer: str = "adamw",
        gradient_checkpointing: bool = False,
        zero_stage: int = 0,
        world_size: int = 1,
    ) -> Dict[str, Any]:
        """Calculates precise VRAM footprint in Megabytes and Gigabytes for both training & inference.
        
        Args:
            config: ModelScaleConfig defining architecture.
            batch_size: Per-GPU micro-batch size.
            seq_len: Context length in tokens.
            precision: Data type ('fp32', 'fp16', 'bf16', 'int8', 'int4').
            optimizer: Optimizer type ('adamw', 'sgd', 'none' for inference).
            gradient_checkpointing: If True, saves ~60-70% activation memory.
            zero_stage: DeepSpeed / FSDP ZeRO stage (0, 1, 2, 3).
            world_size: Number of GPUs in distributed cluster.
        """
        param_breakdown = cls.calculate_parameter_breakdown(config)
        P = param_breakdown["total_params"]
        bytes_per_param = cls.PRECISION_BYTES.get(precision.lower(), 2.0)

        # 1. Weights Memory
        # In ZeRO-3 / FSDP, parameters are sharded across world_size GPUs
        if zero_stage == 3 and world_size > 1:
            weights_bytes = (P * bytes_per_param) / world_size
        else:
            weights_bytes = P * bytes_per_param

        # 2. Gradients Memory (Only for training)
        is_training = optimizer.lower() != "none"
        if not is_training:
            grads_bytes = 0.0
        else:
            if zero_stage in (2, 3) and world_size > 1:
                grads_bytes = (P * bytes_per_param) / world_size
            else:
                grads_bytes = P * bytes_per_param

        # 3. Optimizer State Memory (Only for training)
        # AdamW maintains:
        # - FP32 Momentum (4 bytes)
        # - FP32 Variance (4 bytes)
        # - FP32 Master Weights (4 bytes) when training with FP16/BF16
        # Total AdamW = 12 bytes/param in mixed precision, 8 bytes in pure FP32
        # SGD with momentum = 4 bytes (momentum) + 4 bytes (master weight) = 8 bytes
        if not is_training:
            opt_bytes = 0.0
        else:
            if optimizer.lower() == "adamw":
                if bytes_per_param < 4.0:
                    base_opt_per_param = 12.0  # 4 master + 4 momentum + 4 variance
                else:
                    base_opt_per_param = 8.0   # pure fp32 (no master copy needed)
            elif optimizer.lower() == "sgd":
                base_opt_per_param = 8.0 if bytes_per_param < 4.0 else 4.0
            else:
                base_opt_per_param = 8.0

            if zero_stage in (1, 2, 3) and world_size > 1:
                opt_bytes = (P * base_opt_per_param) / world_size
            else:
                opt_bytes = P * base_opt_per_param

        # 4. Activation Memory
        # Standard Transformer activation per layer:
        # A_layer = B * S * d * (34 + 5 * (a * S / d)) bytes (where a is num_heads)
        # Approximate: ~ (16 * B * S * d * L) bytes for attention + FFN buffers
        B = batch_size
        S = seq_len
        d = config.hidden_dim
        L = config.num_layers
        bytes_act = cls.PRECISION_BYTES.get(precision.lower(), 2.0)

        # Baseline activations per layer:
        # LayerNorm: 2 * B * S * d * bytes_act
        # QKV linear: 3 * B * S * d * bytes_act
        # Attention matrix: B * num_heads * S * S * bytes_act
        # Attention output: B * S * d * bytes_act
        # FFN intermediate (up + down): 2 * B * S * config.intermediate_dim * bytes_act
        act_per_layer = (
            (4 * B * S * d) +
            (config.num_heads * B * S * S) +
            (2 * B * S * config.intermediate_dim)
        ) * bytes_act

        if not is_training:
            # Inference only stores 1 layer's activations at any moment + KV cache
            act_bytes = act_per_layer
        elif gradient_checkpointing:
            # Checkpoint input of each layer and recompute during backward
            # Memory reduces to sqrt(L) or ~ 2 * B * S * d * L * bytes_act
            act_bytes = 2 * B * S * d * L * bytes_act + act_per_layer
        else:
            act_bytes = act_per_layer * L

        # 5. KV Cache Memory (For inference decode phase)
        # KV cache = 2 (K and V) * BatchSize * NumLayers * NumKVHeads * HeadDim * SeqLen * Bytes
        kv_heads = config.num_key_value_heads or config.num_heads
        head_dim = config.hidden_dim // config.num_heads
        kv_cache_bytes = 2 * B * L * kv_heads * head_dim * S * bytes_act

        # 6. CUDA Context & PyTorch Workspace Overhead (~500 MB minimum)
        cuda_overhead_bytes = 512 * 1024 * 1024

        total_bytes = weights_bytes + grads_bytes + opt_bytes + act_bytes + (kv_cache_bytes if not is_training else 0) + cuda_overhead_bytes

        to_mb = lambda b: round(b / (1024 * 1024), 2)
        to_gb = lambda b: round(b / (1024 * 1024 * 1024), 2)

        return {
            "model_name": config.name,
            "target_scale": config.target_params,
            "total_params": P,
            "total_params_million": param_breakdown["total_params_million"],
            "precision": precision.upper(),
            "optimizer": optimizer.upper(),
            "zero_stage": zero_stage,
            "world_size": world_size,
            "batch_size": batch_size,
            "seq_len": seq_len,
            "gradient_checkpointing": gradient_checkpointing,
            "memory_breakdown_mb": {
                "weights": to_mb(weights_bytes),
                "gradients": to_mb(grads_bytes),
                "optimizer": to_mb(opt_bytes),
                "activations": to_mb(act_bytes),
                "kv_cache": to_mb(kv_cache_bytes) if not is_training else 0.0,
                "cuda_overhead": to_mb(cuda_overhead_bytes),
                "total": to_mb(total_bytes)
            },
            "memory_breakdown_gb": {
                "weights": to_gb(weights_bytes),
                "gradients": to_gb(grads_bytes),
                "optimizer": to_gb(opt_bytes),
                "activations": to_gb(act_bytes),
                "kv_cache": to_gb(kv_cache_bytes) if not is_training else 0.0,
                "cuda_overhead": to_gb(cuda_overhead_bytes),
                "total": to_gb(total_bytes)
            },
            "hardware_recommendation": cls._get_hardware_recommendation(to_gb(total_bytes))
        }

    @staticmethod
    def _get_hardware_recommendation(total_gb: float) -> Dict[str, Any]:
        """Provides pedagogical hardware matching based on calculated total VRAM."""
        if total_gb <= 8.0:
            target = "Tüketici GPU'su (RTX 3060 / 4060 8GB veya Apple M-Series 16GB)"
            feasibility = "Kolayca Tek GPU'da Eğitilebilir"
            color = "emerald"
        elif total_gb <= 16.0:
            target = "Orta Seviye GPU (RTX 4080 16GB / T4 16GB veya V100 16GB)"
            feasibility = "Tek GPU (Mixed Precision + Düşük Batch Size)"
            color = "cyan"
        elif total_gb <= 24.0:
            target = "Üst Düzey Masaüstü GPU (RTX 3090 / 4090 24GB)"
            feasibility = "24GB VRAM ile Tek GPU'da Sınırda"
            color = "amber"
        elif total_gb <= 80.0:
            target = "Veri Merkezi GPU'su (A100 80GB / H100 80GB) veya 2-4x RTX 4090 (FSDP)"
            feasibility = "Çoklu GPU (DDP / ZeRO-2 / FSDP) Önerilir"
            color = "violet"
        else:
            target = "Dağıtık GPU Kümesi (8x A100/H100 80GB, 3D Mesh: DP + TP + PP)"
            feasibility = "Çok Düğümlü / Çoklu GPU Kümesi Zorunludur"
            color = "rose"

        return {
            "recommended_gpu": target,
            "feasibility": feasibility,
            "badge_color": color,
            "min_vram_gb": math.ceil(total_gb)
        }
