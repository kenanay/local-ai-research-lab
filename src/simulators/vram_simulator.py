"""Local AI Research Lab - GPU / VRAM Memory Simulator
Bölüm 103.1 (Simulation Lab): Deep estimation of Weights, Gradients, Optimizer States,
Activations (with Full/Selective Checkpointing), and KV Cache.
Explicitly labeled as 'ESTIMATION' with hardware OOM thresholds.
"""

from dataclasses import dataclass
from typing import Dict, Any, List, Optional
import math


PRECISION_BYTES = {
    "fp32": 4.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "int8": 1.0,
    "int4": 0.5,
}

OPTIMIZER_BYTES_PER_PARAM = {
    "adamw_fp32": 8.0,   # 4 bytes for 1st moment (m) + 4 bytes for 2nd moment (v)
    "adamw_8bit": 2.0,   # 1 byte for m + 1 byte for v (bitsandbytes)
    "sgd_momentum": 4.0, # 4 bytes for momentum buffer
    "sgd": 0.0,          # 0 additional optimizer states
    "none": 0.0,         # Inference mode
}

HARDWARE_LIMITS = {
    "rtx_3060": {"name": "RTX 3060", "vram_gb": 12.0},
    "rtx_4090": {"name": "RTX 4090", "vram_gb": 24.0},
    "a100_80gb": {"name": "A100 SXM4", "vram_gb": 80.0},
    "h100_80gb": {"name": "H100 SXM5", "vram_gb": 80.0},
    "apple_m3_max": {"name": "Apple M3 Max (Unified)", "vram_gb": 128.0},
}


class VRAMMemorySimulator:
    """Simulates GPU VRAM memory consumption across training and inference modes
    with exact Megatron-LM activation memory formulas and optimizer state breakdowns.
    """

    @classmethod
    def estimate_vram(
        cls,
        model_params_b: float = 7.0,
        precision: str = "bf16",
        optimizer: str = "adamw_fp32",
        batch_size: int = 4,
        sequence_length: int = 2048,
        num_layers: int = 32,
        hidden_size: int = 4096,
        num_heads: int = 32,
        activation_checkpointing: str = "none",  # "none", "selective", "full"
        is_training: bool = True,
        use_kv_cache: bool = False,
    ) -> Dict[str, Any]:
        """Calculates detailed VRAM breakdown.
        
        Args:
            model_params_b: Model parameters in billions (e.g. 7.0 for 7B).
            precision: Numeric precision ('fp32', 'bf16', 'fp16', 'int8', 'int4').
            optimizer: Optimizer key ('adamw_fp32', 'adamw_8bit', 'sgd_momentum', 'sgd', 'none').
            batch_size: Batch size per GPU.
            sequence_length: Token sequence length.
            num_layers: Transformer layers.
            hidden_size: Hidden representation size.
            num_heads: Attention heads.
            activation_checkpointing: 'none', 'selective', or 'full'.
            is_training: True for training, False for inference.
            use_kv_cache: True if inference uses persistent KV cache.
        """
        params_count = model_params_b * 1e9
        bytes_per_param = PRECISION_BYTES.get(precision.lower(), 2.0)

        # 1. Model Weights Memory (GB)
        weight_bytes = params_count * bytes_per_param
        weight_gb = weight_bytes / 1e9

        # 2. Gradient Memory (GB)
        if is_training:
            # Gradients typically stored in 16-bit or 32-bit matching weight precision
            grad_bytes_per_param = 4.0 if precision.lower() == "fp32" else 2.0
            grad_bytes = params_count * grad_bytes_per_param
            grad_gb = grad_bytes / 1e9
        else:
            grad_gb = 0.0

        # 3. Optimizer State Memory (GB)
        if is_training:
            opt_key = optimizer.lower()
            opt_bytes_per_param = OPTIMIZER_BYTES_PER_PARAM.get(opt_key, 8.0)
            opt_bytes = params_count * opt_bytes_per_param
            opt_gb = opt_bytes / 1e9
        else:
            opt_gb = 0.0

        # 4. Activation Memory (GB)
        # Standard Megatron-LM Transformer Activation Formula per layer (FP16/BF16):
        # Activation memory per token per layer = s * b * h * (34 + 5 * (num_heads * s / h)) bytes
        # Where 34 is MLP + LayerNorm + QKV projections, and 5 * (a*s/h) is attention matrix storage
        s = sequence_length
        b = batch_size
        h = hidden_size
        a = num_heads

        if is_training:
            # Full uncheckpointed activation memory:
            # Attention score matrix: b * a * s^2 * 2 bytes (or 4 bytes for softmax)
            # Intermediate linear layers: ~34 * b * s * h bytes
            attention_matrix_bytes = b * a * (s ** 2) * 2.0
            linear_activations_bytes = 34.0 * b * s * h * 2.0
            per_layer_activation_bytes = attention_matrix_bytes + linear_activations_bytes
            total_activation_bytes = num_layers * per_layer_activation_bytes

            if activation_checkpointing == "selective":
                # Checkpoint attention matrices, keep MLP activations:
                # Saves ~55% of activation memory without significant recomputation overhead
                total_activation_bytes = num_layers * linear_activations_bytes
            elif activation_checkpointing == "full":
                # Recompute everything during backward pass;
                # Only store input activations at layer boundaries: 2 * b * s * h * 2 bytes per layer
                total_activation_bytes = num_layers * (2.0 * b * s * h * 2.0)
            
            activation_gb = total_activation_bytes / 1e9
        else:
            # Inference activations are ephemeral (only 1 layer at a time):
            per_layer_activation_bytes = 34.0 * b * s * h * 2.0
            activation_gb = per_layer_activation_bytes / 1e9

        # 5. KV Cache Memory (GB) - for inference
        if use_kv_cache or not is_training:
            # 2 * layers * batch * seq_len * hidden * bytes_per_param
            kv_bytes = 2.0 * num_layers * b * s * h * bytes_per_param
            kv_cache_gb = kv_bytes / 1e9
        else:
            kv_cache_gb = 0.0

        # 6. CUDA Context & Scratchpad Overhead (fixed buffer: 0.8 GB to 1.5 GB)
        cuda_overhead_gb = 1.0

        # Total Estimated VRAM
        total_vram_gb = (
            weight_gb
            + grad_gb
            + opt_gb
            + activation_gb
            + kv_cache_gb
            + cuda_overhead_gb
        )

        # Hardware Fit Analysis
        hardware_fits = {}
        for hw_key, hw_info in HARDWARE_LIMITS.items():
            capacity = hw_info["vram_gb"]
            fits = total_vram_gb <= capacity
            utilization_pct = min(999.0, round((total_vram_gb / capacity) * 100.0, 1))
            headroom_gb = round(capacity - total_vram_gb, 2)
            hardware_fits[hw_key] = {
                "name": hw_info["name"],
                "capacity_gb": capacity,
                "fits": fits,
                "utilization_pct": utilization_pct,
                "headroom_gb": headroom_gb,
                "status": "FITS" if fits else "OOM",
            }

        # Recommendations
        recommendations = []
        if is_training:
            if opt_gb > weight_gb:
                recommendations.append("AdamW optimizer durumları ağırlıklardan fazla yer kaplıyor. 'adamw_8bit' (bitsandbytes) kullanarak optimizer VRAM'ini %75 azaltabilirsiniz.")
            if activation_gb > total_vram_gb * 0.4 and activation_checkpointing == "none":
                recommendations.append("Aktivasyon belleği çok yüksek. 'full' veya 'selective' activation checkpointing açarak %60-%85 tasarruf sağlayabilirsiniz.")
            if precision.lower() == "fp32":
                recommendations.append("Model FP32 formatında. Mixed Precision (BF16/FP16) kullanarak ağırlık ve gradyan belleğini %50 azaltın.")
        else:
            if precision.lower() in ["fp32", "fp16", "bf16"] and model_params_b >= 7.0:
                recommendations.append("Çıkarım (inference) için 4-bit (AWQ / GPTQ) veya 8-bit quantization kullanarak modeli tüketici GPU'larına sığdırabilirsiniz.")

        return {
            "estimation_label": "ESTIMATION",
            "model_params_b": model_params_b,
            "precision": precision,
            "optimizer": optimizer,
            "is_training": is_training,
            "batch_size": batch_size,
            "sequence_length": sequence_length,
            "activation_checkpointing": activation_checkpointing,
            "breakdown_gb": {
                "weights": round(weight_gb, 2),
                "gradients": round(grad_gb, 2),
                "optimizer_states": round(opt_gb, 2),
                "activations": round(activation_gb, 2),
                "kv_cache": round(kv_cache_gb, 2),
                "cuda_overhead": round(cuda_overhead_gb, 2),
                "total": round(total_vram_gb, 2),
            },
            "percentages": {
                "weights_pct": round((weight_gb / total_vram_gb) * 100.0, 1),
                "gradients_pct": round((grad_gb / total_vram_gb) * 100.0, 1),
                "optimizer_pct": round((opt_gb / total_vram_gb) * 100.0, 1),
                "activations_pct": round((activation_gb / total_vram_gb) * 100.0, 1),
                "kv_cache_pct": round((kv_cache_gb / total_vram_gb) * 100.0, 1),
                "cuda_overhead_pct": round((cuda_overhead_gb / total_vram_gb) * 100.0, 1),
            },
            "hardware_fits": hardware_fits,
            "recommendations": recommendations,
        }
