"""
Model Compression Lab - Distillation, Pruning & Quantization (Bölüm 101)
Implements Knowledge Distillation (Hinton loss with temperature scaling),
Magnitude & Structured Pruning, and Uniform PTQ (INT8/INT4) with SQNR metrics.
"""

import math
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Tuple
import torch
import torch.nn.functional as F


class ModelCompressionLab:
    """
    Simulation and mathematical computation for post-training model compression:
    1. Knowledge Distillation (Dark Knowledge extraction via temperature scaling).
    2. Weight Pruning (Unstructured magnitude vs Structured head/channel pruning).
    3. Post-Training Quantization (Uniform Affine/Symmetric INT8 and INT4 with SQNR).
    """

    # ==========================================
    # 1. KNOWLEDGE DISTILLATION (HINTON ET AL.)
    # ==========================================

    @staticmethod
    def compute_distillation_step(
        teacher_logits: torch.Tensor,
        student_logits: torch.Tensor,
        ground_truth_labels: torch.Tensor,
        temperature: float = 3.0,
        alpha: float = 0.7,
    ) -> Dict[str, Any]:
        """
        Computes Knowledge Distillation Loss:
            L_total = (1 - alpha) * L_hard + alpha * (T^2) * L_soft
        where:
            L_hard = CrossEntropy(student_logits, ground_truth)
            L_soft = KLDiv(softmax(student_logits / T), softmax(teacher_logits / T))
        """
        # Hard cross entropy loss
        hard_loss = F.cross_entropy(student_logits, ground_truth_labels)

        # Soft KL divergence loss with temperature
        soft_student = F.log_softmax(student_logits / temperature, dim=-1)
        soft_teacher = F.softmax(teacher_logits / temperature, dim=-1)
        
        # PyTorch kl_div: inputs are log-probs, target is probabilities
        # reduction='batchmean' mathematically aligns with KL definition
        soft_loss = F.kl_div(soft_student, soft_teacher, reduction='batchmean')

        # Hinton T^2 scaling factor
        scaled_soft_loss = (temperature ** 2) * soft_loss

        total_loss = (1.0 - alpha) * hard_loss + alpha * scaled_soft_loss

        # Probabilities preview
        teacher_probs = F.softmax(teacher_logits, dim=-1).detach().cpu().tolist()
        student_probs = F.softmax(student_logits, dim=-1).detach().cpu().tolist()
        softened_teacher_probs = soft_teacher.detach().cpu().tolist()

        return {
            "temperature": temperature,
            "alpha_weight": alpha,
            "total_distillation_loss": round(float(total_loss.detach().item()), 4),
            "hard_ce_loss": round(float(hard_loss.detach().item()), 4),
            "soft_kl_loss": round(float(soft_loss.detach().item()), 4),
            "scaled_soft_loss": round(float(scaled_soft_loss.detach().item()), 4),
            "dark_knowledge_insight": (
                f"Sıcaklık T={temperature} ile logitler yumuşatıldığında, öğretmenin ikincil ve üçüncül tahmin olasılıkları "
                f"belirginleşir (dark knowledge). Bu sayede öğrenci model sadece doğru sınıfı değil, sınıflar arası "
                f"semantik benzerlik ilişkilerini de öğrenir."
            ),
        }

    # ==========================================
    # 2. PRUNING (UNSTRUCTURED & STRUCTURED)
    # ==========================================

    @staticmethod
    def simulate_magnitude_pruning(
        weights: torch.Tensor,
        sparsity_target_pct: float = 50.0,
    ) -> Dict[str, Any]:
        """
        Applies magnitude-based unstructured pruning: weights with absolute value
        below threshold tau are set to 0.
        """
        flattened = weights.abs().view(-1)
        k = int(len(flattened) * (sparsity_target_pct / 100.0))
        k = min(len(flattened) - 1, max(1, k))

        # Find threshold
        topk_vals, _ = torch.topk(flattened, k, largest=False)
        threshold = float(topk_vals[-1].item())

        mask = weights.abs() > threshold
        pruned_weights = weights * mask.float()

        total_elements = weights.numel()
        pruned_elements = int((~mask).sum().item())
        actual_sparsity = (pruned_elements / total_elements) * 100.0

        # Memory impact
        dense_bytes = total_elements * 2  # FP16
        sparse_csr_bytes = (total_elements - pruned_elements) * 2 + (total_elements - pruned_elements) * 4  # col_idx
        # In general hardware without sparse tensor cores, sparse CSR only saves memory if sparsity > 67%

        return {
            "target_sparsity_pct": sparsity_target_pct,
            "actual_sparsity_pct": round(actual_sparsity, 2),
            "threshold_tau": round(threshold, 6),
            "total_parameters": total_elements,
            "pruned_zeros": pruned_elements,
            "retained_active_params": total_elements - pruned_elements,
            "dense_fp16_kb": round(dense_bytes / 1024, 2),
            "csr_sparse_kb": round(sparse_csr_bytes / 1024, 2),
            "sparse_effective_memory_savings_pct": round(max(0.0, (1 - sparse_csr_bytes / dense_bytes) * 100), 2),
            "hardware_note": (
                "Unstructured pruning matriste rastgele sıfırlar oluşturur. Standart GPU matris çarpım donanımı "
                "(cuBLAS GEMM) yapısal olmayan seyreklikte hızlanmaz; hızlanma için Nvidia Ampere 2:4 Sparse Tensor Cores "
                "veya Structured Pruning gerekir."
            ),
        }

    @staticmethod
    def simulate_structured_pruning(
        total_layers: int = 32,
        total_heads_per_layer: int = 32,
        hidden_dim: int = 4096,
        intermediate_dim: int = 14336,
        pruned_heads_ratio: float = 0.25,
        pruned_mlp_ratio: float = 0.20,
    ) -> Dict[str, Any]:
        """
        Simulates structured pruning (removing entire attention heads and MLP intermediate channels).
        Structured pruning provides immediate real-world latency speedup and parameter reduction on ANY GPU.
        """
        # Original params per layer
        orig_attn_params = 4 * (hidden_dim * hidden_dim)  # Q, K, V, Out
        orig_mlp_params = 3 * (hidden_dim * intermediate_dim)  # Gate, Up, Down (SwiGLU)
        orig_layer_params = orig_attn_params + orig_mlp_params
        total_base_params = total_layers * orig_layer_params

        # Pruned params
        new_heads = int(total_heads_per_layer * (1.0 - pruned_heads_ratio))
        head_dim = hidden_dim // total_heads_per_layer
        new_qkv_dim = new_heads * head_dim
        pruned_attn_params = 3 * (hidden_dim * new_qkv_dim) + (new_qkv_dim * hidden_dim)

        new_intermediate_dim = int(intermediate_dim * (1.0 - pruned_mlp_ratio))
        pruned_mlp_params = 3 * (hidden_dim * new_intermediate_dim)

        new_layer_params = pruned_attn_params + pruned_mlp_params
        total_new_params = total_layers * new_layer_params

        param_reduction_pct = ((total_base_params - total_new_params) / total_base_params) * 100.0
        theoretical_speedup = total_base_params / max(1, total_new_params)

        return {
            "total_layers": total_layers,
            "original_heads_per_layer": total_heads_per_layer,
            "retained_heads_per_layer": new_heads,
            "original_intermediate_dim": intermediate_dim,
            "retained_intermediate_dim": new_intermediate_dim,
            "original_total_params_billion": round(total_base_params / 1e9, 3),
            "pruned_total_params_billion": round(total_new_params / 1e9, 3),
            "parameter_reduction_pct": round(param_reduction_pct, 2),
            "dense_kernel_speedup": round(theoretical_speedup, 2),
            "explanation": (
                f"Structured Pruning sayesinde dikkat başlıklarının %{int(pruned_heads_ratio*100)}'si ve "
                f"MLP gizli nöronlarının %{int(pruned_mlp_ratio*100)}'si matristen kalıcı olarak çıkarıldı. "
                f"Matris boyutları doğrudan küçüldüğü için standart GEMM kernel'larında {round(theoretical_speedup, 2)}x gerçek hızlanma elde edilir."
            ),
        }

    # ==========================================
    # 3. QUANTIZATION (PTQ - INT8 & INT4)
    # ==========================================

    @staticmethod
    def quantize_tensor_uniform(
        x: torch.Tensor,
        bits: int = 8,
        symmetric: bool = True,
    ) -> Dict[str, Any]:
        """
        Simulates Uniform Quantization (INT8 or INT4) on a PyTorch float tensor:
            Scale S = (x_max - x_min) / (2^b - 1)
            Zero Point Z = round(-x_min / S)
            q = clamp(round(x / S) + Z, 0, 2^b - 1)
            x_hat = S * (q - Z)
        Computes MSE, Signal-to-Quantization-Noise Ratio (SQNR in dB), and compression ratio.
        """
        num_levels = 2 ** bits

        if symmetric:
            max_abs = x.abs().max().clamp(min=1e-8)
            scale = max_abs / ((num_levels // 2) - 1)
            zero_point = 0
            q_min = -(num_levels // 2)
            q_max = (num_levels // 2) - 1
            q = torch.clamp(torch.round(x / scale), q_min, q_max)
            x_dequant = q * scale
        else:
            x_min = x.min()
            x_max = x.max()
            scale = (x_max - x_min).clamp(min=1e-8) / (num_levels - 1)
            zero_point = torch.round(-x_min / scale)
            q = torch.clamp(torch.round(x / scale) + zero_point, 0, num_levels - 1)
            x_dequant = (q - zero_point) * scale

        # Error metrics
        mse = float(F.mse_loss(x_dequant, x).item())
        signal_power = float((x ** 2).mean().item())
        noise_power = max(1e-12, mse)
        sqnr_db = 10.0 * math.log10(max(1e-8, signal_power / noise_power))

        # Size reduction
        fp16_bytes_per_param = 2.0
        quant_bytes_per_param = bits / 8.0
        compression_ratio = fp16_bytes_per_param / quant_bytes_per_param

        return {
            "bit_width": bits,
            "symmetric": symmetric,
            "quantization_type": f"INT{bits} {'Symmetric' if symmetric else 'Affine Asymmetric'}",
            "scale": round(float(scale.item() if isinstance(scale, torch.Tensor) else scale), 6),
            "zero_point": int(zero_point.item() if isinstance(zero_point, torch.Tensor) else zero_point),
            "mse_error": round(mse, 6),
            "sqnr_db": round(sqnr_db, 2),
            "compression_ratio": f"{compression_ratio:.1f}x",
            "memory_reduction_pct": round((1.0 - 1.0 / compression_ratio) * 100.0, 1),
            "quality_rating": "Mükemmel (Lossless yakın)" if sqnr_db > 35 else (
                "İyi (Pratikte kabul edilebilir)" if sqnr_db > 25 else "Bozulma Riski Yüksek (QAT / AWQ önerilir)"
            ),
        }

    @staticmethod
    def compare_quantization_formats(
        hidden_dim: int = 4096,
        num_layers: int = 32,
    ) -> List[Dict[str, Any]]:
        """
        Generates a comparative matrix across FP16, INT8, INT4, and NF4 (NormalFloat 4).
        """
        # Approx 7B model params
        params_billion = 7.0
        formats = [
            {"format": "FP16 / BF16", "bits": 16, "bytes_per_param": 2.0, "vram_gb": 14.0, "quality_loss": "0.0%", "speedup": "1.0x (Baseline)", "method": "Tam hassasiyet"},
            {"format": "INT8 (SmoothQuant / GPTQ)", "bits": 8, "bytes_per_param": 1.0, "vram_gb": 7.0, "quality_loss": "<0.1% PPL", "speedup": "1.5x - 1.8x", "method": "Post-Training Quantization"},
            {"format": "INT4 (AWQ / GPTQ)", "bits": 4, "bytes_per_param": 0.5, "vram_gb": 3.5, "quality_loss": "<0.5% PPL", "speedup": "2.2x - 3.0x", "method": "Salience / Activation aware"},
            {"format": "NF4 (QLoRA)", "bits": 4, "bytes_per_param": 0.5, "vram_gb": 3.5, "quality_loss": "<0.2% PPL", "speedup": "1.8x - 2.5x", "method": "Normal Dağılım Kuantilleri"},
        ]
        return formats
