"""Local AI Research Lab - Attention Complexity Simulator
Bölüm 103.2 (Simulation Lab): Analysis of Attention Scaling across Sequence Lengths (128 to 131K).
Standard Quadratic Attention (O(N^2)) vs FlashAttention (SRAM Tiling O(N) Memory) vs Linear Attention (O(1) State).
"""

from dataclasses import dataclass
from typing import Dict, Any, List, Optional
import math


@dataclass
class SequenceAttentionMetrics:
    sequence_length: int
    matrix_elements: int
    matrix_memory_mb: float
    standard_mha_vram_gb: float
    flash_attention_vram_gb: float
    linear_attention_vram_gb: float
    flops_gflops: float
    is_standard_oom_on_24gb: bool
    description: str


class AttentionComplexitySimulator:
    """Simulates attention computational complexity, memory scaling, and OOM thresholds
    comparing Standard MHA, FlashAttention (Dao et al. 2022/2023), and Linear Attention.
    """

    SEQUENCE_PRESETS = [128, 512, 2048, 8192, 32768, 131072]

    @classmethod
    def analyze_sequence_scaling(
        cls,
        batch_size: int = 1,
        num_heads: int = 32,
        hidden_size: int = 4096,
        num_layers: int = 32,
        precision_bytes: float = 2.0,  # FP16/BF16
        sequence_lengths: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        """Analyzes attention scaling across sequence lengths.
        
        Args:
            batch_size: Batch size.
            num_heads: Attention heads (h).
            hidden_size: Hidden dimension (d_model).
            num_layers: Transformer layers.
            precision_bytes: Bytes per element (2 for FP16).
            sequence_lengths: List of context lengths to evaluate.
        """
        seq_lens = sequence_lengths or cls.SEQUENCE_PRESETS
        head_dim = hidden_size / num_heads

        scaling_results = []
        for s in seq_lens:
            # 1. Single Attention Score Matrix (S x S)
            matrix_elements = s * s
            single_matrix_mb = (matrix_elements * precision_bytes) / (1024 * 1024)

            # 2. Standard MHA Memory across all heads and batch (in GB):
            # Full QK^T matrix materialized in HBM:
            # All layers during training: num_layers * batch * num_heads * S^2 * bytes
            standard_matrix_bytes = num_layers * batch_size * num_heads * (s ** 2) * precision_bytes
            # Add Q, K, V projection activations: 3 * num_layers * batch * S * hidden * bytes
            qkv_bytes = 3.0 * num_layers * batch_size * s * hidden_size * precision_bytes
            standard_total_gb = (standard_matrix_bytes + qkv_bytes) / 1e9

            # 3. FlashAttention Memory (GB):
            # Does NOT materialize the S x S matrix in HBM. Computes in small SRAM blocks (e.g. 128x128).
            # HBM Memory is strictly linear O(S) for Q, K, V, O activations plus small softmax stats (LSE - logsumexp):
            # softmax LSE: num_layers * batch * num_heads * S * 4 bytes
            flash_lse_bytes = num_layers * batch_size * num_heads * s * 4.0
            flash_total_gb = (qkv_bytes + flash_lse_bytes) / 1e9

            # 4. Linear Attention / SSM (Mamba / RWKV) Memory (GB):
            # Maintains fixed recurrent state size (d_state x d_model):
            # State size is independent of sequence length: O(1) state memory!
            linear_state_bytes = num_layers * batch_size * (16 * hidden_size) * precision_bytes
            linear_total_gb = (linear_state_bytes + qkv_bytes * 0.3) / 1e9

            # 5. FLOPs per layer for attention:
            # QK^T: 2 * batch * num_heads * S^2 * head_dim = 2 * batch * S^2 * hidden
            # Softmax * V: 2 * batch * S^2 * hidden
            # Total attention FLOPs: 4 * batch * S^2 * hidden * num_layers
            total_attention_flops = 4.0 * batch_size * (s ** 2) * hidden_size * num_layers
            flops_gflops = total_attention_flops / 1e9

            # Check if Standard MHA causes OOM on 24GB GPU
            is_oom_24gb = standard_total_gb > 24.0

            scaling_results.append({
                "sequence_length": s,
                "matrix_elements_per_head": matrix_elements,
                "single_matrix_mb": round(single_matrix_mb, 2),
                "standard_mha_vram_gb": round(standard_total_gb, 3),
                "flash_attention_vram_gb": round(flash_total_gb, 3),
                "linear_attention_vram_gb": round(linear_total_gb, 3),
                "vram_savings_flash_pct": round(
                    max(0.0, (1.0 - (flash_total_gb / (standard_total_gb + 1e-9))) * 100.0), 1
                ),
                "flops_gflops": round(flops_gflops, 1),
                "standard_oom_on_24gb": is_oom_24gb,
                "complexity_class": {
                    "standard": f"O(N²) -> {s}² = {s*s:,} işlemler",
                    "flash_attention": f"O(N) HBM Bellek, O(N²) SRAM İşlem",
                    "linear_attention": f"O(N) Doğrusal İşlem, O(1) Sabit Durum Belleği",
                }
            })

        return {
            "batch_size": batch_size,
            "num_heads": num_heads,
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "precision_bytes": precision_bytes,
            "scaling_table": scaling_results,
            "key_takeaway": (
                "Standart Attention sequence length arttıkça O(N²) bellek patlamasına yol açar (8K'da 24GB'ı aşar). "
                "FlashAttention, ara matrisi GPU HBM belleğine yazmayıp SM SRAM üzerinde karo (tiling) halinde hesaplayarak "
                "bellek karmaşıklığını O(N)'ye düşürür ve 131K token context'e izin verir."
            ),
        }
