"""
Inference Fundamentals - Prefill, Decode & Paged KV Cache Engine (Bölüm 33.2 & Faz 16)
Analyzes prompt prefill vs autoregressive decode, calculates exact KV cache memory footprint
across MHA/GQA/MQA, and simulates PagedAttention block allocation.
"""

import math
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional


@dataclass
class ModelInferenceConfig:
    name: str
    num_layers: int
    num_heads: int
    num_kv_heads: int  # num_heads = MHA; 1 = MQA; 2..num_heads/2 = GQA
    head_dim: int
    hidden_dim: int
    vocab_size: int = 32000
    dtype_bytes: int = 2  # FP16/BF16 = 2 bytes, INT8 = 1 byte, INT4 = 0.5 bytes

    @property
    def attention_type(self) -> str:
        if self.num_kv_heads == self.num_heads:
            return "Multi-Head Attention (MHA)"
        elif self.num_kv_heads == 1:
            return "Multi-Query Attention (MQA)"
        else:
            return f"Grouped-Query Attention (GQA, {self.num_heads // self.num_kv_heads}:1 ratio)"


INFERENCE_MODEL_PRESETS: Dict[str, ModelInferenceConfig] = {
    "llama3_8b": ModelInferenceConfig(
        name="Llama-3-8B",
        num_layers=32,
        num_heads=32,
        num_kv_heads=8,  # GQA 4:1
        head_dim=128,
        hidden_dim=4096,
        vocab_size=128256,
        dtype_bytes=2,
    ),
    "mistral_7b": ModelInferenceConfig(
        name="Mistral-7B",
        num_layers=32,
        num_heads=32,
        num_kv_heads=8,  # GQA 4:1
        head_dim=128,
        hidden_dim=4096,
        vocab_size=32000,
        dtype_bytes=2,
    ),
    "llama2_7b_mha": ModelInferenceConfig(
        name="Llama-2-7B (Classic MHA)",
        num_layers=32,
        num_heads=32,
        num_kv_heads=32,  # MHA
        head_dim=128,
        hidden_dim=4096,
        vocab_size=32000,
        dtype_bytes=2,
    ),
    "qwen2_7b": ModelInferenceConfig(
        name="Qwen-2-7B",
        num_layers=28,
        num_heads=28,
        num_kv_heads=4,  # GQA 7:1
        head_dim=128,
        hidden_dim=3584,
        vocab_size=152064,
        dtype_bytes=2,
    ),
}


class KVCacheAnalyzer:
    """
    Computes exact KV Cache memory requirements, comparative savings from GQA/MQA,
    and analyzes contiguous memory fragmentation vs PagedAttention block allocation.
    """

    @staticmethod
    def calculate_kv_cache_bytes_per_token(config: ModelInferenceConfig) -> int:
        """
        Formula:
            KV_bytes_per_token = 2 (Key and Value) * num_layers * num_kv_heads * head_dim * dtype_bytes
        """
        return 2 * config.num_layers * config.num_kv_heads * config.head_dim * config.dtype_bytes

    @staticmethod
    def analyze_kv_cache_footprint(
        config: ModelInferenceConfig,
        context_lengths: List[int] = [1024, 2048, 4096, 8192, 16384, 32768, 65536],
        batch_size: int = 1,
    ) -> Dict[str, Any]:
        """
        Calculates KV Cache memory scaling across various sequence lengths.
        Compares actual config vs hypothetical MHA and MQA architectures.
        """
        bytes_per_token_actual = KVCacheAnalyzer.calculate_kv_cache_bytes_per_token(config)

        # Baseline MHA equivalent (num_kv_heads = num_heads)
        mha_cfg = ModelInferenceConfig(
            name="MHA Baseline",
            num_layers=config.num_layers,
            num_heads=config.num_heads,
            num_kv_heads=config.num_heads,
            head_dim=config.head_dim,
            hidden_dim=config.hidden_dim,
            dtype_bytes=config.dtype_bytes,
        )
        bytes_per_token_mha = KVCacheAnalyzer.calculate_kv_cache_bytes_per_token(mha_cfg)

        # Baseline MQA equivalent (num_kv_heads = 1)
        mqa_cfg = ModelInferenceConfig(
            name="MQA Baseline",
            num_layers=config.num_layers,
            num_heads=config.num_heads,
            num_kv_heads=1,
            head_dim=config.head_dim,
            hidden_dim=config.hidden_dim,
            dtype_bytes=config.dtype_bytes,
        )
        bytes_per_token_mqa = KVCacheAnalyzer.calculate_kv_cache_bytes_per_token(mqa_cfg)

        scaling_table = []
        for seq_len in context_lengths:
            total_tokens = seq_len * batch_size
            mem_mb = (total_tokens * bytes_per_token_actual) / (1024 * 1024)
            mem_gb = mem_mb / 1024
            mha_mem_gb = ((total_tokens * bytes_per_token_mha) / (1024 * 1024)) / 1024
            mqa_mem_gb = ((total_tokens * bytes_per_token_mqa) / (1024 * 1024)) / 1024

            scaling_table.append({
                "seq_len": seq_len,
                "batch_size": batch_size,
                "total_tokens": total_tokens,
                "kv_cache_mb": round(mem_mb, 2),
                "kv_cache_gb": round(mem_gb, 3),
                "mha_equivalent_gb": round(mha_mem_gb, 3),
                "mqa_equivalent_gb": round(mqa_mem_gb, 3),
                "gqa_savings_vs_mha_pct": round((1.0 - bytes_per_token_actual / bytes_per_token_mha) * 100.0, 1),
            })

        return {
            "model_name": config.name,
            "attention_type": config.attention_type,
            "num_layers": config.num_layers,
            "num_query_heads": config.num_heads,
            "num_kv_heads": config.num_kv_heads,
            "head_dim": config.head_dim,
            "bytes_per_token": bytes_per_token_actual,
            "bytes_per_token_mha": bytes_per_token_mha,
            "bytes_per_token_mqa": bytes_per_token_mqa,
            "compression_ratio_vs_mha": f"{bytes_per_token_mha / bytes_per_token_actual:.1f}x",
            "scaling_table": scaling_table,
        }

    @staticmethod
    def simulate_paged_attention_allocation(
        num_requests: int = 4,
        prompt_lens: List[int] = [120, 250, 75, 410],
        max_tokens_per_request: List[int] = [180, 400, 150, 600],
        block_size: int = 16,  # 16 tokens per physical block (vLLM standard)
        bytes_per_token: int = 131072,  # e.g., Llama-3-8B FP16 ~ 128 KB/token
    ) -> Dict[str, Any]:
        """
        Simulates PagedAttention vs Contiguous pre-allocation.
        In contiguous allocation, memory is pre-allocated for max_sequence_length (huge waste).
        In PagedAttention, memory is allocated on-demand in small non-contiguous blocks of size 16.
        """
        results = []
        total_contiguous_blocks = 0
        total_paged_blocks = 0
        total_tokens_stored = 0

        bytes_per_block = block_size * bytes_per_token

        for i in range(num_requests):
            prompt_len = prompt_lens[i % len(prompt_lens)]
            max_len = max_tokens_per_request[i % len(max_tokens_per_request)]

            # Contiguous allocation reserves worst-case max_len
            contig_blocks = math.ceil(max_len / block_size)
            contig_bytes = contig_blocks * bytes_per_block

            # Paged allocation only allocates for currently active prompt_len
            paged_blocks = math.ceil(prompt_len / block_size)
            paged_bytes = paged_blocks * bytes_per_block

            # Internal fragmentation within the last block
            last_block_used = prompt_len % block_size
            internal_frag_tokens = (block_size - last_block_used) if last_block_used != 0 else 0
            internal_frag_pct = (internal_frag_tokens / (paged_blocks * block_size)) * 100.0

            total_contiguous_blocks += contig_blocks
            total_paged_blocks += paged_blocks
            total_tokens_stored += prompt_len

            results.append({
                "request_id": f"REQ-{i+1:02d}",
                "prompt_tokens": prompt_len,
                "max_tokens_reserved": max_len,
                "contiguous_reserved_blocks": contig_blocks,
                "contiguous_reserved_mb": round(contig_bytes / (1024 * 1024), 2),
                "paged_allocated_blocks": paged_blocks,
                "paged_allocated_mb": round(paged_bytes / (1024 * 1024), 2),
                "internal_fragmentation_tokens": internal_frag_tokens,
                "internal_fragmentation_pct": round(internal_frag_pct, 2),
                "memory_saved_mb": round((contig_bytes - paged_bytes) / (1024 * 1024), 2),
            })

        total_contig_mb = (total_contiguous_blocks * bytes_per_block) / (1024 * 1024)
        total_paged_mb = (total_paged_blocks * bytes_per_block) / (1024 * 1024)
        total_saved_pct = ((total_contig_mb - total_paged_mb) / max(1, total_contig_mb)) * 100.0

        return {
            "block_size": block_size,
            "bytes_per_block_kb": round(bytes_per_block / 1024, 2),
            "requests": results,
            "summary": {
                "total_contiguous_allocation_mb": round(total_contig_mb, 2),
                "total_paged_allocation_mb": round(total_paged_mb, 2),
                "vram_saved_by_paged_attention_pct": round(total_saved_pct, 1),
                "explanation": (
                    f"PagedAttention, sanal bellek (virtual memory paging) prensibiyle KV Cache'i {block_size} token'lık "
                    f"küçük bloklara böler. Geleneksel bitişik (contiguous) ön-ayırmada her istek için en kötü durum "
                    f"(max sequence length) ayrılırken, PagedAttention sadece aktif üretilen token'lar için dinamik "
                    f"blok tahsis ederek %{round(total_saved_pct, 1)} VRAM tasarrufu sağlar ve bellek parçalanmasını (fragmentation) sıfıra indirir."
                ),
            },
        }


class PrefillDecodeSimulator:
    """
    Simulates operational performance differences between:
    1. Prefill Phase (Prompt ingestion): Highly compute-bound GEMM, high arithmetic intensity.
    2. Decode Phase (Token generation): Severe memory bandwidth-bound GEMV, low arithmetic intensity.
    """

    @staticmethod
    def simulate_phases(
        model_name: str = "Llama-3-8B",
        prompt_len: int = 1024,
        gen_len: int = 256,
        gpu_tflops_fp16: float = 312.0,  # Nvidia A100 Tensor Core FP16
        gpu_mem_bandwidth_gb_s: float = 2039.0,  # Nvidia A100 80GB HBM2e
        model_params_billion: float = 8.0,
    ) -> Dict[str, Any]:
        """
        Calculates FLOPs, memory transfer, latency, arithmetic intensity,
        and hardware bottleneck classification for both Prefill and Decode.
        """
        dtype_bytes = 2.0  # FP16
        model_weight_bytes = model_params_billion * 1e9 * dtype_bytes
        model_weight_gb = model_weight_bytes / (1024 ** 3)

        # -------------------------------------------------------------
        # 1. PREFILL PHASE
        # Computes attention & FFN over all prompt tokens in parallel.
        # FLOPs = 2 * params * prompt_len
        # Memory = Weight load once + activations
        # -------------------------------------------------------------
        prefill_flops = 2.0 * (model_params_billion * 1e9) * prompt_len
        prefill_memory_bytes = model_weight_bytes + (prompt_len * 4096 * dtype_bytes * 16)
        prefill_arithmetic_intensity = prefill_flops / max(1.0, prefill_memory_bytes)

        # Compute time vs memory transfer time
        prefill_compute_ms = (prefill_flops / (gpu_tflops_fp16 * 1e12)) * 1000.0
        prefill_memory_ms = (prefill_memory_bytes / (gpu_mem_bandwidth_gb_s * 1e9)) * 1000.0
        prefill_latency_ms = max(prefill_compute_ms, prefill_memory_ms) * 1.15  # 15% kernel launch overhead
        prefill_ttft_ms = prefill_latency_ms

        prefill_bound = "COMPUTE-BOUND (GEMM yoğun, Tensor Cores tam güç çalışır)" if prefill_compute_ms >= prefill_memory_ms else "MEMORY-BOUND"

        # -------------------------------------------------------------
        # 2. DECODE PHASE
        # 1 token generated per iteration.
        # Every single token requires loading the ENTIRE model weights from VRAM!
        # FLOPs per step = 2 * params * 1 token
        # Memory per step = entire weights + KV cache read
        # -------------------------------------------------------------
        decode_flops_per_step = 2.0 * (model_params_billion * 1e9) * 1.0
        decode_memory_per_step = model_weight_bytes  # must read all 16 GB weights per token!
        decode_arithmetic_intensity = decode_flops_per_step / max(1.0, decode_memory_per_step)

        decode_compute_ms_per_step = (decode_flops_per_step / (gpu_tflops_fp16 * 1e12)) * 1000.0
        decode_memory_ms_per_step = (decode_memory_per_step / (gpu_mem_bandwidth_gb_s * 1e9)) * 1000.0
        decode_step_latency_ms = max(decode_compute_ms_per_step, decode_memory_ms_per_step) * 1.08
        itl_ms = decode_step_latency_ms  # Inter-Token Latency

        decode_total_latency_ms = itl_ms * gen_len
        decode_tps = 1000.0 / max(0.1, itl_ms)

        decode_bound = "MEMORY BANDWIDTH-BOUND (Tüm ağırlıklar tek bir token için baştan okunur)"

        total_request_latency_ms = prefill_ttft_ms + decode_total_latency_ms

        return {
            "model_name": model_name,
            "prompt_tokens": prompt_len,
            "generated_tokens": gen_len,
            "model_weights_gb": round(model_weight_gb, 2),
            "gpu_hardware": {
                "peak_fp16_tflops": gpu_tflops_fp16,
                "memory_bandwidth_gb_s": gpu_mem_bandwidth_gb_s,
                "ridge_point_flops_per_byte": round((gpu_tflops_fp16 * 1e12) / (gpu_mem_bandwidth_gb_s * 1e9), 1),
            },
            "prefill": {
                "phase_name": "Prefill (Prompt Processing)",
                "flops_tflops": round(prefill_flops / 1e12, 2),
                "arithmetic_intensity_flops_byte": round(prefill_arithmetic_intensity, 1),
                "bottleneck_regime": prefill_bound,
                "ttft_ms": round(prefill_ttft_ms, 2),
                "prefill_speed_tok_sec": round((prompt_len / (prefill_ttft_ms / 1000.0)), 1),
            },
            "decode": {
                "phase_name": "Decode (Autoregressive Token Generation)",
                "flops_per_token_gflops": round(decode_flops_per_step / 1e9, 2),
                "arithmetic_intensity_flops_byte": round(decode_arithmetic_intensity, 3),
                "bottleneck_regime": decode_bound,
                "itl_ms": round(itl_ms, 2),
                "decode_speed_tok_sec": round(decode_tps, 1),
                "total_decode_latency_ms": round(decode_total_latency_ms, 2),
            },
            "serving_summary": {
                "total_latency_ms": round(total_request_latency_ms, 2),
                "ttft_ms": round(prefill_ttft_ms, 2),
                "itl_ms": round(itl_ms, 2),
                "overall_tokens_per_sec": round(((prompt_len + gen_len) / (total_request_latency_ms / 1000.0)), 1),
                "pedagogical_lesson": (
                    f"Prefill aşamasında {prompt_len} token paralel işlendiği için operasyon Compute-Bound'dur "
                    f"(aritmetik yoğunluk = {round(prefill_arithmetic_intensity, 1)} FLOPs/Byte). "
                    f"Ancak Decode aşamasında her yeni token için {round(model_weight_gb, 1)} GB ağırlığın tamamı VRAM'den "
                    f"GPU çekirdeklerine taşınmak zorundadır (aritmetik yoğunluk = {round(decode_arithmetic_intensity, 3)} FLOPs/Byte). "
                    f"Bu yüzden decode hızı GPU hesaplama gücüne (TFLOPS) değil, doğrudan VRAM Bellek Bant Genişliğine (GB/s) bağlıdır!"
                ),
            },
        }
