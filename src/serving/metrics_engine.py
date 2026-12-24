"""
Serving Metrics Engine & Inference Runtimes Atlas (Bölüm 33.3 - 33.4 & Faz 16)
Calculates TTFT, ITL, TPS, P50/P90/P99 latency profiles, emulates token streaming,
and provides deep architectural comparison across PyTorch, llama.cpp, vLLM, TensorRT-LLM, and MLX.
"""

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional


@dataclass
class RuntimeSpec:
    id: str
    name: str
    target_hardware: str
    memory_architecture: str
    batching_mechanism: str
    relative_throughput_tps: str
    kernel_optimizations: List[str]
    best_used_for: str
    limitations: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "target_hardware": self.target_hardware,
            "memory_architecture": self.memory_architecture,
            "batching_mechanism": self.batching_mechanism,
            "relative_throughput_tps": self.relative_throughput_tps,
            "kernel_optimizations": self.kernel_optimizations,
            "best_used_for": self.best_used_for,
            "limitations": self.limitations,
        }


RUNTIME_CATALOG: Dict[str, RuntimeSpec] = {
    "vllm": RuntimeSpec(
        id="vllm",
        name="vLLM (Berkeley)",
        target_hardware="Nvidia CUDA GPUs (Ampere / Hopper / Ada), AMD ROCm",
        memory_architecture="PagedAttention: Sanal bellek sayfalaması ile KV Cache'i 16 token'lık bloklara böler, dahili/harici parçalanmayı sıfırlar.",
        batching_mechanism="Continuous (Iteration-Level) Batching: Her iterasyonda biten isteklerin yerine anında kuyruktan yeni istek alır.",
        relative_throughput_tps="1200 - 2800 tok/s (Yüksek eşzamanlılıkta 4x-10x artış)",
        kernel_optimizations=[
            "Fused Attention Kernels (FlashAttention-2 & PagedAttention v1/v2)",
            "CUDA Graphs ile Python ve kernel fırlatma (launch) gecikmesinin sıfırlanması",
            "Marlin & AWQ optimize edilmiş FP16xINT4 GEMM kernel'ları",
            "Tensor Parallelism ve Pipeline Parallelism desteği",
        ],
        best_used_for="Yüksek eşzamanlı (multi-tenant) kurumsal API sunucuları, RAG pipeline'ları ve yüksek throughput gerektiren servisler.",
        limitations=[
            "Tekil kullanıcı (concurrency=1) senaryosunda saf C++ motorları kadar hafif değildir.",
            "Apple Silicon veya saf CPU ortamlarında yerel hızlandırma sınırlıdır.",
        ],
    ),
    "tensorrt_llm": RuntimeSpec(
        id="tensorrt_llm",
        name="Nvidia TensorRT-LLM",
        target_hardware="Nvidia GPU'lar (Özellikle H100, H200, B200 Tensor Core)",
        memory_architecture="In-Flight KV Paging & FP8 KV Cache: FP8 formatında KV önbellek saklayarak bellek ihtiyacını %50 azaltır.",
        batching_mechanism="In-Flight Batching: Mikro-zamanlama seviyesinde dinamik prefill ve decode birleştirme.",
        relative_throughput_tps="1500 - 3500 tok/s (Hopper FP8 mimarisinde en yüksek tepe performans)",
        kernel_optimizations=[
            "Nvidia cutlass ve cuBLASLt el ile ayarlanmış (hand-tuned) FP8/FP16 GEMM'leri",
            "DeepSeek Multi-Head Latent Attention (MLA) ve MoE Fused Kernels",
            "Decoder katmanında LayerNorm, QKV projeksiyon ve RoPE tam füzyonu",
            "NCCL tabanlı ultra düşük gecikmeli NVLink haberleşmesi",
        ],
        best_used_for="En yüksek kurumsal SLA ve donanım başına maksimum throughput gerektiren Nvidia veri merkezi cluster'ları.",
        limitations=[
            "Sadece Nvidia donanımlarında çalışır; derleme (engine build) süresi uzundur.",
            "C++ API ve Python bindings kurulumu karmaşıktır.",
        ],
    ),
    "llama_cpp": RuntimeSpec(
        id="llama_cpp",
        name="llama.cpp (Georgi Gerganov)",
        target_hardware="CPU (x86 AVX2/AVX-512, ARM NEON), Apple Silicon (Metal), Tüketici GPU'ları",
        memory_architecture="GGUF formatında blok bazlı k-quant (Q4_K_M, Q5_K_M, Q8_0) bellek eşleme (mmap).",
        batching_mechanism="Klasik batching veya hafif sürekli slot batching.",
        relative_throughput_tps="25 - 120 tok/s (CPU / Metal), 400 - 900 tok/s (GPU)",
        kernel_optimizations=[
            "Saf C/C++ ile sıfır bağımlılık; bellek sızıntısı ve Python overhead'i yok",
            "Apple Metal Performance Shaders (MPS) ile Unified Memory bant genişliği kullanımı",
            "x86 AVX-512 VNNI ve ARM NEON SIMD vektörizasyonu",
            "Disk üzerinden mmap ile sıfır kopyalama ve anında model yükleme",
        ],
        best_used_for="Local-first çalışma, Mac / Apple Silicon cihazlar, tüketici PC'leri, uç cihazlar (Edge/Mobile) ve masaüstü asistanlar.",
        limitations=[
            "Yüksek eşzamanlılıkta (concurrency > 32) vLLM veya TRT-LLM kadar ölçeklenemez.",
            "Dağıtık çoklu düğüm (multi-node) eğitim veya servis desteği yoktur.",
        ],
    ),
    "mlx": RuntimeSpec(
        id="mlx",
        name="Apple MLX (Apple Silicon Research)",
        target_hardware="Apple Silicon (M1/M2/M3/M4 Max & Ultra Unified Memory)",
        memory_architecture="Unified Memory Zero-Copy: CPU ve GPU aynı fiziksel bellek havuzunu paylaşır; PCIe veri transferi sıfırdır.",
        batching_mechanism="Dynamic batching.",
        relative_throughput_tps="30 - 150 tok/s (M3 Max / Ultra'da 128 GB tam model barındırma)",
        kernel_optimizations=[
            "Apple Metal shading language ile özel yazılmış RoPE, RMSNorm ve Softmax kernelleri",
            "Lazy evaluation ve otomatik türev (autograd) optimizasyonu",
            "4-bit ve 8-bit quantized matris çarpımları",
        ],
        best_used_for="MacBook Pro ve Mac Studio kullanıcıları için yerel LLM geliştirme, fine-tuning ve inference.",
        limitations=[
            "Yalnızca Apple macOS ve Apple Silicon donanımında çalışır.",
            "Linux sunucu ortamlarına taşınamaz.",
        ],
    ),
    "pytorch_eager": RuntimeSpec(
        id="pytorch_eager",
        name="PyTorch Native (HuggingFace Transformers)",
        target_hardware="Tüm platformlar (CPU, CUDA, MPS, ROCm)",
        memory_architecture="Klasik tensör tahsisi (Dynamic KV Cache Tensor concat); yüksek bellek parçalanması riski.",
        batching_mechanism="Static Batching (Padding token'ları ile en uzun diziye göre bekleme).",
        relative_throughput_tps="15 - 60 tok/s (Tekil istek), Eşzamanlılıkta düşük verim",
        kernel_optimizations=[
            "Standard PyTorch C++ ATen operatörleri",
            "SDPA (Scaled Dot Product Attention / PyTorch FlashAttention backend)",
            "torch.compile (Inductor) ile JIT kernel füzyonu (opsiyonel)",
        ],
        best_used_for="Akademik araştırma, yeni model mimarisi prototipleme, model geliştirme ve hata ayıklama (debugging).",
        limitations=[
            "Büyük ölçekli üretim sunucusu (production serving) için uygun değildir; aşırı GPU bubble ve VRAM israfı üretir.",
        ],
    ),
}


class ServingMetricsEngine:
    """
    Computes real-time serving metrics (TTFT, ITL, TPS, P50/P90/P99 latency distribution),
    and emulates token streaming over HTTP/SSE.
    """

    @staticmethod
    def calculate_distribution_percentiles(latencies: List[float]) -> Dict[str, float]:
        """
        Calculates P50, P90, P95, and P99 percentiles from a list of latencies.
        """
        if not latencies:
            return {"p50": 0.0, "p90": 0.0, "p95": 0.0, "p99": 0.0, "mean": 0.0}

        sorted_lat = sorted(latencies)
        n = len(sorted_lat)

        def get_p(p: float) -> float:
            idx = int(n * (p / 100.0))
            idx = min(n - 1, max(0, idx))
            return sorted_lat[idx]

        return {
            "p50": round(get_p(50), 2),
            "p90": round(get_p(90), 2),
            "p95": round(get_p(95), 2),
            "p99": round(get_p(99), 2),
            "mean": round(sum(sorted_lat) / n, 2),
        }

    @staticmethod
    def simulate_streaming_response(
        prompt: str,
        response_text: str,
        target_tps: float = 45.0,  # 45 tokens per second
        base_ttft_ms: float = 120.0,
        jitter_pct: float = 0.15,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """
        Simulates Server-Sent Events (SSE) streaming chunks and measures precise timing:
        - TTFT (Time To First Token)
        - ITL (Inter-Token Latency) per token
        - Overall TPS and latency percentiles
        """
        random.seed(seed)
        tokens = response_text.split()
        if not tokens:
            tokens = ["Yapay", "zeka", "modelleri", "başarıyla", "çalışıyor."]

        chunks = []
        itls = []
        cumulative_time_ms = base_ttft_ms

        mean_itl_ms = 1000.0 / target_tps

        for i, token in enumerate(tokens):
            if i == 0:
                # First token takes TTFT
                delta_ms = base_ttft_ms
                itl = 0.0
            else:
                # Subsequent tokens take ITL with random jitter
                jitter = (random.random() * 2.0 - 1.0) * jitter_pct * mean_itl_ms
                itl = max(5.0, mean_itl_ms + jitter)
                itls.append(itl)
                delta_ms = itl
                cumulative_time_ms += delta_ms

            chunks.append({
                "step": i + 1,
                "token": token + " ",
                "delta_ms": round(delta_ms, 2),
                "cumulative_time_ms": round(cumulative_time_ms, 2),
                "is_first_token": (i == 0),
            })

        percentiles = ServingMetricsEngine.calculate_distribution_percentiles(itls)
        total_time_sec = cumulative_time_ms / 1000.0
        effective_tps = len(tokens) / max(0.01, (cumulative_time_ms - base_ttft_ms) / 1000.0)

        return {
            "prompt": prompt,
            "total_tokens_generated": len(tokens),
            "total_elapsed_ms": round(cumulative_time_ms, 2),
            "metrics": {
                "ttft_ms": round(base_ttft_ms, 2),
                "average_itl_ms": percentiles["mean"],
                "itl_p50_ms": percentiles["p50"],
                "itl_p90_ms": percentiles["p90"],
                "itl_p99_ms": percentiles["p99"],
                "generation_tps": round(effective_tps, 1),
                "end_to_end_tps": round(len(tokens) / total_time_sec, 1),
            },
            "chunks_preview": chunks[:25],
        }

    @staticmethod
    def get_runtime_comparison_matrix() -> List[Dict[str, Any]]:
        """Returns the complete comparative matrix of all 5 LLM inference runtimes."""
        return [spec.to_dict() for spec in RUNTIME_CATALOG.values()]
