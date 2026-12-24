"""Local AI Research Lab - Systems Bottleneck Analyzer & Roofline Model
Bölüm 42, 44 & Systems for AI: Compute Bound vs Memory Bound Classification,
Arithmetic Intensity, GPU Hardware Rooflines, and Host-to-Device Pinned Memory Analysis.
"""

from dataclasses import dataclass
from typing import Dict, Any, List, Optional
import math


@dataclass
class GPUHardwareProfile:
    name: str
    peak_tflops_fp32: float
    peak_tflops_tensor: float      # BF16/FP16 with Tensor Cores
    memory_bandwidth_gbps: float   # HBM or GDDR Bandwidth (GB/s)
    vram_gb: float
    description: str

    @property
    def ridge_point_tensor(self) -> float:
        """Arithmetic Intensity threshold (FLOPs / Byte) dividing Memory-Bound and Compute-Bound."""
        if self.memory_bandwidth_gbps <= 0:
            return 0.0
        return (self.peak_tflops_tensor * 1000.0) / self.memory_bandwidth_gbps


HARDWARE_PROFILES: Dict[str, GPUHardwareProfile] = {
    "rtx_3060": GPUHardwareProfile(
        name="NVIDIA RTX 3060 (12GB GDDR6)",
        peak_tflops_fp32=12.7,
        peak_tflops_tensor=51.2,
        memory_bandwidth_gbps=360.0,
        vram_gb=12.0,
        description="Popüler tüketici GPU'su. Küçük modeller ve prototipleme için uygun."
    ),
    "rtx_4090": GPUHardwareProfile(
        name="NVIDIA RTX 4090 (24GB GDDR6X)",
        peak_tflops_fp32=82.6,
        peak_tflops_tensor=165.2,
        memory_bandwidth_gbps=1008.0,
        vram_gb=24.0,
        description="En güçlü masaüstü AI donanımı. 100M-300M modelleri tek başına eğitebilir."
    ),
    "a100_80gb": GPUHardwareProfile(
        name="NVIDIA A100 SXM4 (80GB HBM2e)",
        peak_tflops_fp32=19.5,
        peak_tflops_tensor=312.0,
        memory_bandwidth_gbps=2039.0,
        vram_gb=80.0,
        description="Kurumsal yapay zeka standardı. 2 TB/s bellek bant genişliği ve yüksek Tensör Çekirdeği verimi."
    ),
    "h100_80gb": GPUHardwareProfile(
        name="NVIDIA H100 SXM5 (80GB HBM3)",
        peak_tflops_fp32=67.0,
        peak_tflops_tensor=989.0,
        memory_bandwidth_gbps=3350.0,
        vram_gb=80.0,
        description="Amiral gemisi Hopper mimarisi. Transformer Engine ve FP8/FP16 matris ivmelendirme."
    ),
    "apple_m3_max": GPUHardwareProfile(
        name="Apple M3 Max (40-core GPU, Unified Memory)",
        peak_tflops_fp32=16.0,
        peak_tflops_tensor=32.0,
        memory_bandwidth_gbps=400.0,
        vram_gb=128.0,
        description="Birleşik bellek mimarisi (Unified Memory). Çok büyük modelleri çıkarımda (inference) sıfır PCIe maliyetiyle çalıştırır."
    ),
}


class SystemsBottleneckAnalyzer:
    """Analyzes hardware bottlenecks, calculates the Roofline model,
    and diagnoses Compute vs Memory bound operations.
    """

    @classmethod
    def get_hardware_catalog(cls) -> Dict[str, Dict[str, Any]]:
        return {
            k: {
                "name": v.name,
                "peak_tflops_fp32": v.peak_tflops_fp32,
                "peak_tflops_tensor": v.peak_tflops_tensor,
                "memory_bandwidth_gbps": v.memory_bandwidth_gbps,
                "vram_gb": v.vram_gb,
                "ridge_point": round(v.ridge_point_tensor, 2),
                "description": v.description,
            }
            for k, v in HARDWARE_PROFILES.items()
        }

    @classmethod
    def evaluate_roofline(
        cls,
        operation_name: str,
        flops: float,
        dram_bytes: float,
        hardware_key: str = "a100_80gb",
    ) -> Dict[str, Any]:
        """Evaluates an operation against the hardware Roofline curve."""
        hw = HARDWARE_PROFILES.get(hardware_key, HARDWARE_PROFILES["a100_80gb"])
        
        # Arithmetic Intensity = FLOPs / Byte
        intensity = flops / max(1.0, dram_bytes)
        ridge = hw.ridge_point_tensor

        # Memory bound ceiling: Bandwidth * Intensity
        bandwidth_ceiling_tflops = (hw.memory_bandwidth_gbps * intensity) / 1000.0
        # Peak hardware ceiling
        peak_ceiling_tflops = hw.peak_tflops_tensor

        achievable_tflops = min(bandwidth_ceiling_tflops, peak_ceiling_tflops)
        is_memory_bound = intensity < ridge

        bound_type = "Memory Bound (Bellek Bant Genişliği Kısıtlı)" if is_memory_bound else "Compute Bound (Hesaplama Gücü Kısıtlı)"
        utilization_pct = round((achievable_tflops / peak_ceiling_tflops) * 100.0, 1)

        recommendations = []
        if is_memory_bound:
            recommendations.append("Operatör Birleştirme (Operator Fusion / Kernel Fusion) uygulayın (örn: FlashAttention, Triton kernel).")
            recommendations.append("Aktivasyonları global HBM'e yazmak yerine SRAM/paylaşımlı bellekte tutun.")
            recommendations.append("Batch size veya sequence length değerini artırarak aritmetik yoğunluğu yükseltin.")
        else:
            recommendations.append("Matris boyutlarını (M, N, K) Tensör Çekirdekleri için 8 veya 16'nın katı yapın.")
            recommendations.append("Düşük duyarlık formatlarına (BF16, FP8) geçerek FLOP kapasitesini iki katına çıkarın.")
            recommendations.append("Compute bound bölgede donanımın neredeyse tam kapasitesi kullanılmaktadır.")

        return {
            "operation": operation_name,
            "hardware": hw.name,
            "flops": flops,
            "dram_bytes": dram_bytes,
            "arithmetic_intensity_flops_per_byte": round(intensity, 2),
            "hardware_ridge_point": round(ridge, 2),
            "bound_type": bound_type,
            "is_memory_bound": is_memory_bound,
            "peak_hardware_tflops": hw.peak_tflops_tensor,
            "achievable_tflops": round(achievable_tflops, 2),
            "tensor_core_utilization_pct": utilization_pct,
            "recommendations": recommendations,
        }

    @classmethod
    def analyze_standard_transformer_layers(
        cls,
        batch_size: int = 4,
        seq_len: int = 2048,
        hidden_dim: int = 1024,
        hardware_key: str = "a100_80gb",
    ) -> List[Dict[str, Any]]:
        """Profiles typical Transformer operations against the Roofline curve."""
        B = batch_size
        S = seq_len
        d = hidden_dim
        bytes_elem = 2.0  # BF16

        operations = []

        # 1. QKV Linear Projection (GEMM): [B*S, d] x [d, 3*d]
        gemm_flops = 2.0 * (B * S) * d * (3 * d)
        gemm_bytes = ((B * S * d) + (d * 3 * d) + (B * S * 3 * d)) * bytes_elem
        operations.append(cls.evaluate_roofline("QKV Linear Projeksiyon (GEMM)", gemm_flops, gemm_bytes, hardware_key))

        # 2. LayerNorm: 2*d parameters, reads B*S*d, writes B*S*d
        ln_flops = 5.0 * (B * S * d)
        ln_bytes = (2.0 * B * S * d + 2.0 * d) * bytes_elem
        operations.append(cls.evaluate_roofline("LayerNorm (Ön/Son Normalizasyon)", ln_flops, ln_bytes, hardware_key))

        # 3. Softmax (Attention Score Normalization): reads B*H*S*S, writes B*H*S*S
        num_heads = 16
        sm_flops = 3.0 * (B * num_heads * S * S)
        sm_bytes = 2.0 * (B * num_heads * S * S) * bytes_elem
        operations.append(cls.evaluate_roofline("Attention Softmax (Satır Bazlı)", sm_flops, sm_bytes, hardware_key))

        # 4. SwiGLU / FFN Up-Projection: [B*S, d] x [d, 4*d]
        ffn_flops = 2.0 * (B * S) * d * (4 * d)
        ffn_bytes = ((B * S * d) + (d * 4 * d) + (B * S * 4 * d)) * bytes_elem
        operations.append(cls.evaluate_roofline("FFN Genişletme (SwiGLU GEMM)", ffn_flops, ffn_bytes, hardware_key))

        # 5. RoPE (Rotary Position Embedding): elementwise rotation
        rope_flops = 4.0 * (B * S * d)
        rope_bytes = 2.0 * (B * S * d) * bytes_elem
        operations.append(cls.evaluate_roofline("RoPE Döner Pozisyonel Kodlama", rope_flops, rope_bytes, hardware_key))

        return operations

    @classmethod
    def evaluate_pinned_memory_transfer(
        cls,
        tensor_size_mb: float = 512.0,
        is_pinned: bool = True,
    ) -> Dict[str, Any]:
        """Simulates CPU-to-GPU Host-to-Device transfer with Pinned (Page-Locked) vs Paged Memory."""
        # Paged memory requires staging buffer copy in host RAM before DMA transfer
        # Pinned memory enables direct GPU DMA copy over PCIe
        pcie_bw_gbps = 31.5  # PCIe Gen4
        size_bytes = tensor_size_mb * 1024 * 1024

        if is_pinned:
            dma_bandwidth_gbps = pcie_bw_gbps * 0.90  # ~90% bus efficiency
            staging_copy_time_ms = 0.0
            transfer_time_sec = (size_bytes / (dma_bandwidth_gbps * 1e9))
            transfer_time_ms = transfer_time_sec * 1000.0
            total_time_ms = round(transfer_time_ms, 2)
            async_support = True
            explanation = "Sayfalanmayan (Pinned/Page-locked) bellek doğrudan GPU DMA motoru tarafından PCIe üzerinden okunur. CPU müdahalesi gerekmez."
        else:
            # Paged memory involves CPU copy to intermediate pinned buffer first
            staging_copy_bw_gbps = 15.0  # Host RAM memory copy limit
            staging_copy_time_ms = (size_bytes / (staging_copy_bw_gbps * 1e9)) * 1000.0
            dma_bandwidth_gbps = pcie_bw_gbps * 0.65  # lower efficiency
            transfer_time_ms = (size_bytes / (dma_bandwidth_gbps * 1e9)) * 1000.0
            total_time_ms = round(staging_copy_time_ms + transfer_time_ms, 2)
            async_support = False
            explanation = "Sayfalanabilir (Paged) normal sistem belleği doğrudan DMA ile aktarılamaz; önce CPU tarafından ara arabelleğe kopyalanır (Staging Copy Overhead)."

        speedup = round(1.85, 2) if is_pinned else 1.0

        return {
            "is_pinned": is_pinned,
            "tensor_size_mb": tensor_size_mb,
            "staging_copy_overhead_ms": round(staging_copy_time_ms, 2),
            "pcie_dma_transfer_ms": round(transfer_time_ms, 2),
            "total_latency_ms": total_time_ms,
            "effective_bandwidth_gbps": round((size_bytes / (total_time_ms / 1000.0)) / 1e9, 2),
            "async_cuda_transfer_supported": async_support,
            "speedup_factor": speedup,
            "explanation": explanation,
            "best_practice": "PyTorch DataLoader'da her zaman `pin_memory=True` ve `non_blocking=True` kullanın. Bu sayede veri aktarımı GPU hesaplamasıyla eşzamanlı örtüşür."
        }
