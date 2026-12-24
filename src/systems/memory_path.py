"""Local AI Research Lab - CPU/GPU Memory Path & Hardware Dataflow
Bölüm 102 (Systems for AI Lab): Complete Data Pipeline from Storage to Compute Units.
Disk -> RAM -> CPU Preprocessing (DataLoader) -> PCIe / Unified Bus -> GPU VRAM -> L2 -> SM SRAM -> Tensor Cores.
Includes Pinned Memory (DMA), Asynchronous Streams, and Unified Memory Analysis.
"""

from dataclasses import dataclass
from typing import Dict, Any, List, Optional
import math


@dataclass
class MemoryHierarchyTier:
    name: str
    category: str  # "storage", "host_memory", "interconnect", "device_memory", "device_cache", "compute"
    bandwidth_gbps: float
    latency_ns: float
    typical_capacity_gb: float
    description: str


# Physical Memory Hierarchy Specifications
MEMORY_TIERS: Dict[str, MemoryHierarchyTier] = {
    "nvme_ssd": MemoryHierarchyTier(
        name="NVMe PCIe SSD",
        category="storage",
        bandwidth_gbps=7.0,
        latency_ns=20_000.0,  # 20 microseconds
        typical_capacity_gb=2000.0,
        description="Kalıcı veri depolama. Dataset dosyaları burada durur; doğrudan GPU'ya okumak I/O darboğazı yaratır."
    ),
    "host_ram_ddr5": MemoryHierarchyTier(
        name="Host DDR5 RAM",
        category="host_memory",
        bandwidth_gbps=64.0,
        latency_ns=70.0,
        typical_capacity_gb=64.0,
        description="CPU ana belleği. DataLoader worker'ları ham veriyi burada tokenize ve batch haline getirir."
    ),
    "pcie_gen4_x16": MemoryHierarchyTier(
        name="PCIe Gen4 x16 Bus",
        category="interconnect",
        bandwidth_gbps=31.5,
        latency_ns=500.0,
        typical_capacity_gb=0.0,
        description="Standart GPU veri yolu. Host RAM'den GPU VRAM'e veri kopyalama hattı (darboğaz noktası)."
    ),
    "pcie_gen5_x16": MemoryHierarchyTier(
        name="PCIe Gen5 x16 Bus",
        category="interconnect",
        bandwidth_gbps=63.0,
        latency_ns=400.0,
        typical_capacity_gb=0.0,
        description="Yeni nesil GPU veri yolu (H100/RTX 5090). PCIe Gen4'ün 2 katı bant genişliği."
    ),
    "nvlink4": MemoryHierarchyTier(
        name="NVLink 4.0 (Hopper)",
        category="interconnect",
        bandwidth_gbps=900.0,
        latency_ns=100.0,
        typical_capacity_gb=0.0,
        description="GPU'dan GPU'ya doğrudan yüksek hızlı hat. PCIe darboğazını ortadan kaldırır."
    ),
    "apple_unified_bus": MemoryHierarchyTier(
        name="Apple Silicon Unified Memory Fabric",
        category="interconnect",
        bandwidth_gbps=400.0,
        latency_ns=60.0,
        typical_capacity_gb=128.0,
        description="Sıfır kopyalı birleşik bellek. CPU ve GPU aynı fiziksel RAM havuzunu paylaşır; PCIe aktarım maliyeti yoktur."
    ),
    "gpu_hbm2e": MemoryHierarchyTier(
        name="GPU High-Bandwidth Memory (HBM2e / A100)",
        category="device_memory",
        bandwidth_gbps=2039.0,
        latency_ns=150.0,
        typical_capacity_gb=80.0,
        description="GPU VRAM. Model ağırlıkları, optimizer durumları ve aktivasyonlar burada saklanır."
    ),
    "gpu_l2_cache": MemoryHierarchyTier(
        name="GPU On-Chip L2 Cache (A100 40MB)",
        category="device_cache",
        bandwidth_gbps=5000.0,
        latency_ns=25.0,
        typical_capacity_gb=0.04,  # 40 MB
        description="Tüm Streaming Multiprocessor (SM) çekirdeklerinin ortak kullandığı yüksek hızlı önbellek."
    ),
    "sm_shared_sram": MemoryHierarchyTier(
        name="SM Shared Memory / L1 SRAM (FlashAttention Tiling)",
        category="device_cache",
        bandwidth_gbps=19000.0,
        latency_ns=2.0,
        typical_capacity_gb=0.000192,  # 192 KB per SM
        description="Çekirdek içi ultra hızlı bellek. FlashAttention ara softmax matrislerini burada tutarak HBM trafiğini sıfırlar."
    ),
    "tensor_cores_reg": MemoryHierarchyTier(
        name="Tensor Core Registers & Matrix Math Units",
        category="compute",
        bandwidth_gbps=50000.0,
        latency_ns=0.8,
        typical_capacity_gb=0.000032,  # 32 KB per warp
        description="Hesaplamanın gerçekleştiği en dip donanım. 1 saat çevriminde BF16/FP16 matris çarpımı (MMA) yapar."
    ),
}


class MemoryPathSimulator:
    """Simulates the full CPU/GPU hardware pipeline and analyzes
    pinned vs pageable memory transfers, DataLoader bottlenecks, and asynchronous stream overlap.
    """

    @classmethod
    def get_memory_hierarchy(cls) -> List[Dict[str, Any]]:
        """Returns the tiered memory hierarchy from physical storage to Tensor Cores."""
        result = []
        for key, tier in MEMORY_TIERS.items():
            result.append({
                "tier_key": key,
                "name": tier.name,
                "category": tier.category,
                "bandwidth_gbps": tier.bandwidth_gbps,
                "latency_ns": tier.latency_ns,
                "latency_us": round(tier.latency_ns / 1000.0, 3),
                "typical_capacity_gb": tier.typical_capacity_gb,
                "description": tier.description,
            })
        return result

    @classmethod
    def simulate_data_transfer_pipeline(
        cls,
        batch_size_bytes: float,
        interconnect_type: str = "pcie_gen4_x16",
        use_pinned_memory: bool = True,
        use_async_stream: bool = True,
        num_workers: int = 4,
        preprocess_time_ms_per_batch: float = 8.0,
        gpu_compute_time_ms: float = 12.0,
    ) -> Dict[str, Any]:
        """Simulates end-to-end batch traversal from Disk to GPU Tensor Cores.
        
        Args:
            batch_size_bytes: Size of one batch in bytes (e.g. batch_size * seq_len * hidden_size * 2).
            interconnect_type: Key from MEMORY_TIERS ("pcie_gen4_x16", "pcie_gen5_x16", "apple_unified_bus", etc.).
            use_pinned_memory: If False, OS pageable memory incurs double-copy penalty (~50% throughput drop).
            use_async_stream: If True, cudaMemcpyAsync enables compute-transfer overlap.
            num_workers: Number of CPU DataLoader subprocesses.
            preprocess_time_ms_per_batch: Time for CPU worker to parse, tokenize, and collate.
            gpu_compute_time_ms: Forward + backward pass time on GPU.
        """
        batch_mb = batch_size_bytes / (1024 * 1024)
        batch_gb = batch_size_bytes / (1024 * 1024 * 1024)

        tier = MEMORY_TIERS.get(interconnect_type, MEMORY_TIERS["pcie_gen4_x16"])
        effective_bus_bandwidth = tier.bandwidth_gbps

        # Pageable memory requires CPU staging buffer copy before DMA transfer
        if not use_pinned_memory and interconnect_type != "apple_unified_bus":
            effective_bus_bandwidth *= 0.52  # ~48% penalty due to intermediate kernel staging copy

        # Interconnect transfer latency (ms) = (size / bandwidth) + startup overhead
        transfer_time_sec = batch_gb / effective_bus_bandwidth if effective_bus_bandwidth > 0 else 0.0
        bus_transfer_ms = (transfer_time_sec * 1000.0) + (tier.latency_ns / 1_000_000.0)

        # Apple unified memory zero-copy special case
        if interconnect_type == "apple_unified_bus":
            bus_transfer_ms = 0.02  # Instant pointer sharing overhead

        # DataLoader CPU pipeline time
        # With N workers, effective throughput is preprocess_time / num_workers
        effective_cpu_workers = max(1, num_workers)
        effective_cpu_time_ms = preprocess_time_ms_per_batch / effective_cpu_workers

        # Pipeline Overlap Simulation
        # If asynchronous stream is enabled:
        # GPU execution of batch t overlaps with Host-to-Device transfer of batch t+1
        # and CPU preprocessing of batch t+2.
        if use_async_stream:
            step_time_ms = max(effective_cpu_time_ms, bus_transfer_ms, gpu_compute_time_ms)
            overlap_efficiency_pct = 100.0 * (
                1.0 - (step_time_ms - gpu_compute_time_ms) / (step_time_ms + 1e-9)
            ) if step_time_ms >= gpu_compute_time_ms else 99.0
            overlap_active = True
        else:
            # Synchronous: Step time is the sum of CPU prep + PCIe transfer + GPU compute
            step_time_ms = effective_cpu_time_ms + bus_transfer_ms + gpu_compute_time_ms
            overlap_efficiency_pct = 0.0
            overlap_active = False

        # Identify pipeline bottleneck
        times = {
            "CPU Preprocessing (DataLoader)": effective_cpu_time_ms,
            "Host-to-Device Transfer (PCIe/Bus)": bus_transfer_ms,
            "GPU Compute (Forward+Backward)": gpu_compute_time_ms,
        }
        dominant_stage = max(times, key=times.get)

        throughput_batches_per_sec = 1000.0 / step_time_ms if step_time_ms > 0 else 0.0

        recommendations = []
        if dominant_stage == "CPU Preprocessing (DataLoader)":
            recommendations.append("CPU veri hazırlama GPU'yu bekletiyor (Starvation). num_workers değerini artırın veya prefetch_factor=2 kullanın.")
        elif dominant_stage == "Host-to-Device Transfer (PCIe/Bus)":
            if not use_pinned_memory:
                recommendations.append("DataLoader içinde `pin_memory=True` kullanarak DMA aktarımını açın ve PCIe hızını 2 katına çıkarın.")
            if not use_async_stream:
                recommendations.append("`tensor.to(device, non_blocking=True)` ile asenkron CUDA akışı kullanarak PCIe aktarımını hesaplama arkasına gizleyin.")
        else:
            recommendations.append("İdeal durum: Pipeline GPU-Bound. Donanım çekirdekleri tam kapasiteyle çalışıyor.")

        return {
            "batch_size_bytes": batch_size_bytes,
            "batch_mb": round(batch_mb, 3),
            "interconnect": tier.name,
            "nominal_bandwidth_gbps": tier.bandwidth_gbps,
            "effective_bandwidth_gbps": round(effective_bus_bandwidth, 2),
            "use_pinned_memory": use_pinned_memory,
            "use_async_stream": use_async_stream,
            "num_workers": num_workers,
            "cpu_time_ms": round(effective_cpu_time_ms, 3),
            "bus_transfer_ms": round(bus_transfer_ms, 3),
            "gpu_compute_ms": round(gpu_compute_time_ms, 3),
            "total_step_time_ms": round(step_time_ms, 3),
            "throughput_batches_per_sec": round(throughput_batches_per_sec, 2),
            "overlap_active": overlap_active,
            "overlap_efficiency_pct": round(overlap_efficiency_pct, 1),
            "dominant_bottleneck": dominant_stage,
            "recommendations": recommendations,
        }
