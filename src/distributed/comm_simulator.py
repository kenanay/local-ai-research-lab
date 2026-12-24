"""Local AI Research Lab - Collective Communication & Hardware Interconnect Simulator
Bölüm 44, 91 & 102: Ring All-Reduce, All-Gather, Reduce-Scatter, Broadcast,
and Hardware Interconnect Bandwidth Benchmarks (PCIe Gen3/4/5, NVLink, InfiniBand).
"""

from dataclasses import dataclass
from typing import Dict, Any, List, Optional
import math


@dataclass
class InterconnectProfile:
    name: str
    bandwidth_gbps: float     # Bandwidth in GB/s
    latency_us: float          # Latency in microseconds
    category: str              # 'inter_gpu_nvlink', 'pcie', 'inter_node_network'
    description: str


INTERCONNECT_CATALOG: Dict[str, InterconnectProfile] = {
    "pcie_gen3": InterconnectProfile(
        name="PCIe Gen3 x16",
        bandwidth_gbps=16.0,
        latency_us=5.0,
        category="pcie",
        description="Eski nesil tüketici ve sunucu anakart veri yolu. Dağıtık eğitimde ciddi darboğaz yaratır."
    ),
    "pcie_gen4": InterconnectProfile(
        name="PCIe Gen4 x16",
        bandwidth_gbps=31.5,
        latency_us=4.0,
        category="pcie",
        description="Modern masaüstü anakartlar (RTX 3090/4090) ve yaygın sunucular için standart veri yolu."
    ),
    "pcie_gen5": InterconnectProfile(
        name="PCIe Gen5 x16",
        bandwidth_gbps=63.0,
        latency_us=3.0,
        category="pcie",
        description="Son nesil sunucu PCIe standardı (Intel Xeon Sapphire Rapids / AMD EPYC Genoa)."
    ),
    "nvlink_3": InterconnectProfile(
        name="NVIDIA NVLink 3 (A100 SXM4)",
        bandwidth_gbps=600.0,
        latency_us=1.0,
        category="inter_gpu_nvlink",
        description="A100 GPU'lar arası ultra yüksek hızlı doğrudan bellek köprüsü. Tensor Parallelism için altın standart."
    ),
    "nvlink_4": InterconnectProfile(
        name="NVIDIA NVLink 4 (H100 SXM5)",
        bandwidth_gbps=900.0,
        latency_us=0.8,
        category="inter_gpu_nvlink",
        description="H100 80GB SXM5 düğüm içi bağlantısı. 900 GB/s iki yönlü çift yönlü bant genişliği."
    ),
    "ethernet_10g": InterconnectProfile(
        name="10 Gigabit Ethernet",
        bandwidth_gbps=1.25,
        latency_us=35.0,
        category="inter_node_network",
        description="Standart ofis / bulut ağı. Dağıtık DDP/FSDP için yetersizdir; haberleşme hesaplamayı kilitler."
    ),
    "roce_100g": InterconnectProfile(
        name="100GbE RoCE v2 (RDMA)",
        bandwidth_gbps=12.5,
        latency_us=8.0,
        category="inter_node_network",
        description="Veri merkezi RDMA ağ protokolü. CPU bypass ile doğrudan bellekten belleğe aktarım."
    ),
    "infiniband_hdr": InterconnectProfile(
        name="InfiniBand HDR 200G",
        bandwidth_gbps=25.0,
        latency_us=2.5,
        category="inter_node_network",
        description="Yüksek başarımlı hesaplama (HPC) standardı. Düğümler arası DDP ve Pipeline Parallel için mükemmel."
    ),
    "infiniband_ndr": InterconnectProfile(
        name="InfiniBand NDR 800G",
        bandwidth_gbps=100.0,
        latency_us=1.2,
        category="inter_node_network",
        description="En üst düzey yapay zeka küme ağı (H100 SuperPOD standardı). 800 Gbps optik ara bağlantı."
    ),
}


class CollectiveCommunicationSimulator:
    """Simulates distributed collective operations mathematically and generates
    step-by-step ring trace states.
    """

    @classmethod
    def get_interconnect_catalog(cls) -> Dict[str, Dict[str, Any]]:
        return {
            k: {
                "name": v.name,
                "bandwidth_gbps": v.bandwidth_gbps,
                "latency_us": v.latency_us,
                "category": v.category,
                "description": v.description,
            }
            for k, v in INTERCONNECT_CATALOG.items()
        }

    @classmethod
    def simulate_ring_allreduce_steps(
        cls,
        world_size: int = 4,
        tensor_elements: int = 16,
    ) -> Dict[str, Any]:
        """Generates a pedagogical step-by-step trace of Ring All-Reduce across ranks.
        
        Divides tensor into N chunks.
        Phase 1: Scatter-Reduce (N-1 steps)
        Phase 2: All-Gather (N-1 steps)
        """
        N = world_size
        chunk_size = max(1, tensor_elements // N)

        # Initial synthetic tensor chunks per rank: rank i has chunk j with base value (i + 1) * 10 + j
        chunks_state: List[List[str]] = []
        for r in range(N):
            rank_chunks = [f"R{r}_C{c}" for c in range(N)]
            chunks_state.append(rank_chunks)

        steps_trace: List[Dict[str, Any]] = []

        # Initial step
        steps_trace.append({
            "step_index": 0,
            "phase": "Başlangıç (Initial State)",
            "description": f"Her GPU (Rank 0..{N-1}) kendi yerel gradyan tensörünü {N} eşit parçaya böler.",
            "transfers": [],
            "ranks_state": [list(row) for row in chunks_state]
        })

        # Phase 1: Scatter-Reduce (N - 1 steps)
        current_state = [list(row) for row in chunks_state]
        for step in range(N - 1):
            transfers = []
            new_state = [list(row) for row in current_state]
            for r in range(N):
                send_to = (r + 1) % N
                # In step k, rank r sends chunk (r - step) % N to rank (r + 1) % N
                chunk_idx = (r - step) % N
                transfers.append({
                    "from_rank": r,
                    "to_rank": send_to,
                    "chunk_index": chunk_idx,
                    "action": f"Rank {r} → Rank {send_to}: C{chunk_idx} parçasını gönderir ve toplar (Reduce)"
                })
                prev_val = current_state[send_to][chunk_idx]
                new_state[send_to][chunk_idx] = f"Σ({prev_val}+{r})"

            current_state = new_state
            steps_trace.append({
                "step_index": step + 1,
                "phase": f"Scatter-Reduce (Adım {step + 1}/{N - 1})",
                "description": f"Halka üzerinde komşu GPU'lara parçalar iletilir ve yerel gradyanlarla toplanır.",
                "transfers": transfers,
                "ranks_state": [list(row) for row in current_state]
            })

        # Phase 2: All-Gather (N - 1 steps)
        for step in range(N - 1):
            transfers = []
            new_state = [list(row) for row in current_state]
            for r in range(N):
                send_to = (r + 1) % N
                # In all-gather, rank sends the fully accumulated chunk it holds
                chunk_idx = (r - step + 1) % N
                transfers.append({
                    "from_rank": r,
                    "to_rank": send_to,
                    "chunk_index": chunk_idx,
                    "action": f"Rank {r} → Rank {send_to}: Tam toplanmış C{chunk_idx} parçasını yayınlar (All-Gather)"
                })
                new_state[send_to][chunk_idx] = f"R_ALL[C{chunk_idx}]"

            current_state = new_state
            steps_trace.append({
                "step_index": N - 1 + step + 1,
                "phase": f"All-Gather (Adım {step + 1}/{N - 1})",
                "description": f"Tam indirgenmiş gradyan parçaları halkanın tüm üyelerine dağıtılır.",
                "transfers": transfers,
                "ranks_state": [list(row) for row in current_state]
            })

        return {
            "world_size": N,
            "total_steps": 2 * (N - 1),
            "scatter_reduce_steps": N - 1,
            "all_gather_steps": N - 1,
            "steps_trace": steps_trace
        }

    @classmethod
    def calculate_communication_time(
        cls,
        data_size_mb: float,
        world_size: int,
        interconnect_key: str = "nvlink_3",
        primitive: str = "all_reduce",
    ) -> Dict[str, Any]:
        """Calculates precise transfer time, latency overhead, and throughput.
        
        Formulas:
        - All-Reduce (Ring): 2 * (N - 1) / N * DataSize
        - All-Gather / Reduce-Scatter: (N - 1) / N * DataSize
        - Broadcast: DataSize (Tree or Ring)
        """
        interconnect = INTERCONNECT_CATALOG.get(interconnect_key, INTERCONNECT_CATALOG["nvlink_3"])
        N = world_size
        size_bytes = data_size_mb * 1024 * 1024
        bw_bytes_per_sec = interconnect.bandwidth_gbps * 1e9
        latency_sec = interconnect.latency_us * 1e-6

        if primitive == "all_reduce":
            multiplier = 2.0 * ((N - 1) / N) if N > 1 else 0.0
            num_steps = 2 * (N - 1) if N > 1 else 0
        elif primitive in ("all_gather", "reduce_scatter"):
            multiplier = ((N - 1) / N) if N > 1 else 0.0
            num_steps = N - 1 if N > 1 else 0
        elif primitive == "broadcast":
            multiplier = 1.0 if N > 1 else 0.0
            num_steps = math.ceil(math.log2(N)) if N > 1 else 0
        else:  # P2P
            multiplier = 1.0
            num_steps = 1

        transferred_bytes = size_bytes * multiplier
        bus_transfer_time_sec = transferred_bytes / bw_bytes_per_sec if bw_bytes_per_sec > 0 else 0.0
        latency_overhead_sec = num_steps * latency_sec
        total_time_sec = bus_transfer_time_sec + latency_overhead_sec

        time_ms = round(total_time_sec * 1000.0, 3)
        bus_time_ms = round(bus_transfer_time_sec * 1000.0, 3)
        latency_ms = round(latency_overhead_sec * 1000.0, 3)

        effective_bandwidth_gbps = round((size_bytes / total_time_sec) / 1e9, 2) if total_time_sec > 0 else 0.0

        return {
            "primitive": primitive,
            "data_size_mb": data_size_mb,
            "world_size": world_size,
            "interconnect": interconnect.name,
            "category": interconnect.category,
            "peak_bandwidth_gbps": interconnect.bandwidth_gbps,
            "effective_bandwidth_gbps": effective_bandwidth_gbps,
            "transferred_volume_mb": round(transferred_bytes / (1024 * 1024), 2),
            "total_time_ms": time_ms,
            "transfer_time_ms": bus_time_ms,
            "latency_overhead_ms": latency_ms,
            "latency_percentage": round((latency_ms / time_ms * 100.0), 1) if time_ms > 0 else 0.0,
            "formula": f"T = {num_steps} × α + ({multiplier:.3f} × S / β)"
        }

    @classmethod
    def benchmark_interconnects_across_hardware(
        cls,
        data_size_mb: float = 1200.0,  # e.g., 300M model gradients ~ 600MB * 2
        world_size: int = 8,
    ) -> List[Dict[str, Any]]:
        """Runs side-by-side benchmark across all hardware interconnect standards."""
        results = []
        for key in INTERCONNECT_CATALOG.keys():
            res = cls.calculate_communication_time(
                data_size_mb=data_size_mb,
                world_size=world_size,
                interconnect_key=key,
                primitive="all_reduce"
            )
            results.append(res)
        # Sort from fastest to slowest
        results.sort(key=lambda x: x["total_time_ms"])
        return results
