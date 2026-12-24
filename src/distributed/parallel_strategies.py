"""Local AI Research Lab - Distributed Parallelism Strategies Simulator
Bölüm 42, 44, 91 & 102: Data Parallel (DDP), ZeRO / FSDP (Stages 1, 2, 3),
Tensor Parallelism (Megatron-LM), Pipeline Parallelism (1F1B), and 3D Hybrid Mesh.
"""

from dataclasses import dataclass
from typing import Dict, Any, List, Optional
import math
from src.distributed.scaling_engine import ModelScaleConfig, ModelScalingEngine, SCALE_PRESETS


@dataclass
class GPUClusterConfig:
    num_nodes: int = 1
    gpus_per_node: int = 4
    gpu_type: str = "A100-SXM4-80GB"
    gpu_memory_gb: float = 80.0
    inter_gpu_bandwidth_gbps: float = 600.0  # NVLink (GB/s)
    inter_node_bandwidth_gbps: float = 25.0   # InfiniBand / RoCE (GB/s)

    @property
    def total_gpus(self) -> int:
        return self.num_nodes * self.gpus_per_node


class ParallelStrategySimulator:
    """Simulates distributed training strategies, memory sharding profiles,
    communication overhead, and pipeline bubble penalties.
    """

    @classmethod
    def simulate_ddp(
        cls,
        model_config: ModelScaleConfig,
        world_size: int = 4,
        global_batch_size: int = 32,
        seq_len: int = 2048,
        precision: str = "bf16",
    ) -> Dict[str, Any]:
        """Distributed Data Parallel (DDP) Simulation."""
        micro_batch = max(1, global_batch_size // world_size)
        vram = ModelScalingEngine.estimate_vram(
            model_config,
            batch_size=micro_batch,
            seq_len=seq_len,
            precision=precision,
            zero_stage=0,
            world_size=world_size
        )

        P = vram["total_params"]
        bytes_per_param = ModelScalingEngine.PRECISION_BYTES.get(precision.lower(), 2.0)
        grad_bytes = P * bytes_per_param

        # Ring All-Reduce communication volume per step: 2 * (N - 1) / N * Gradient_Bytes
        ring_comm_bytes = 2.0 * ((world_size - 1) / world_size) * grad_bytes

        return {
            "strategy": "Distributed Data Parallel (DDP)",
            "acronym": "DDP",
            "world_size": world_size,
            "global_batch_size": global_batch_size,
            "micro_batch_per_gpu": micro_batch,
            "sharded_components": "Yalnızca Veri (Batch) parçalanır; Model, Gradients ve Optimizer her GPU'da kopyalanır (replicated).",
            "communication_primitive": "All-Reduce (Geri yayılım sırasında gradyanları senkronize eder)",
            "comm_volume_per_step_mb": round(ring_comm_bytes / (1024 * 1024), 2),
            "memory_per_gpu_gb": vram["memory_breakdown_gb"]["total"],
            "memory_breakdown": vram["memory_breakdown_gb"],
            "pipeline_bubble_pct": 0.0,
            "scaling_efficiency_pct": round(max(50.0, 100.0 - (world_size * 1.5)), 1),
            "pros": [
                "Uygulaması en kolay ve en kararlı dağıtık stratejidir",
                "Model GPU'ya sığdığı sürece yüksek verim (throughput) sunar",
                "Haberleşme ile hesaplama geriye yayılım sırasında örtüştürülür (overlap)"
            ],
            "cons": [
                "Büyük modellerde (300M+) tüm model parametreleri ve AdamW durumları tek GPU'ya sığmalıdır",
                "Bellek fazlalığı (redundancy) yüksektir: N adet kopya tutulur"
            ]
        }

    @classmethod
    def simulate_zero_fsdp(
        cls,
        model_config: ModelScaleConfig,
        stage: int = 3,
        world_size: int = 4,
        global_batch_size: int = 32,
        seq_len: int = 2048,
        precision: str = "bf16",
    ) -> Dict[str, Any]:
        """ZeRO / FSDP (Fully Sharded Data Parallel) Simulation for Stages 1, 2, 3."""
        micro_batch = max(1, global_batch_size // world_size)
        vram = ModelScalingEngine.estimate_vram(
            model_config,
            batch_size=micro_batch,
            seq_len=seq_len,
            precision=precision,
            zero_stage=stage,
            world_size=world_size
        )

        P = vram["total_params"]
        bytes_per_param = ModelScalingEngine.PRECISION_BYTES.get(precision.lower(), 2.0)
        model_bytes = P * bytes_per_param

        if stage == 1:
            name = "ZeRO-1 (Optimizer State Sharding)"
            sharded = "Yalnızca Optimizer Durumları (AdamW momentum & variance) GPU'lar arasında eşit bölünür."
            comm_desc = "Standard DDP ile aynı (All-Reduce gradients). Ek haberleşme maliyeti yoktur."
            comm_multiplier = 1.0
        elif stage == 2:
            name = "ZeRO-2 (Gradient + Optimizer Sharding)"
            sharded = "Gradyanlar ve Optimizer Durumları parçalanır. Her GPU sadece kendi parametre diliminin gradyanını saklar."
            comm_desc = "Geriye yayılımda All-Reduce yerine Reduce-Scatter kullanılır. Haberleşme hacmi DDP ile aynıdır."
            comm_multiplier = 1.0
        else:
            name = "ZeRO-3 / FSDP (Full Parameter Sharding)"
            sharded = "Parametreler, Gradyanlar ve Optimizer Durumları tamamen parçalanır. Her GPU modelin 1/N'ini saklar."
            comm_desc = "Her katman forward ve backward geçişinde All-Gather ile parametreleri toplar, hesaplar ve anında serbest bırakır. %50 ek haberleşme maliyeti vardır (1.5x DDP)."
            comm_multiplier = 1.5

        base_comm_bytes = 2.0 * ((world_size - 1) / world_size) * model_bytes
        total_comm_bytes = base_comm_bytes * comm_multiplier

        return {
            "strategy": name,
            "acronym": f"ZeRO-{stage}" if stage < 3 else "FSDP (ZeRO-3)",
            "zero_stage": stage,
            "world_size": world_size,
            "global_batch_size": global_batch_size,
            "micro_batch_per_gpu": micro_batch,
            "sharded_components": sharded,
            "communication_primitive": "Reduce-Scatter + All-Gather" if stage == 3 else "All-Reduce",
            "comm_volume_per_step_mb": round(total_comm_bytes / (1024 * 1024), 2),
            "memory_per_gpu_gb": vram["memory_breakdown_gb"]["total"],
            "memory_breakdown": vram["memory_breakdown_gb"],
            "pipeline_bubble_pct": 0.0,
            "scaling_efficiency_pct": round(max(40.0, 100.0 - (world_size * 2.2 * (stage / 2))), 1),
            "memory_saving_factor": f"{world_size}x" if stage == 3 else f"~{min(world_size, 4)}x",
            "pros": [
                f"{world_size} GPU ile model bellek kullanımını dramatik şekilde düşürür",
                "Tek bir GPU'ya sığmayan 300M veya 1B gibi modellerin eğitilmesini sağlar",
                "ZeRO-Offload ile parametreler sistem RAM'ine kaydırılabilir"
            ],
            "cons": [
                "ZeRO-3'te her katmanda parametreleri anlık çekmek (All-Gather) yüksek bant genişliği gerektirir",
                "Yavaş ağlarda (örn: gigabit ethernet) iletişim darboğazı oluşabilir"
            ]
        }

    @classmethod
    def simulate_tensor_parallelism(
        cls,
        model_config: ModelScaleConfig,
        tp_size: int = 2,
        global_batch_size: int = 16,
        seq_len: int = 2048,
        precision: str = "bf16",
    ) -> Dict[str, Any]:
        """Tensor Parallelism (Megatron-LM Style) Simulation."""
        # Megatron splits attention heads and MLP hidden dimensions
        vram = ModelScalingEngine.estimate_vram(
            model_config,
            batch_size=global_batch_size,
            seq_len=seq_len,
            precision=precision,
            zero_stage=0,
            world_size=1
        )

        # TP divides weights, gradients, optimizer by tp_size
        bytes_per_param = ModelScalingEngine.PRECISION_BYTES.get(precision.lower(), 2.0)
        P = vram["total_params"]
        weights_gb = (vram["memory_breakdown_gb"]["weights"]) / tp_size
        grads_gb = (vram["memory_breakdown_gb"]["gradients"]) / tp_size
        opt_gb = (vram["memory_breakdown_gb"]["optimizer"]) / tp_size
        # Activations are partly sharded
        act_gb = (vram["memory_breakdown_gb"]["activations"]) / math.sqrt(tp_size)
        total_gb = weights_gb + grads_gb + opt_gb + act_gb + vram["memory_breakdown_gb"]["cuda_overhead"]

        # Comm per Transformer block: 2 All-Reduces in forward, 2 in backward
        # Data size per All-Reduce: B * S * d * bytes
        L = model_config.num_layers
        d = model_config.hidden_dim
        B = global_batch_size
        S = seq_len
        bytes_act = bytes_per_param

        all_reduce_size = B * S * d * bytes_act
        comm_bytes_per_step = 4 * L * (2 * ((tp_size - 1) / tp_size) * all_reduce_size)

        return {
            "strategy": f"Tensor Parallelism (Megatron-LM, TP={tp_size})",
            "acronym": f"TP-{tp_size}",
            "tp_size": tp_size,
            "world_size": tp_size,
            "global_batch_size": global_batch_size,
            "micro_batch_per_gpu": global_batch_size,
            "sharded_components": "Her matris çarpımı parçalanır: Column Parallel (QKV, MLP Gate/Up) ve Row Parallel (Output, MLP Down).",
            "communication_primitive": "Her Transformer katmanında 2x All-Reduce (Forward) + 2x All-Reduce (Backward)",
            "comm_volume_per_step_mb": round(comm_bytes_per_step / (1024 * 1024), 2),
            "memory_per_gpu_gb": round(total_gb, 2),
            "memory_breakdown": {
                "weights": round(weights_gb, 2),
                "gradients": round(grads_gb, 2),
                "optimizer": round(opt_gb, 2),
                "activations": round(act_gb, 2),
                "cuda_overhead": vram["memory_breakdown_gb"]["cuda_overhead"],
                "total": round(total_gb, 2),
            },
            "pipeline_bubble_pct": 0.0,
            "scaling_efficiency_pct": round(max(30.0, 95.0 - (tp_size * 5.0)), 1),
            "pros": [
                "Büyük katman matrislerini parçalayarak tek modelin VRAM ayak izini azaltır",
                "Batch size 1 iken bile paralelleştirme sağlar (özellikle LLM çıkarımında/inference çok popülerdir)"
            ],
            "cons": [
                "Çok yüksek frekansta haberleşme gerektirir (katman içi All-Reduce)",
                "Düğümler arası yavaş ağlarda çalışmaz; yalnızca ultra hızlı NVLink üzerinde uygulanmalıdır"
            ]
        }

    @classmethod
    def simulate_pipeline_parallelism(
        cls,
        model_config: ModelScaleConfig,
        pp_stages: int = 4,
        num_micro_batches: int = 16,
        global_batch_size: int = 32,
        seq_len: int = 2048,
        precision: str = "bf16",
    ) -> Dict[str, Any]:
        """Pipeline Parallelism (GPipe / 1F1B) Simulation."""
        layers_per_stage = max(1, model_config.num_layers // pp_stages)
        micro_batch = max(1, global_batch_size // num_micro_batches)

        # Bubble ratio calculation: F_bubble = (p - 1) / m
        # where p = pp_stages, m = num_micro_batches
        bubble_fraction = (pp_stages - 1) / num_micro_batches
        bubble_pct = round(bubble_fraction * 100, 1)

        vram = ModelScalingEngine.estimate_vram(
            model_config,
            batch_size=micro_batch,
            seq_len=seq_len,
            precision=precision,
            zero_stage=0,
            world_size=1
        )

        # Weights, Gradients, and Optimizer are divided by pp_stages
        weights_gb = vram["memory_breakdown_gb"]["weights"] / pp_stages
        grads_gb = vram["memory_breakdown_gb"]["gradients"] / pp_stages
        opt_gb = vram["memory_breakdown_gb"]["optimizer"] / pp_stages
        # In 1F1B, max micro-batches stored in memory is ~ pp_stages
        act_gb = (vram["memory_breakdown_gb"]["activations"] / pp_stages) * min(pp_stages, num_micro_batches)
        total_gb = weights_gb + grads_gb + opt_gb + act_gb + vram["memory_breakdown_gb"]["cuda_overhead"]

        # Communication between adjacent stages: Point-to-Point (P2P) send/recv of boundary activations
        d = model_config.hidden_dim
        bytes_act = ModelScalingEngine.PRECISION_BYTES.get(precision.lower(), 2.0)
        p2p_bytes = global_batch_size * seq_len * d * bytes_act * 2  # forward + backward

        return {
            "strategy": f"Pipeline Parallelism (1F1B, PP={pp_stages})",
            "acronym": f"PP-{pp_stages}",
            "pp_stages": pp_stages,
            "num_micro_batches": num_micro_batches,
            "layers_per_stage": layers_per_stage,
            "global_batch_size": global_batch_size,
            "micro_batch_size": micro_batch,
            "sharded_components": f"Katmanlar sıralı bölümlere ayrılır: Her GPU {layers_per_stage} katmandan sorumludur.",
            "communication_primitive": "Noktadan-Noktaya (P2P Send / Recv) sınır aktivasyon aktarımı",
            "comm_volume_per_step_mb": round(p2p_bytes / (1024 * 1024), 2),
            "memory_per_gpu_gb": round(total_gb, 2),
            "memory_breakdown": {
                "weights": round(weights_gb, 2),
                "gradients": round(grads_gb, 2),
                "optimizer": round(opt_gb, 2),
                "activations": round(act_gb, 2),
                "cuda_overhead": vram["memory_breakdown_gb"]["cuda_overhead"],
                "total": round(total_gb, 2),
            },
            "pipeline_bubble_pct": bubble_pct,
            "scaling_efficiency_pct": round(max(30.0, 100.0 - bubble_pct), 1),
            "pros": [
                "Yalnızca komşu GPU'lar arasında P2P aktivasyon aktarılır; ağ bant genişliği ihtiyacı düşüktür",
                "Çok düğümlü (multi-node) kümelerde düğümler arası sınırlar için idealdir"
            ],
            "cons": [
                f"Boru hattı balonu (Pipeline Bubble): GPU'lar zamanın %{bubble_pct}'sinde boşta bekler",
                "Gereken mikro-batch sayısını artırmak balonu küçültür fakat bellek baskısını artırır"
            ]
        }

    @classmethod
    def compare_all_strategies(
        cls,
        model_name: str = "300M",
        num_gpus: int = 4,
        global_batch: int = 32,
        seq_len: int = 2048,
        precision: str = "bf16",
    ) -> List[Dict[str, Any]]:
        """Generates comprehensive comparison matrix across all parallel strategies."""
        config = SCALE_PRESETS.get(model_name, SCALE_PRESETS["300M"])
        results = [
            cls.simulate_ddp(config, world_size=num_gpus, global_batch_size=global_batch, seq_len=seq_len, precision=precision),
            cls.simulate_zero_fsdp(config, stage=1, world_size=num_gpus, global_batch_size=global_batch, seq_len=seq_len, precision=precision),
            cls.simulate_zero_fsdp(config, stage=2, world_size=num_gpus, global_batch_size=global_batch, seq_len=seq_len, precision=precision),
            cls.simulate_zero_fsdp(config, stage=3, world_size=num_gpus, global_batch_size=global_batch, seq_len=seq_len, precision=precision),
            cls.simulate_tensor_parallelism(config, tp_size=min(num_gpus, 4), global_batch_size=global_batch, seq_len=seq_len, precision=precision),
            cls.simulate_pipeline_parallelism(config, pp_stages=min(num_gpus, 4), num_micro_batches=16, global_batch_size=global_batch, seq_len=seq_len, precision=precision),
        ]
        return results
