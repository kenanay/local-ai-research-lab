"""Local AI Research Lab - Advanced Distributed AI Simulator
Bölüm 104 (Distributed AI Lab) & Faz 18:
- Context Parallelism (CP / Ring Attention / DeepSpeed Ulysses)
- Expert Parallelism (EP / Mixture of Experts MoE All-to-All Routing)
- Multi-Node 3D/4D Parallel Mesh (DP x TP x PP x CP) with Hierarchical Interconnects
- Distributed Strategy Decision Advisor (Bölüm 104 Flowchart)
"""

from dataclasses import dataclass
from typing import Dict, Any, List, Optional, Tuple
import math
from src.distributed.scaling_engine import ModelScaleConfig, ModelScalingEngine, SCALE_PRESETS


@dataclass
class RankMapping:
    global_rank: int
    node_id: int
    local_rank: int
    dp_rank: int
    tp_rank: int
    pp_rank: int
    cp_rank: int
    is_master: bool


class ContextParallelismSimulator:
    """Simulates Context Parallelism (CP) via Ring Attention and DeepSpeed Ulysses
    for ultra-long sequence lengths (32K to 1M tokens).
    """

    @classmethod
    def simulate_cp(
        cls,
        model_config: ModelScaleConfig,
        cp_size: int = 4,
        seq_len: int = 32768,
        batch_size: int = 1,
        precision: str = "bf16",
        algorithm: str = "ring_attention",  # "ring_attention" or "deepseek_ulysses"
    ) -> Dict[str, Any]:
        """Calculates memory distribution and communication volume for Context Parallelism.
        
        Args:
            model_config: Model scale specifications.
            cp_size: Number of GPUs across which sequence is divided.
            seq_len: Total context window sequence length.
            batch_size: Micro-batch size.
            precision: Data type ('fp32', 'bf16', 'fp16').
            algorithm: 'ring_attention' (Ring P2P KV exchange) or 'deepseek_ulysses' (All-to-All).
        """
        bytes_per_param = ModelScalingEngine.PRECISION_BYTES.get(precision.lower(), 2.0)
        local_seq_len = max(1, seq_len // cp_size)
        num_layers = model_config.num_layers
        hidden_dim = model_config.hidden_dim
        num_heads = model_config.num_heads
        head_dim = hidden_dim // max(1, num_heads)

        # Baseline single-GPU memory without CP:
        # Standard uncheckpointed activation memory scales quadratically with seq_len
        baseline_vram = ModelScalingEngine.estimate_vram(
            model_config,
            batch_size=batch_size,
            seq_len=seq_len,
            precision=precision,
            zero_stage=0,
            world_size=1
        )

        # With CP, each GPU only holds (seq_len / cp_size) activations
        # Activation memory is reduced linearly by cp_size!
        act_baseline_gb = baseline_vram["memory_breakdown_gb"]["activations"]
        act_sharded_gb = act_baseline_gb / cp_size

        weights_gb = baseline_vram["memory_breakdown_gb"]["weights"]
        grads_gb = baseline_vram["memory_breakdown_gb"]["gradients"]
        opt_gb = baseline_vram["memory_breakdown_gb"]["optimizer"]
        total_cp_vram_gb = weights_gb + grads_gb + opt_gb + act_sharded_gb + baseline_vram["memory_breakdown_gb"]["cuda_overhead"]

        # Communication Volume per layer:
        if algorithm == "ring_attention":
            # Ring Attention: During attention forward and backward, each GPU sends local K, V blocks
            # to its neighbor (cp_size - 1) times.
            # Comm volume per block: batch * local_seq_len * hidden_dim * bytes
            kv_block_bytes = batch_size * local_seq_len * hidden_dim * bytes_per_param * 2  # K and V
            comm_bytes_per_step = num_layers * 2 * (cp_size - 1) * kv_block_bytes  # fwd + bwd
            comm_primitive = "P2P Ring Send/Recv (Komşu GPU'lar arasında K-V blokları aktarılır)"
        else:
            # DeepSpeed Ulysses: Uses 2x All-to-All collectives per layer
            # All-to-All transposes [B, S/P, H, D] -> [B, S, H/P, D] before attention
            # and another All-to-All transposes back after attention.
            all_to_all_volume = 2 * batch_size * local_seq_len * hidden_dim * bytes_per_param
            comm_bytes_per_step = num_layers * 4 * all_to_all_volume  # fwd + bwd
            comm_primitive = "All-to-All Collective (Sequence ↔ Head eksen transpozesi)"

        comm_mb = comm_bytes_per_step / (1024 * 1024)

        return {
            "strategy": f"Context Parallelism ({algorithm.replace('_', ' ').title()}, CP={cp_size})",
            "acronym": f"CP-{cp_size}",
            "cp_size": cp_size,
            "algorithm": algorithm,
            "global_seq_len": seq_len,
            "local_seq_len_per_gpu": local_seq_len,
            "communication_primitive": comm_primitive,
            "comm_volume_per_step_mb": round(comm_mb, 2),
            "baseline_vram_single_gpu_gb": baseline_vram["memory_breakdown_gb"]["total"],
            "memory_per_gpu_gb": round(total_cp_vram_gb, 2),
            "activation_memory_saved_pct": round((1.0 - (1.0 / cp_size)) * 100.0, 1),
            "scaling_efficiency_pct": round(max(40.0, 96.0 - (cp_size * 2.5)), 1),
            "pros": [
                f"Dizilim boyutunu {seq_len} tokene çıkarırken GPU başına düşen aktivasyonu {cp_size} kat azaltır",
                "FlashAttention ile birleştirildiğinde 100K-1M token pencerelerini mümkün kılar",
                "Ring Attention, P2P iletişimi hesaplama arkasına tamamen gizleyebilir (overlap)"
            ],
            "cons": [
                f"Katman başına {cp_size - 1} adım KV aktarımı gerektirir",
                "Yüksek bant genişliğine sahip NVLink ara bağlantısı şarttır"
            ]
        }


class ExpertParallelismSimulator:
    """Simulates Expert Parallelism (EP) for Mixture-of-Experts (MoE) models
    (e.g. Mixtral 8x7B, DeepSeek-V2/V3).
    """

    @classmethod
    def simulate_moe_ep(
        cls,
        total_experts: int = 8,
        top_k: int = 2,
        ep_size: int = 4,
        tokens_per_batch: int = 4096,
        hidden_dim: int = 4096,
        moe_intermediate_dim: int = 14336,
        precision: str = "bf16",
        capacity_factor: float = 1.25,
    ) -> Dict[str, Any]:
        """Calculates MoE Expert Parallelism memory, token routing, and All-to-All communication.
        
        Args:
            total_experts: Total number of experts (E) in each MoE layer.
            top_k: Active experts chosen per token (e.g. 2 for Mixtral).
            ep_size: Number of GPUs across which experts are partitioned.
            tokens_per_batch: Total tokens processed in one step.
            hidden_dim: Model hidden representation size.
            moe_intermediate_dim: Expert FFN expansion size (typically ~3.5x hidden_dim).
            precision: Data type ('fp32', 'bf16', 'fp16').
            capacity_factor: Routing buffer multiplier (1.0 = strict, 1.25 = slack).
        """
        bytes_per_param = ModelScalingEngine.PRECISION_BYTES.get(precision.lower(), 2.0)
        experts_per_gpu = max(1, total_experts // ep_size)

        # Parameter count for one expert FFN (Gate + Up + Down projections):
        # Gate: hidden x intermediate, Up: hidden x intermediate, Down: intermediate x hidden
        params_per_expert = 3 * hidden_dim * moe_intermediate_dim
        weight_bytes_per_expert = params_per_expert * bytes_per_param
        weight_gb_per_expert = weight_bytes_per_expert / 1e9

        # Memory per GPU for experts:
        local_expert_weights_gb = experts_per_gpu * weight_gb_per_expert
        local_expert_optimizer_gb = local_expert_weights_gb * 4.0  # AdamW 16-bit params + 32-bit states (2x + 4x)
        total_expert_vram_gb = local_expert_weights_gb + local_expert_optimizer_gb

        # Routing and Token Dispatch:
        # Every token sends top_k activations to experts via All-to-All
        # Max capacity per expert = (tokens_per_batch / total_experts) * top_k * capacity_factor
        tokens_per_expert = math.ceil((tokens_per_batch / total_experts) * top_k * capacity_factor)

        # All-to-All Dispatch Communication:
        # 1. Dispatch All-to-All: Tokens sent to host GPUs of chosen experts
        # 2. Combine All-to-All: Expert outputs sent back to original token ranks
        # Total bytes per token routed: 2 * (top_k * hidden_dim * bytes_per_param)
        dispatch_bytes_per_layer = tokens_per_batch * top_k * hidden_dim * bytes_per_param
        combine_bytes_per_layer = dispatch_bytes_per_layer
        total_comm_bytes_per_layer = (dispatch_bytes_per_layer + combine_bytes_per_layer) * 2  # fwd + bwd

        comm_mb_per_layer = total_comm_bytes_per_layer / (1024 * 1024)

        # Load balancing efficiency:
        # If capacity factor is 1.0, token dropping may occur during load imbalance
        load_imbalance_risk = "DÜŞÜK" if capacity_factor >= 1.2 else ("ORTA" if capacity_factor >= 1.05 else "YÜKSEK (Token Dropping Riski)")

        return {
            "strategy": f"Expert Parallelism (MoE EP={ep_size}, Top-{top_k}/{total_experts})",
            "acronym": f"EP-{ep_size}",
            "total_experts": total_experts,
            "top_k_active_experts": top_k,
            "ep_size": ep_size,
            "experts_per_gpu": experts_per_gpu,
            "capacity_factor": capacity_factor,
            "tokens_per_expert_buffer": tokens_per_expert,
            "communication_primitive": "All-to-All (Token Dispatch) + All-to-All (Output Combine)",
            "comm_volume_per_layer_mb": round(comm_mb_per_layer, 2),
            "expert_vram_per_gpu_gb": round(total_expert_vram_gb, 2),
            "memory_saving_vs_all_experts_pct": round((1.0 - (1.0 / ep_size)) * 100.0, 1),
            "load_imbalance_risk": load_imbalance_risk,
            "pros": [
                f"{total_experts} uzman FFN katmanını {ep_size} GPU'ya paylaştırarak devasa MoE modellerini sığdırır",
                "Her token yalnızca en iyi k={top_k} uzman tarafından işlenir; parametre sayısı devasayken hesaplama ucuz kalır",
                "DeepSeek ve Mixtral tarzı Sparse MoE mimarilerinin temel omurgasıdır"
            ],
            "cons": [
                "Her MoE katmanında 2x All-to-All haberleşmesi gerektirir",
                "Uzmanlar arasında dengesiz yük dağılımı (Load Imbalance) oluşursa GPU'lar birbirini bekler"
            ]
        }


class MultiNodeOrchestrator:
    """Simulates multi-node GPU clusters, rank mappings, process groups,
    and 3D/4D Parallel Mesh (DP x TP x PP x CP) decomposition.
    """

    @classmethod
    def decompose_4d_mesh(
        cls,
        total_nodes: int = 2,
        gpus_per_node: int = 8,
        tp_size: int = 2,
        pp_size: int = 2,
        cp_size: int = 1,
        dp_size: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Decomposes a GPU cluster into a 4D parallel mesh.
        
        World Size = DP * TP * PP * CP = Total Nodes * GPUs per Node.
        """
        world_size = total_nodes * gpus_per_node

        # Automatically calculate DP size if not explicitly provided
        sub_product = tp_size * pp_size * cp_size
        if dp_size is None:
            if sub_product > 0 and world_size % sub_product == 0:
                calc_dp = world_size // sub_product
            else:
                calc_dp = max(1, world_size // max(1, sub_product))
        else:
            calc_dp = dp_size

        actual_mesh_product = calc_dp * tp_size * pp_size * cp_size
        is_valid_mesh = (actual_mesh_product == world_size)

        # Generate sample rank mappings (first 8 ranks for visualization)
        rank_table: List[RankMapping] = []
        for r in range(min(16, world_size)):
            node_id = r // gpus_per_node
            local_rank = r % gpus_per_node

            # 4D index decomposition:
            # global_rank = pp * (tp * cp * dp) + dp * (tp * cp) + cp * tp + tp_rank
            rem = r
            p_rank = rem // max(1, (tp_size * cp_size * calc_dp))
            rem = rem % max(1, (tp_size * cp_size * calc_dp))
            d_rank = rem // max(1, (tp_size * cp_size))
            rem = rem % max(1, (tp_size * cp_size))
            c_rank = rem // max(1, tp_size)
            t_rank = rem % max(1, tp_size)

            rank_table.append(RankMapping(
                global_rank=r,
                node_id=node_id,
                local_rank=local_rank,
                dp_rank=d_rank,
                tp_rank=t_rank,
                pp_rank=p_rank,
                cp_rank=c_rank,
                is_master=(r == 0)
            ))

        # Hierarchical interconnect diagnosis:
        # TP and CP must strictly stay within a single node (NVLink)!
        tp_cp_per_node = tp_size * cp_size
        is_nvlink_friendly = (tp_cp_per_node <= gpus_per_node)

        topology_notes = []
        if is_nvlink_friendly:
            topology_notes.append("Optimal Yerleşim: TP ve CP yüksek frekanslı işlemleri düğüm içi NVLink (900 GB/s) üzerinde kalmaktadır.")
        else:
            topology_notes.append("DİKKAT: TP veya CP boyutu düğüm sınırını aşıyor! Düğümler arası PCIe/InfiniBand üzerinden katman içi All-Reduce ciddi performans kaybına yol açar.")

        if calc_dp > 1:
            topology_notes.append(f"DP={calc_dp}: Gradyan senkronizasyonu InfiniBand / RoCE üzerinden geriye yayılım ile örtüştürülür.")
        if pp_size > 1:
            topology_notes.append(f"PP={pp_size}: Boru hattı sınırlarında komşu düğümlere P2P aktivasyon aktarımı yapılır.")

        return {
            "cluster_specs": {
                "total_nodes": total_nodes,
                "gpus_per_node": gpus_per_node,
                "total_gpus_world_size": world_size,
            },
            "parallel_4d_mesh": {
                "dp_size": calc_dp,
                "tp_size": tp_size,
                "pp_size": pp_size,
                "cp_size": cp_size,
                "total_mesh_size": actual_mesh_product,
                "is_valid_mesh": is_valid_mesh,
            },
            "is_nvlink_friendly": is_nvlink_friendly,
            "topology_notes": topology_notes,
            "sample_rank_mappings": [
                {
                    "global_rank": rm.global_rank,
                    "node_id": rm.node_id,
                    "local_rank": rm.local_rank,
                    "dp_rank": rm.dp_rank,
                    "tp_rank": rm.tp_rank,
                    "pp_rank": rm.pp_rank,
                    "cp_rank": rm.cp_rank,
                    "is_master": rm.is_master,
                }
                for rm in rank_table
            ],
            "pytorch_initialization_template": (
                "import torch.distributed as dist\n"
                "import os\n\n"
                "# PyTorch Multi-Node DDP / Megatron Başlatma:\n"
                "dist.init_process_group(\n"
                "    backend='nccl',\n"
                "    init_method='env://',\n"
                f"    world_size={world_size},\n"
                "    rank=int(os.environ['RANK'])\n"
                ")\n"
                f"torch.cuda.set_device(int(os.environ['LOCAL_RANK']))\n"
            )
        }


class DistributedDecisionAdvisor:
    """Implements the Bölüm 104 Distributed Strategy Decision Tree:
    Recommends single-GPU vs DDP vs FSDP vs TP vs PP vs CP vs MoE.
    """

    @classmethod
    def advise(
        cls,
        model_params_b: float = 7.0,
        seq_len: int = 2048,
        batch_size: int = 4,
        is_moe: bool = False,
        gpu_memory_gb: float = 24.0,
        num_gpus_available: int = 4,
    ) -> Dict[str, Any]:
        """Provides pedagogical recommendations based on model size, context, and available hardware."""
        # 1. Check if model fits on single GPU:
        # Full training requires approx 16x bytes per param in FP16 (weights 2, grads 2, opt 8, act 4)
        approx_single_gpu_vram_gb = model_params_b * 16.0 + 2.0

        if approx_single_gpu_vram_gb <= gpu_memory_gb and seq_len <= 4096 and not is_moe:
            decision_path = "Tek GPU'ya Sığıyor -> Basitlik ve Maksimum Hız"
            recommended_strategy = "Single GPU (veya hızlandırma için standart DDP)"
            rationale = (
                f"{model_params_b}B model yaklaşık {approx_single_gpu_vram_gb:.1f} GB VRAM gerektirir "
                f"ve seçilen {gpu_memory_gb} GB GPU belleğine sığmaktadır. "
                "Karmaşık model bölütleme tekniklerine gerek yoktur."
            )
        elif is_moe:
            decision_path = "Sparse MoE Mimarisi -> Expert Parallelism (EP)"
            recommended_strategy = "Expert Parallelism (EP) + DDP / FSDP"
            rationale = (
                "Model Sparse Mixture-of-Experts mimarisindedir. Uzman FFN'ler GPU'lar arasında "
                "bölünmeli ve token yönlendirmesi All-to-All ile yapılmalıdır."
            )
        elif seq_len >= 16384:
            decision_path = "Ultra Uzun Context (>16K) -> Context Parallelism (CP)"
            recommended_strategy = "Context Parallelism (Ring Attention) + FlashAttention"
            rationale = (
                f"{seq_len} token uzunluğundaki bağlam aktivasyonları tek GPU'yu patlatır. "
                "Dizilim ekseninde bölütleme (CP) şarttır."
            )
        elif model_params_b >= 30.0:
            decision_path = "Çok Büyük Kurumsal Model (30B+) -> 3D Hybrid Mesh"
            recommended_strategy = "3D Parallelism: TP (Düğüm İçi NVLink) + PP + FSDP/DP"
            rationale = (
                f"{model_params_b}B büyüklüğündeki modeller tek tip paralellikle eğitilemez. "
                "Düğüm içinde Tensor Parallel, katmanlar arasında Pipeline Parallel, kümeler arasında DP/FSDP birleştirilmelidir."
            )
        else:
            decision_path = "Orta Ölçekli Model (7B-14B) -> FSDP / ZeRO-3"
            recommended_strategy = "Fully Sharded Data Parallel (FSDP / ZeRO-3)"
            rationale = (
                f"{model_params_b}B model tek GPU'ya sığmamakta ancak {num_gpus_available}x GPU kümesinde "
                "FSDP parametre ve optimizer sharding sayesinde rahatlıkla eğitilebilir."
            )

        return {
            "model_params_b": model_params_b,
            "seq_len": seq_len,
            "gpu_memory_gb": gpu_memory_gb,
            "num_gpus_available": num_gpus_available,
            "approx_single_gpu_vram_gb": round(approx_single_gpu_vram_gb, 1),
            "decision_path": decision_path,
            "recommended_strategy": recommended_strategy,
            "rationale": rationale,
            "decision_flowchart": [
                "1. Model ve eğitim tek GPU'ya sığıyor mu? -> " + ("Evet (Tek GPU)" if approx_single_gpu_vram_gb <= gpu_memory_gb else "Hayır (Dağıtık Gerekiyor)"),
                "2. Model MoE mi? -> " + ("Evet (Expert Parallelism seçildi)" if is_moe else "Hayır (Dense Model)"),
                "3. Sequence Length > 16K mı? -> " + ("Evet (Context Parallelism seçildi)" if seq_len >= 16384 else "Hayır"),
                "4. Model > 30B mi? -> " + ("Evet (3D Hybrid Mesh TP+PP+DP)" if model_params_b >= 30.0 else "Hayır (FSDP ZeRO-3)"),
            ]
        }
