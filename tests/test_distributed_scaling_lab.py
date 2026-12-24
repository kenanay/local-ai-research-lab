"""Unit Tests for Faz 13: Scaling & Distributed Training Lab
Verifies Model Parameter Scaling, VRAM Estimation, Parallel Strategies (DDP, FSDP, TP, PP),
Collective Communication (Ring All-Reduce), and Systems Roofline Analysis.
"""

import pytest
from src.distributed import (
    ModelScaleConfig,
    ModelScalingEngine,
    SCALE_PRESETS,
    ParallelStrategySimulator,
    CollectiveCommunicationSimulator,
    INTERCONNECT_CATALOG,
    RankMapping,
    ContextParallelismSimulator,
    ExpertParallelismSimulator,
    MultiNodeOrchestrator,
    DistributedDecisionAdvisor,
)
from src.systems import (
    SystemsBottleneckAnalyzer,
    HARDWARE_PROFILES,
)


def test_model_scaling_engine_presets_and_breakdown():
    """Verify presets generation and exact architectural parameter breakdown."""
    presets = ModelScalingEngine.get_presets()
    assert "10M" in presets
    assert "50M" in presets
    assert "100M" in presets
    assert "300M" in presets
    assert "1B" in presets

    # Test 100M parameter breakdown
    config_100m = SCALE_PRESETS["100M"]
    breakdown = ModelScalingEngine.calculate_parameter_breakdown(config_100m)
    
    assert breakdown["total_params"] > 50_000_000
    assert breakdown["total_params"] < 250_000_000
    assert breakdown["embeddings"]["total"] > 0
    assert breakdown["attention"]["total"] > 0
    assert breakdown["ffn"]["total"] > 0
    assert breakdown["layer_norms"]["total"] > 0
    assert breakdown["flops"]["train_step_per_token"] > breakdown["flops"]["forward_per_token"]
    assert breakdown["flops"]["train_step_per_token"] == 6 * breakdown["total_params"]

    # Verify 1B has significantly more parameters than 300M
    breakdown_1b = ModelScalingEngine.calculate_parameter_breakdown(SCALE_PRESETS["1B"])
    breakdown_300m = ModelScalingEngine.calculate_parameter_breakdown(SCALE_PRESETS["300M"])
    assert breakdown_1b["total_params"] > breakdown_300m["total_params"]
    assert breakdown_1b["total_params_million"] > 800.0


def test_vram_estimation_precisions_and_checkpoints():
    """Verify VRAM estimation across precisions, optimizers, and gradient checkpointing."""
    config_300m = SCALE_PRESETS["300M"]

    # BF16 Training with AdamW
    vram_bf16 = ModelScalingEngine.estimate_vram(
        config_300m,
        batch_size=4,
        seq_len=2048,
        precision="bf16",
        optimizer="adamw",
        gradient_checkpointing=False,
    )
    assert vram_bf16["memory_breakdown_gb"]["weights"] > 0
    assert vram_bf16["memory_breakdown_gb"]["gradients"] > 0
    assert vram_bf16["memory_breakdown_gb"]["optimizer"] > 0
    assert vram_bf16["hardware_recommendation"]["min_vram_gb"] > 0

    # FP32 Training should use twice as much weight & gradient memory as FP16
    vram_fp32 = ModelScalingEngine.estimate_vram(
        config_300m,
        batch_size=4,
        seq_len=2048,
        precision="fp32",
        optimizer="adamw",
        gradient_checkpointing=False,
    )
    assert vram_fp32["memory_breakdown_gb"]["weights"] > vram_bf16["memory_breakdown_gb"]["weights"]

    # Gradient Checkpointing should significantly reduce activation memory
    vram_ckpt = ModelScalingEngine.estimate_vram(
        config_300m,
        batch_size=4,
        seq_len=2048,
        precision="bf16",
        optimizer="adamw",
        gradient_checkpointing=True,
    )
    assert vram_ckpt["memory_breakdown_gb"]["activations"] < vram_bf16["memory_breakdown_gb"]["activations"]

    # Inference mode (no optimizer, no gradients, with KV Cache)
    vram_infer = ModelScalingEngine.estimate_vram(
        config_300m,
        batch_size=2,
        seq_len=1024,
        precision="bf16",
        optimizer="none",
    )
    assert vram_infer["memory_breakdown_gb"]["gradients"] == 0.0
    assert vram_infer["memory_breakdown_gb"]["optimizer"] == 0.0
    assert vram_infer["memory_breakdown_gb"]["kv_cache"] > 0.0


def test_parallel_strategies_ddp_fsdp_tp_pp():
    """Verify DDP, FSDP (ZeRO 1/2/3), Tensor Parallel, and Pipeline Parallel models."""
    config_300m = SCALE_PRESETS["300M"]

    # 1. DDP Simulation
    ddp = ParallelStrategySimulator.simulate_ddp(config_300m, world_size=4, global_batch_size=32)
    assert ddp["acronym"] == "DDP"
    assert ddp["comm_volume_per_step_mb"] > 0
    assert ddp["micro_batch_per_gpu"] == 8

    # 2. ZeRO / FSDP Stages
    z1 = ParallelStrategySimulator.simulate_zero_fsdp(config_300m, stage=1, world_size=4)
    z2 = ParallelStrategySimulator.simulate_zero_fsdp(config_300m, stage=2, world_size=4)
    z3 = ParallelStrategySimulator.simulate_zero_fsdp(config_300m, stage=3, world_size=4)

    # In ZeRO-3, per-GPU memory is strictly less than DDP
    assert z3["memory_per_gpu_gb"] < ddp["memory_per_gpu_gb"]
    assert z3["comm_volume_per_step_mb"] > ddp["comm_volume_per_step_mb"]  # 1.5x comm overhead

    # 3. Tensor Parallelism
    tp = ParallelStrategySimulator.simulate_tensor_parallelism(config_300m, tp_size=2)
    assert tp["tp_size"] == 2
    assert tp["memory_breakdown"]["weights"] < ddp["memory_breakdown"]["weights"]

    # 4. Pipeline Parallelism
    pp = ParallelStrategySimulator.simulate_pipeline_parallelism(config_300m, pp_stages=4, num_micro_batches=16)
    assert pp["pp_stages"] == 4
    assert pp["pipeline_bubble_pct"] == round(((4 - 1) / 16) * 100, 1)

    # 5. Full comparison
    matrix = ParallelStrategySimulator.compare_all_strategies(model_name="300M", num_gpus=4)
    assert len(matrix) == 6


def test_collective_communication_ring_trace_and_time():
    """Verify Ring All-Reduce step execution and interconnect calculations."""
    trace = CollectiveCommunicationSimulator.simulate_ring_allreduce_steps(world_size=4, tensor_elements=16)
    assert trace["world_size"] == 4
    assert trace["total_steps"] == 2 * (4 - 1)  # 6 steps
    assert len(trace["steps_trace"]) == 7       # initial + 6 steps

    # Phase checks
    assert "Scatter-Reduce" in trace["steps_trace"][1]["phase"]
    assert "All-Gather" in trace["steps_trace"][4]["phase"]

    # Communication Time Calculation
    comm_nvlink = CollectiveCommunicationSimulator.calculate_communication_time(
        data_size_mb=600.0,
        world_size=8,
        interconnect_key="nvlink_3",
        primitive="all_reduce"
    )
    assert comm_nvlink["total_time_ms"] > 0
    assert comm_nvlink["peak_bandwidth_gbps"] == 600.0

    comm_pcie = CollectiveCommunicationSimulator.calculate_communication_time(
        data_size_mb=600.0,
        world_size=8,
        interconnect_key="pcie_gen4",
        primitive="all_reduce"
    )
    # NVLink is significantly faster than PCIe Gen4
    assert comm_nvlink["total_time_ms"] < comm_pcie["total_time_ms"]

    # Benchmark across all interconnects
    bench = CollectiveCommunicationSimulator.benchmark_interconnects_across_hardware(data_size_mb=600.0, world_size=8)
    assert len(bench) == len(INTERCONNECT_CATALOG)
    # Fastest should be H100 NVLink 4
    assert bench[0]["interconnect"] == INTERCONNECT_CATALOG["nvlink_4"].name


def test_systems_bottleneck_and_roofline():
    """Verify Roofline model arithmetic intensity and Pinned memory transfer."""
    catalog = SystemsBottleneckAnalyzer.get_hardware_catalog()
    assert "a100_80gb" in catalog
    assert "rtx_4090" in catalog
    assert catalog["a100_80gb"]["ridge_point"] > 0

    # Profile standard Transformer layers on A100
    layers = SystemsBottleneckAnalyzer.analyze_standard_transformer_layers(
        batch_size=4,
        seq_len=2048,
        hidden_dim=1024,
        hardware_key="a100_80gb"
    )
    assert len(layers) == 5

    # GEMM should be compute bound or close, LayerNorm/Softmax must be memory bound
    gemm = next(l for l in layers if "QKV" in l["operation"])
    layernorm = next(l for l in layers if "LayerNorm" in l["operation"])
    softmax = next(l for l in layers if "Softmax" in l["operation"])

    assert layernorm["is_memory_bound"] is True
    assert softmax["is_memory_bound"] is True
    assert gemm["arithmetic_intensity_flops_per_byte"] > layernorm["arithmetic_intensity_flops_per_byte"]

    # Pinned vs Paged Memory
    pinned = SystemsBottleneckAnalyzer.evaluate_pinned_memory_transfer(tensor_size_mb=512.0, is_pinned=True)
    paged = SystemsBottleneckAnalyzer.evaluate_pinned_memory_transfer(tensor_size_mb=512.0, is_pinned=False)

    assert pinned["async_cuda_transfer_supported"] is True
    assert paged["async_cuda_transfer_supported"] is False
    assert pinned["total_latency_ms"] < paged["total_latency_ms"]
    assert pinned["speedup_factor"] > 1.0


def test_context_parallelism_simulation():
    """Verify Context Parallelism sequence sharding and communication."""
    config_300m = SCALE_PRESETS["300M"]

    # Ring Attention CP
    res_ring = ContextParallelismSimulator.simulate_cp(
        model_config=config_300m,
        cp_size=4,
        seq_len=32768,
        batch_size=1,
        precision="bf16",
        algorithm="ring_attention",
    )
    assert res_ring["cp_size"] == 4
    assert res_ring["local_seq_len_per_gpu"] == 32768 // 4
    assert "Ring" in res_ring["communication_primitive"]
    assert res_ring["comm_volume_per_step_mb"] > 0
    assert res_ring["activation_memory_saved_pct"] == 75.0
    assert res_ring["memory_per_gpu_gb"] < res_ring["baseline_vram_single_gpu_gb"]
    assert len(res_ring["pros"]) > 0
    assert len(res_ring["cons"]) > 0

    # DeepSpeed Ulysses CP
    res_ulysses = ContextParallelismSimulator.simulate_cp(
        model_config=config_300m,
        cp_size=4,
        seq_len=32768,
        batch_size=1,
        precision="bf16",
        algorithm="deepseek_ulysses",
    )
    assert res_ulysses["algorithm"] == "deepseek_ulysses"
    assert "All-to-All" in res_ulysses["communication_primitive"]
    assert res_ulysses["comm_volume_per_step_mb"] > 0


def test_expert_parallelism_moe_simulation():
    """Verify MoE Expert Parallelism memory, capacity, and All-to-All dispatch."""
    moe = ExpertParallelismSimulator.simulate_moe_ep(
        total_experts=8,
        top_k=2,
        ep_size=4,
        tokens_per_batch=4096,
        hidden_dim=4096,
        moe_intermediate_dim=14336,
        precision="bf16",
        capacity_factor=1.25,
    )
    assert moe["total_experts"] == 8
    assert moe["top_k_active_experts"] == 2
    assert moe["ep_size"] == 4
    assert moe["experts_per_gpu"] == 2
    assert moe["expert_vram_per_gpu_gb"] > 0
    assert moe["comm_volume_per_layer_mb"] > 0
    assert "All-to-All" in moe["communication_primitive"]
    assert moe["memory_saving_vs_all_experts_pct"] == 75.0
    assert moe["load_imbalance_risk"] == "DÜŞÜK"

    # Test load imbalance with capacity factor < 1.05
    moe_tight = ExpertParallelismSimulator.simulate_moe_ep(
        total_experts=8,
        top_k=2,
        ep_size=4,
        capacity_factor=1.0,
    )
    assert "YÜKSEK" in moe_tight["load_imbalance_risk"]


def test_multi_node_4d_mesh_decomposition():
    """Verify 4D parallel mesh decomposition, rank mapping, and interconnect awareness."""
    # 2 nodes x 8 GPUs = 16 GPUs, TP=2, PP=2, CP=1 -> DP=4
    mesh = MultiNodeOrchestrator.decompose_4d_mesh(
        total_nodes=2,
        gpus_per_node=8,
        tp_size=2,
        pp_size=2,
        cp_size=1,
    )
    assert mesh["cluster_specs"]["total_gpus_world_size"] == 16
    assert mesh["parallel_4d_mesh"]["dp_size"] == 4
    assert mesh["parallel_4d_mesh"]["is_valid_mesh"] is True
    assert mesh["is_nvlink_friendly"] is True
    assert len(mesh["sample_rank_mappings"]) == 16
    assert mesh["sample_rank_mappings"][0]["is_master"] is True
    assert mesh["sample_rank_mappings"][0]["global_rank"] == 0
    assert "dist.init_process_group" in mesh["pytorch_initialization_template"]

    # Test exceeding node size (TP=8, CP=2 -> 16 > 8 GPUs per node)
    mesh_exceed = MultiNodeOrchestrator.decompose_4d_mesh(
        total_nodes=4,
        gpus_per_node=8,
        tp_size=8,
        pp_size=1,
        cp_size=2,
        dp_size=2,
    )
    assert mesh_exceed["is_nvlink_friendly"] is False
    assert any("DİKKAT" in note for note in mesh_exceed["topology_notes"])


def test_distributed_decision_advisor():
    """Verify pedagogical decision tree logic across model sizes and topologies."""
    # 1. Fits single GPU (e.g. 0.5B model on 24GB GPU)
    adv_small = DistributedDecisionAdvisor.advise(
        model_params_b=0.5,
        seq_len=2048,
        is_moe=False,
        gpu_memory_gb=24.0,
        num_gpus_available=1,
    )
    assert "Tek GPU" in adv_small["decision_path"]

    # 2. MoE model
    adv_moe = DistributedDecisionAdvisor.advise(
        model_params_b=8.0,
        seq_len=2048,
        is_moe=True,
        gpu_memory_gb=24.0,
        num_gpus_available=4,
    )
    assert "MoE" in adv_moe["decision_path"]
    assert "Expert Parallelism" in adv_moe["recommended_strategy"]

    # 3. Long context (>16K)
    adv_cp = DistributedDecisionAdvisor.advise(
        model_params_b=7.0,
        seq_len=32768,
        is_moe=False,
        gpu_memory_gb=24.0,
        num_gpus_available=4,
    )
    assert "Context Parallelism" in adv_cp["decision_path"]

    # 4. Large enterprise model (30B+)
    adv_large = DistributedDecisionAdvisor.advise(
        model_params_b=70.0,
        seq_len=4096,
        is_moe=False,
        gpu_memory_gb=80.0,
        num_gpus_available=8,
    )
    assert "3D Hybrid Mesh" in adv_large["decision_path"]

    # 5. Medium model (7B - 14B) on cluster
    adv_mid = DistributedDecisionAdvisor.advise(
        model_params_b=14.0,
        seq_len=4096,
        is_moe=False,
        gpu_memory_gb=24.0,
        num_gpus_available=4,
    )
    assert "FSDP" in adv_mid["recommended_strategy"]
