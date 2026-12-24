"""Local AI Research Lab - Faz 17: Systems & Simulation Lab Tests
Comprehensive unit tests covering:
- Bölüm 102: CPU/GPU Memory Path Dataflow (Pinned DMA, Async Streams, Apple Unified)
- Bölüm 103.1: VRAM Memory Simulator (Weights, Gradients, Optimizer, Checkpointing, KV Cache)
- Bölüm 103.2: Attention Complexity Simulator (Standard O(N^2) vs FlashAttention vs Linear)
- Bölüm 103.3: Quantization Simulator (FP32 to INT4/NF4, SQNR, Bandwidth Speedup)
- Bölüm 103.4: RAG Retrieval Tradeoff Simulator (Chunking, Index Memory, Context Budget)
- Bölüm 103.5: Training Scale & Chinchilla Laws Simulator (C=6ND, Cluster Durations, MFU)
"""

import pytest
import math
from src.systems.memory_path import MemoryPathSimulator, MEMORY_TIERS
from src.simulators.vram_simulator import VRAMMemorySimulator
from src.simulators.attention_complexity import AttentionComplexitySimulator
from src.simulators.quantization_sim import QuantizationSimulator, NUMERIC_FORMATS
from src.simulators.training_scale_sim import TrainingScaleSimulator, GPU_CLUSTER_PROFILES
from src.simulators.rag_simulator import RAGTradeoffSimulator, EMBEDDING_PROFILES


def test_memory_path_hierarchy_and_pipeline():
    tiers = MemoryPathSimulator.get_memory_hierarchy()
    assert len(tiers) >= 9
    tier_keys = [t["tier_key"] for t in tiers]
    assert "nvme_ssd" in tier_keys
    assert "host_ram_ddr5" in tier_keys
    assert "pcie_gen4_x16" in tier_keys
    assert "apple_unified_bus" in tier_keys
    assert "gpu_hbm2e" in tier_keys
    assert "sm_shared_sram" in tier_keys
    assert "tensor_cores_reg" in tier_keys

    # Pinned vs Pageable DMA test
    batch_bytes = 64 * 1024 * 1024  # 64 MB
    pinned_res = MemoryPathSimulator.simulate_data_transfer_pipeline(
        batch_size_bytes=batch_bytes,
        interconnect_type="pcie_gen4_x16",
        use_pinned_memory=True,
        use_async_stream=True,
    )
    assert pinned_res["use_pinned_memory"] is True
    assert pinned_res["overlap_active"] is True
    assert pinned_res["effective_bandwidth_gbps"] == 31.5

    pageable_res = MemoryPathSimulator.simulate_data_transfer_pipeline(
        batch_size_bytes=batch_bytes,
        interconnect_type="pcie_gen4_x16",
        use_pinned_memory=False,
        use_async_stream=False,
    )
    assert pageable_res["use_pinned_memory"] is False
    assert pageable_res["overlap_active"] is False
    assert pageable_res["effective_bandwidth_gbps"] < pinned_res["effective_bandwidth_gbps"]
    assert len(pageable_res["recommendations"]) > 0

    # Apple Unified Memory special-case
    apple_res = MemoryPathSimulator.simulate_data_transfer_pipeline(
        batch_size_bytes=batch_bytes,
        interconnect_type="apple_unified_bus",
        use_pinned_memory=True,
        use_async_stream=True,
    )
    assert apple_res["bus_transfer_ms"] <= 0.05

    # CPU DataLoader starvation test
    starved_res = MemoryPathSimulator.simulate_data_transfer_pipeline(
        batch_size_bytes=batch_bytes,
        num_workers=1,
        preprocess_time_ms_per_batch=50.0,
        gpu_compute_time_ms=5.0,
    )
    assert starved_res["dominant_bottleneck"] == "CPU Preprocessing (DataLoader)"
    assert any("Starvation" in r for r in starved_res["recommendations"])

    # PCIe Transfer bottleneck test
    pcie_bottleneck_res = MemoryPathSimulator.simulate_data_transfer_pipeline(
        batch_size_bytes=batch_bytes,
        num_workers=16,
        preprocess_time_ms_per_batch=0.1,
        gpu_compute_time_ms=0.05,
        use_pinned_memory=False,
        use_async_stream=False,
    )
    assert pcie_bottleneck_res["dominant_bottleneck"] == "Host-to-Device Transfer (PCIe/Bus)"
    assert any("pin_memory=True" in r for r in pcie_bottleneck_res["recommendations"])
    assert any("non_blocking=True" in r for r in pcie_bottleneck_res["recommendations"])


def test_vram_memory_simulator():
    # 7B model training with AdamW FP32, no checkpointing
    res_train = VRAMMemorySimulator.estimate_vram(
        model_params_b=7.0,
        precision="bf16",
        optimizer="adamw_fp32",
        batch_size=4,
        sequence_length=2048,
        activation_checkpointing="none",
        is_training=True,
    )
    assert res_train["estimation_label"] == "ESTIMATION"
    assert res_train["breakdown_gb"]["weights"] == pytest.approx(14.0, abs=0.5)
    assert res_train["breakdown_gb"]["gradients"] == pytest.approx(14.0, abs=0.5)
    assert res_train["breakdown_gb"]["optimizer_states"] == pytest.approx(56.0, abs=1.0)
    assert res_train["breakdown_gb"]["total"] > 80.0
    # On 24GB RTX 4090, this must be OOM
    assert res_train["hardware_fits"]["rtx_4090"]["status"] == "OOM"

    # With selective checkpointing
    res_selective = VRAMMemorySimulator.estimate_vram(
        model_params_b=7.0,
        precision="fp32",
        optimizer="adamw_8bit",
        batch_size=4,
        sequence_length=2048,
        activation_checkpointing="selective",
        is_training=True,
    )
    assert res_selective["breakdown_gb"]["activations"] < res_train["breakdown_gb"]["activations"]
    assert any("Mixed Precision" in r for r in res_selective["recommendations"])

    # With 8-bit AdamW and full activation checkpointing
    res_opt = VRAMMemorySimulator.estimate_vram(
        model_params_b=7.0,
        precision="bf16",
        optimizer="adamw_8bit",
        batch_size=4,
        sequence_length=2048,
        activation_checkpointing="full",
        is_training=True,
    )
    assert res_opt["breakdown_gb"]["optimizer_states"] == pytest.approx(14.0, abs=0.5)
    assert res_opt["breakdown_gb"]["activations"] < res_train["breakdown_gb"]["activations"]
    assert res_opt["breakdown_gb"]["total"] < res_train["breakdown_gb"]["total"]

    # Inference mode test with KV cache
    res_infer = VRAMMemorySimulator.estimate_vram(
        model_params_b=7.0,
        precision="int4",
        optimizer="none",
        batch_size=1,
        sequence_length=4096,
        is_training=False,
        use_kv_cache=True,
    )
    assert res_infer["breakdown_gb"]["gradients"] == 0.0
    assert res_infer["breakdown_gb"]["optimizer_states"] == 0.0
    assert res_infer["breakdown_gb"]["kv_cache"] > 0.0
    assert res_infer["breakdown_gb"]["total"] < 12.0
    # Must fit on RTX 3060 (12GB) and RTX 4090 (24GB)
    assert res_infer["hardware_fits"]["rtx_3060"]["status"] == "FITS"
    assert res_infer["hardware_fits"]["rtx_4090"]["status"] == "FITS"

    # FP16 inference recommendation test
    res_infer_fp16 = VRAMMemorySimulator.estimate_vram(
        model_params_b=7.0,
        precision="fp16",
        optimizer="none",
        is_training=False,
    )
    assert any("quantization" in r.lower() for r in res_infer_fp16["recommendations"])


def test_attention_complexity_simulator():
    scaling = AttentionComplexitySimulator.analyze_sequence_scaling(
        batch_size=1,
        num_heads=32,
        hidden_size=4096,
        num_layers=32,
        sequence_lengths=[128, 512, 2048, 8192, 32768],
    )
    assert len(scaling["scaling_table"]) == 5
    table = scaling["scaling_table"]

    # Check 128 vs 8192 quadratic scaling
    t128 = table[0]
    t8k = table[3]
    assert t128["sequence_length"] == 128
    assert t8k["sequence_length"] == 8192

    # Flops must scale quadratically (8192/128)^2 = 64^2 = 4096x
    ratio = t8k["flops_gflops"] / t128["flops_gflops"]
    assert ratio == pytest.approx(4096.0, rel=0.1)

    # FlashAttention must save > 80% memory at 8192
    assert t8k["vram_savings_flash_pct"] > 80.0
    assert t8k["flash_attention_vram_gb"] < t8k["standard_mha_vram_gb"]

    # At 32768, standard MHA should definitely be OOM on 24GB
    t32k = table[4]
    assert t32k["standard_oom_on_24gb"] is True


def test_quantization_simulator():
    catalog = QuantizationSimulator.get_formats_catalog()
    assert len(catalog) >= 7
    keys = [item["key"] for item in catalog]
    assert "fp32" in keys
    assert "bf16" in keys
    assert "fp16" in keys
    assert "fp8_e4m3" in keys
    assert "int8" in keys
    assert "int4" in keys
    assert "nf4" in keys

    res_7b = QuantizationSimulator.compare_model_sizes(model_params_b=7.0)
    assert res_7b["baseline_fp16_gb"] == 14.0
    comp = {item["format_key"]: item for item in res_7b["comparison"]}
    assert comp["fp32"]["weight_vram_gb"] == 28.0
    assert comp["bf16"]["weight_vram_gb"] == 14.0
    assert comp["int8"]["weight_vram_gb"] == 7.0
    assert comp["int4"]["weight_vram_gb"] < 5.0
    assert comp["int4"]["memory_saved_pct"] > 70.0
    assert comp["nf4"]["weight_vram_gb"] < 5.0


def test_training_scale_simulator():
    # 7B model on 140B tokens -> exactly 20 tokens/param = Chinchilla optimal
    res_opt = TrainingScaleSimulator.analyze_scale(
        model_params_b=7.0,
        tokens_billions=140.0,
        gpu_type="h100_80gb",
        gpu_count=64,
    )
    assert res_opt["chinchilla_analysis"]["status"] == "CHINCHILLA_OPTIMAL"
    assert res_opt["chinchilla_analysis"]["chinchilla_optimal_tokens_b"] == 140.0

    # 7B model on 2000B (2T) tokens -> Llama style overtrained for inference
    res_llama = TrainingScaleSimulator.analyze_scale(
        model_params_b=7.0,
        tokens_billions=2000.0,
        gpu_type="h100_80gb",
        gpu_count=64,
    )
    assert res_llama["chinchilla_analysis"]["status"] == "OVERTRAINED_FOR_INFERENCE"
    assert res_llama["total_compute_flops"] == pytest.approx(6.0 * 7e9 * 2e12, rel=0.01)
    assert res_llama["duration"]["total_days"] > 0.0
    assert res_llama["economics"]["estimated_cost_usd"] > 0.0
    assert res_llama["economics"]["total_energy_mwh"] > 0.0

    # Undertrained test
    res_under = TrainingScaleSimulator.analyze_scale(
        model_params_b=7.0,
        tokens_billions=50.0,
        gpu_type="a100_80gb",
        gpu_count=8,
    )
    assert res_under["chinchilla_analysis"]["status"] == "UNDERTRAINED"


def test_rag_tradeoff_simulator():
    models = RAGTradeoffSimulator.get_embedding_models()
    assert len(models) >= 4
    assert "all_minilm_l6_v2" in models
    assert "bge_base_en" in models

    sim = RAGTradeoffSimulator.simulate_rag_pipeline(
        corpus_tokens=500_000,
        chunk_size=512,
        chunk_overlap=64,
        top_k=4,
        embedding_model_key="bge_base_en",
        index_type="hnsw",
        llm_context_window=8192,
    )
    assert sim["total_chunks_created"] > 0
    assert sim["index_ram_mb"] > 0
    assert sim["context_budget"]["retrieved_tokens"] == 4 * 512
    assert sim["tradeoff_metrics"]["granularity_score"] > 0
    assert sim["tradeoff_metrics"]["signal_to_noise_pct"] > 0

    # Test IVF-PQ and Flat index types
    sim_ivf = RAGTradeoffSimulator.simulate_rag_pipeline(
        corpus_tokens=500_000,
        chunk_size=150,  # small chunk warning
        chunk_overlap=16,
        top_k=3,
        index_type="ivf_pq",
    )
    assert sim_ivf["index_ram_mb"] < sim["index_ram_mb"]
    assert any("Lost in the Middle" in r for r in sim_ivf["recommendations"])

    # Flat index with large chunks and >10000 chunks warning
    sim_flat = RAGTradeoffSimulator.simulate_rag_pipeline(
        corpus_tokens=2_000_000,
        chunk_size=150,
        chunk_overlap=10,
        top_k=4,
        index_type="flat",
    )
    assert any("HNSW" in r for r in sim_flat["recommendations"])

    # Test high context usage warning and large chunk warning
    sim_bloat = RAGTradeoffSimulator.simulate_rag_pipeline(
        corpus_tokens=500_000,
        chunk_size=1024,
        chunk_overlap=128,
        top_k=8,
        llm_context_window=8192,
    )
    assert sim_bloat["context_budget"]["context_usage_pct"] > 75.0
    assert any("context token'ı LLM penceresinin" in r for r in sim_bloat["recommendations"])
    assert any("Semantic Dilution" in r for r in sim_bloat["recommendations"])

