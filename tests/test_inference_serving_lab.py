"""
Unit Tests for Faz 16: Inference & Serving Lab (Bölüm 33.2 - 33.4 & Faz 16)
Validates KV Cache Analysis & PagedAttention, Prefill vs Decode Physics,
Sampling Strategies (Top-K/Top-P/Min-P/Beam Search), Continuous Batching, and Serving Metrics.
"""

import math
import pytest
import torch
from src.inference import (
    ModelInferenceConfig,
    INFERENCE_MODEL_PRESETS,
    KVCacheAnalyzer,
    PrefillDecodeSimulator,
    SamplingConfig,
    SamplingSimulator,
)
from src.serving import (
    BatchRequest,
    DEFAULT_BENCHMARK_REQUESTS,
    ContinuousBatchingSimulator,
    RuntimeSpec,
    RUNTIME_CATALOG,
    ServingMetricsEngine,
)


def test_kv_cache_and_paged_attention():
    """Validates KV cache formulas for MHA/GQA/MQA and PagedAttention memory fragmentation reduction."""
    # 1. Preset verification
    assert "llama3_8b" in INFERENCE_MODEL_PRESETS
    llama3 = INFERENCE_MODEL_PRESETS["llama3_8b"]
    assert "Grouped-Query Attention" in llama3.attention_type

    # 2. KV Cache Bytes per Token
    # Llama-3-8B: 2 * 32 layers * 8 kv_heads * 128 head_dim * 2 bytes = 131,072 bytes/token = 128 KB/token
    bytes_per_tok = KVCacheAnalyzer.calculate_kv_cache_bytes_per_token(llama3)
    assert bytes_per_tok == 131072

    # 3. Footprint Scaling across Sequence Lengths
    footprint = KVCacheAnalyzer.analyze_kv_cache_footprint(llama3, context_lengths=[2048, 8192], batch_size=2)
    assert footprint["compression_ratio_vs_mha"] == "4.0x"  # 32 query heads / 8 kv heads = 4x
    assert len(footprint["scaling_table"]) == 2
    for row in footprint["scaling_table"]:
        assert row["kv_cache_gb"] < row["mha_equivalent_gb"]
        assert row["gqa_savings_vs_mha_pct"] == 75.0

    # 4. PagedAttention Allocation Simulation
    paged_sim = KVCacheAnalyzer.simulate_paged_attention_allocation(
        num_requests=3,
        prompt_lens=[100, 250, 400],
        max_tokens_per_request=[500, 500, 500],
        block_size=16,
        bytes_per_token=131072,
    )
    assert paged_sim["block_size"] == 16
    assert paged_sim["summary"]["vram_saved_by_paged_attention_pct"] > 40.0
    for req in paged_sim["requests"]:
        assert req["paged_allocated_blocks"] < req["contiguous_reserved_blocks"]
        assert req["internal_fragmentation_pct"] >= 0.0


def test_prefill_decode_simulator():
    """Validates physical modeling of compute-bound prefill vs memory-bandwidth bound decode."""
    sim = PrefillDecodeSimulator.simulate_phases(
        model_name="Llama-3-8B",
        prompt_len=512,
        gen_len=64,
        gpu_tflops_fp16=312.0,
        gpu_mem_bandwidth_gb_s=2039.0,
        model_params_billion=8.0,
    )

    # Prefill checks
    prefill = sim["prefill"]
    assert "COMPUTE-BOUND" in prefill["bottleneck_regime"]
    assert prefill["arithmetic_intensity_flops_byte"] > 50.0
    assert prefill["ttft_ms"] > 0

    # Decode checks
    decode = sim["decode"]
    assert "MEMORY BANDWIDTH-BOUND" in decode["bottleneck_regime"]
    assert decode["arithmetic_intensity_flops_byte"] <= 1.0  # severely bandwidth bound
    assert decode["itl_ms"] > 0
    assert decode["decode_speed_tok_sec"] > 50.0

    # Serving summary
    summary = sim["serving_summary"]
    assert math.isclose(summary["total_latency_ms"], summary["ttft_ms"] + decode["total_decode_latency_ms"], abs_tol=0.05)


def test_sampling_and_decoding_simulator():
    """Validates Temperature, Repetition Penalty, Top-K, Top-P, Min-P, and Beam Search."""
    vocab = ["kalp", "kriz", "göğüs", "ağrısı", "doktor", "hastane", "ilaç", "tedavi"]
    base_logits = [4.5, 4.2, 3.8, 3.5, 2.1, 1.9, 0.5, -0.2]

    # 1. Repetition Penalty
    t_logits = torch.tensor(base_logits, dtype=torch.float32)
    penalized = SamplingSimulator.apply_repetition_penalty(t_logits, context_token_ids=[0], penalty=1.5)
    assert penalized[0].item() < t_logits[0].item()  # token 0 penalized
    assert penalized[1].item() == t_logits[1].item()  # token 1 untouched

    # 2. Top-K Filter
    top_k_res = SamplingSimulator.apply_top_k(t_logits, top_k=3)
    assert torch.isinf(top_k_res[-1])  # lowest logit is masked to -inf
    assert not torch.isinf(top_k_res[0])

    # 3. Top-P (Nucleus) Filter
    top_p_res = SamplingSimulator.apply_top_p(t_logits, top_p=0.7)
    assert torch.isinf(top_p_res[-1])

    # 4. Min-P Filter
    min_p_res = SamplingSimulator.apply_min_p(t_logits, min_p=0.2)
    assert torch.isinf(min_p_res[-1])

    # 5. Full Sampling Step Pipeline
    cfg = SamplingConfig(temperature=0.7, top_k=5, top_p=0.9, min_p=0.05, repetition_penalty=1.2)
    step_res = SamplingSimulator.simulate_sampling_step(vocab, base_logits, context_token_ids=[0], config=cfg)
    assert step_res["selected_token"]["token_str"] in vocab
    assert step_res["active_candidates_count"] <= 5
    assert len(step_res["tokens"]) == len(vocab)

    # Greedy test (temp -> 0)
    greedy_cfg = SamplingConfig(temperature=0.0)
    greedy_res = SamplingSimulator.simulate_sampling_step(vocab, base_logits, config=greedy_cfg)
    assert greedy_res["sampling_mode"] == "Greedy (ArgMax)"
    assert greedy_res["selected_token"]["token_id"] == 0

    # 6. Beam Search Simulator
    beam_res = SamplingSimulator.simulate_beam_search(beam_width=3, num_steps=3, length_penalty_alpha=0.6)
    assert beam_res["beam_width"] == 3
    assert len(beam_res["step_traces"]) == 3
    assert len(beam_res["best_sequence"]) > 0


def test_continuous_batching_simulator():
    """Validates dynamic iteration-level scheduling, bubble elimination, and speedup vs static batching."""
    reqs = [
        {"id": "REQ-1", "prompt": "Test 1", "prompt_len": 10, "target_gen_len": 5, "arrival_step": 0},
        {"id": "REQ-2", "prompt": "Test 2", "prompt_len": 20, "target_gen_len": 25, "arrival_step": 0},
        {"id": "REQ-3", "prompt": "Test 3", "prompt_len": 15, "target_gen_len": 8, "arrival_step": 0},
        {"id": "REQ-4", "prompt": "Test 4", "prompt_len": 30, "target_gen_len": 18, "arrival_step": 2},
    ]

    comp = ContinuousBatchingSimulator.compare_batching_strategies(reqs, max_batch_size=2)
    static_b = comp["static_batching"]
    cont_b = comp["continuous_batching"]

    # Continuous batching must take fewer total steps than static batching
    assert cont_b["total_steps"] <= static_b["total_steps"]
    assert cont_b["bubble_waste_pct"] <= static_b["bubble_waste_pct"]
    assert float(comp["comparison"]["throughput_speedup"].replace("x", "")) >= 1.0


def test_serving_metrics_engine():
    """Validates latency distribution percentiles, runtime catalog, and streaming simulation."""
    # 1. Percentiles
    latencies = [10.0, 12.0, 14.0, 16.0, 20.0, 25.0, 30.0, 50.0, 90.0, 120.0]
    pct = ServingMetricsEngine.calculate_distribution_percentiles(latencies)
    assert pct["p50"] >= 16.0
    assert pct["p99"] >= 90.0
    assert pct["mean"] > 0

    # Empty list test
    assert ServingMetricsEngine.calculate_distribution_percentiles([])["p50"] == 0.0

    # 2. Runtime Catalog
    assert len(RUNTIME_CATALOG) == 5
    matrix = ServingMetricsEngine.get_runtime_comparison_matrix()
    assert len(matrix) == 5
    ids = [m["id"] for m in matrix]
    assert "vllm" in ids
    assert "tensorrt_llm" in ids
    assert "llama_cpp" in ids
    assert "mlx" in ids
    assert "pytorch_eager" in ids

    # 3. Streaming Response Emulation
    stream_sim = ServingMetricsEngine.simulate_streaming_response(
        prompt="Kısaca açıkla",
        response_text="Yapay zeka modelleri inference esnasında hızlı çalışmalıdır.",
        target_tps=40.0,
        base_ttft_ms=100.0,
    )
    assert stream_sim["total_tokens_generated"] == 7
    assert stream_sim["metrics"]["ttft_ms"] == 100.0
    assert stream_sim["metrics"]["generation_tps"] > 20.0
    assert len(stream_sim["chunks_preview"]) == 7
    assert stream_sim["chunks_preview"][0]["is_first_token"] is True
