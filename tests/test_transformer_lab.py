"""Unit tests for Transformer Block Engine (Faz 6)."""

import numpy as np
import pytest

from src.transformer.transformer_block import (
    LayerNormOps,
    FeedForwardOps,
    PositionalEncodingOps,
    TransformerBlockOps,
)


def test_layer_norm_and_rms_norm():
    """Test LayerNorm and RMSNorm statistics, parameter counts, and formulas."""
    x = np.array([
        [1.0, 2.0, 3.0, 4.0],
        [5.0, 10.0, 15.0, 20.0],
    ], dtype=np.float64)

    # 1. LayerNorm
    ln_out, ln_meta = LayerNormOps.layer_norm(x)
    assert ln_out.shape == x.shape
    assert ln_meta["param_count"] == 8
    # Mean of each token across features should be ~ 0.0
    token_means = np.mean(ln_out, axis=-1)
    np.testing.assert_allclose(token_means, 0.0, atol=1e-5)
    # Variance of each token should be ~ 1.0
    token_vars = np.var(ln_out, axis=-1)
    np.testing.assert_allclose(token_vars, 1.0, atol=1e-5)

    # 2. RMSNorm
    rms_out, rms_meta = LayerNormOps.rms_norm(x)
    assert rms_out.shape == x.shape
    assert rms_meta["param_count"] == 4
    assert rms_meta["type"] == "RMSNorm"
    # Root mean square should be normalized
    rms_vals = np.sqrt(np.mean(np.square(rms_out), axis=-1))
    np.testing.assert_allclose(rms_vals, 1.0, atol=1e-4)


def test_ffn_activations_and_swiglu():
    """Test standard FFN (GELU/ReLU) and SwiGLU implementations."""
    rng = np.random.RandomState(42)
    seq_len = 3
    d_model = 4
    d_ff = 16

    x = rng.randn(seq_len, d_model)
    w1 = rng.randn(d_model, d_ff)
    b1 = np.zeros(d_ff)
    w2 = rng.randn(d_ff, d_model)
    b2 = np.zeros(d_model)

    # 1. GELU FFN
    out_gelu, trace_gelu = FeedForwardOps.standard_ffn(x, w1, b1, w2, b2, activation="gelu")
    assert out_gelu.shape == (seq_len, d_model)
    assert trace_gelu["activation"] == "GELU"
    assert trace_gelu["expansion_ratio"] == 4.0
    assert trace_gelu["param_count"] == (d_model * d_ff + d_ff + d_ff * d_model + d_model)

    # 2. ReLU FFN
    out_relu, trace_relu = FeedForwardOps.standard_ffn(x, w1, b1, w2, b2, activation="relu")
    assert out_relu.shape == (seq_len, d_model)
    assert trace_relu["activation"] == "RELU"

    # 3. SwiGLU FFN
    w_gate = rng.randn(d_model, d_ff)
    w_up = rng.randn(d_model, d_ff)
    w_down = rng.randn(d_ff, d_model)
    out_swiglu, trace_swiglu = FeedForwardOps.swiglu_ffn(x, w_gate, w_up, w_down)
    assert out_swiglu.shape == (seq_len, d_model)
    assert trace_swiglu["type"] == "SwiGLU FFN"
    assert trace_swiglu["param_count"] == (w_gate.size + w_up.size + w_down.size)


def test_positional_encodings():
    """Test sinusoidal positional encoding and RoPE preview."""
    seq_len = 5
    d_model = 8

    # 1. Sinusoidal PE
    pe = PositionalEncodingOps.sinusoidal(seq_len, d_model)
    assert pe.shape == (seq_len, d_model)
    assert np.all(pe >= -1.0) and np.all(pe <= 1.0)
    # Position 0 sin dimension should be sin(0) = 0
    assert pe[0, 0] == 0.0
    # Position 0 cos dimension should be cos(0) = 1
    assert pe[0, 1] == 1.0

    # 2. RoPE
    rope = PositionalEncodingOps.rope_preview(seq_len, d_model)
    assert rope["seq_len"] == seq_len
    assert rope["dim_pairs"] == 4
    assert len(rope["angles"]) == seq_len


def test_transformer_block_simulation():
    """Test full Transformer Block simulation in Pre-LN, Post-LN, and RMSNorm modes."""
    tokens = ["Yapay", "zeka", "modelleri", "öğrenir"]
    d_model = 8
    num_heads = 2
    d_ff = 32

    # 1. Pre-LN Simulation
    res_pre = TransformerBlockOps.simulate_block(
        tokens=tokens,
        d_model=d_model,
        num_heads=num_heads,
        d_ff=d_ff,
        norm_type="pre_ln",
        activation="gelu",
        pos_encoding_type="sinusoidal",
    )
    assert res_pre["sequence_length"] == 4
    assert res_pre["d_model"] == 8
    assert res_pre["num_heads"] == 2
    assert res_pre["d_k"] == 4
    assert len(res_pre["steps"]) == 7  # 0 to 6
    assert res_pre["steps"][0]["step_id"] == "input_embedding"
    assert res_pre["steps"][1]["step_id"] == "norm_1"
    assert res_pre["steps"][2]["step_id"] == "mha"
    assert res_pre["steps"][3]["step_id"] == "add_1"
    assert res_pre["steps"][4]["step_id"] == "norm_2"
    assert res_pre["steps"][5]["step_id"] == "ffn"
    assert res_pre["steps"][6]["step_id"] == "add_2"

    # Verify parameter breakdown
    pb = res_pre["param_breakdown"]
    expected_mha = 4 * (d_model * d_model)  # 4 * 64 = 256
    expected_ffn = 2 * (d_model * d_ff) + d_ff + d_model  # 2 * 256 + 32 + 8 = 552
    expected_norm = (2 * d_model) * 2  # 16 * 2 = 32
    assert pb["mha_params"] == expected_mha
    assert pb["ffn_params"] == expected_ffn
    assert pb["norm_params"] == expected_norm
    assert pb["total_block_params"] == (expected_mha + expected_ffn + expected_norm)

    # 2. Post-LN Simulation
    res_post = TransformerBlockOps.simulate_block(
        tokens=tokens,
        d_model=d_model,
        num_heads=num_heads,
        d_ff=d_ff,
        norm_type="post_ln",
        activation="relu",
    )
    assert res_post["steps"][1]["step_id"] == "mha"
    assert res_post["steps"][2]["step_id"] == "add_1"
    assert res_post["steps"][3]["step_id"] == "norm_1"

    # 3. RMSNorm Simulation
    res_rms = TransformerBlockOps.simulate_block(
        tokens=tokens,
        d_model=d_model,
        num_heads=num_heads,
        d_ff=d_ff,
        norm_type="rmsnorm",
    )
    assert res_rms["param_breakdown"]["norm_params"] == (d_model * 2)  # No beta, d_model per norm


def test_norm_comparison_and_model_sizing():
    """Test depth comparison and model sizing calculations."""
    # 1. Depth comparison
    comp = TransformerBlockOps.compare_norms_across_depth(layers=12, d_model=64)
    assert comp["num_layers"] == 12
    assert len(comp["depths"]) == 12
    assert len(comp["pre_ln"]["gradient_norm"]) == 12
    assert len(comp["post_ln"]["gradient_norm"]) == 12

    # 2. GPT-2 Small Sizing with weight tying (Standard OpenAI GPT-2 124M)
    gpt2_specs = TransformerBlockOps.calculate_model_specs(
        vocab_size=50257,
        max_seq_len=1024,
        d_model=768,
        num_heads=12,
        num_layers=12,
        d_ff=3072,
        weight_tying=True,
    )
    # GPT-2 Small is ~124M parameters with weight tying (~163M without weight tying)
    assert gpt2_specs["total_parameters"] > 120_000_000
    assert gpt2_specs["total_parameters"] < 130_000_000
    assert gpt2_specs["memory_footprint"]["fp16_mb"] > 0
    assert gpt2_specs["memory_footprint"]["training_vram_adamw_gb"] > 0

    # Without weight tying
    gpt2_untied = TransformerBlockOps.calculate_model_specs(
        vocab_size=50257,
        max_seq_len=1024,
        d_model=768,
        num_heads=12,
        num_layers=12,
        d_ff=3072,
        weight_tying=False,
    )
    assert gpt2_untied["total_parameters"] > 160_000_000
