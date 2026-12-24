"""Unit tests for Mini-GPT Engine (Faz 7)."""

import numpy as np
import pytest

from src.model.mini_gpt import (
    MiniGPTConfig,
    MiniGPT,
    SamplingEngine,
    GenerationSimulator,
)


def test_mini_gpt_initialization_and_forward():
    """Test MiniGPT architecture initialization and forward output shapes."""
    cfg = MiniGPTConfig(
        vocab_size=64,
        max_seq_len=32,
        d_model=16,
        num_heads=2,
        num_layers=2,
        d_ff=32,
        norm_type="rmsnorm",
        weight_tying=True,
    )
    model = MiniGPT(cfg)

    # Encode test
    tokens = model.encode("yapay")
    assert len(tokens) == 5

    # Forward pass
    logits, intermediates = model.forward(tokens, return_intermediates=True)
    assert logits.shape == (5, cfg.vocab_size)
    assert len(intermediates["layer_attentions"]) == 2
    assert len(intermediates["layer_hidden_norms"]) == 2


def test_causal_masking_property():
    """Verify Causal Masking: Future tokens cannot affect past logits."""
    cfg = MiniGPTConfig(d_model=16, num_heads=2, num_layers=2)
    model = MiniGPT(cfg)

    seq_prefix = [1, 5, 12]
    seq_extended = [1, 5, 12, 25, 30]

    logits_prefix, _ = model.forward(seq_prefix)
    logits_extended, _ = model.forward(seq_extended)

    # The logits for the first 3 tokens must match exactly in both runs!
    np.testing.assert_allclose(logits_prefix, logits_extended[:3], atol=1e-5)


def test_compute_loss_and_perplexity():
    """Test cross-entropy loss and perplexity calculation."""
    model = MiniGPT(MiniGPTConfig(vocab_size=64, d_model=16, num_heads=2, num_layers=2))
    tokens = [2, 5, 8, 12, 15]

    loss_dict = model.compute_loss(tokens)
    assert "loss" in loss_dict
    assert "perplexity" in loss_dict
    assert loss_dict["loss"] > 0.0
    assert loss_dict["perplexity"] > 1.0


def test_sampling_engine():
    """Test Greedy, Temperature, Top-K, Top-P, and Repetition Penalty."""
    logits = np.array([2.0, 5.0, 1.0, 8.0, 3.0], dtype=np.float64)
    # Token 3 has the highest logit (8.0)

    # 1. Greedy Search (T ~ 0)
    selected_id, meta = SamplingEngine.sample_next_token(logits, temperature=0.01)
    assert selected_id == 3
    assert "Greedy" in meta["sampling_mode"]

    # 2. Temperature Scaling
    _, meta_cold = SamplingEngine.sample_next_token(logits, temperature=0.2)
    _, meta_hot = SamplingEngine.sample_next_token(logits, temperature=2.0)
    # Cold temperature concentrates probability on top token
    assert meta_cold["top_candidates"][0]["percentage"] > meta_hot["top_candidates"][0]["percentage"]

    # 3. Top-K
    _, meta_top2 = SamplingEngine.sample_next_token(logits, temperature=1.0, top_k=2)
    # Only top-2 tokens should have probability > 0
    probs_non_zero = [c for c in meta_top2["top_candidates"] if c["probability"] > 0]
    assert len(probs_non_zero) <= 2

    # 4. Repetition Penalty
    penalized_id, meta_pen = SamplingEngine.sample_next_token(
        logits,
        temperature=0.01,
        repetition_penalty=10.0,
        past_tokens=[3],  # Penalize token 3
    )
    # Since token 3 is penalized by 10x (8.0 / 10 = 0.8), token 1 (5.0) should now win!
    assert penalized_id == 1


def test_generation_simulator():
    """Test full autoregressive text generation loop."""
    model = MiniGPT(MiniGPTConfig(vocab_size=100, max_seq_len=64, d_model=16, num_heads=2, num_layers=2))
    res = GenerationSimulator.generate_text(
        prompt="yapay zeka",
        model=model,
        max_new_tokens=6,
        temperature=0.7,
        top_k=5,
        top_p=0.9,
    )

    assert res["prompt"] == "yapay zeka"
    assert res["generated_length"] == 6
    assert len(res["steps"]) == 6
    assert res["steps"][0]["step_index"] == 1
    assert len(res["steps"][0]["top_candidates"]) == 5
    assert "loss_eval" in res
