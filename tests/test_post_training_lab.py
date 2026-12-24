"""
Unit Tests for Faz 15: Post-Training Lab (Bölüm 101)
Validates Pipeline Specifications, Continued Pretraining & Catastrophic Forgetting,
Instruction SFT Token Masking, DPO Loss & Bradley-Terry modeling, and Model Compression.
"""

import math
import pytest
import torch
from src.post_training import (
    POST_TRAINING_STAGES,
    DEPLOYMENT_MODELS,
    DOMAIN_PRESETS,
    ContinuedPretrainingEngine,
    DomainConfig,
    ChatTurn,
    CHAT_TEMPLATES,
    InstructionSFTLab,
    PREFERENCE_DATASET_SAMPLE,
    DirectPreferenceOptimizationLab,
    ModelCompressionLab,
)


def test_post_training_specs_and_deployment_models():
    """Validates metadata catalog for 4 post-training stages and 3 deployment models."""
    assert len(POST_TRAINING_STAGES) == 4
    for key in ["continued_pretraining", "instruction_sft", "preference_dpo", "model_compression"]:
        assert key in POST_TRAINING_STAGES
        stage = POST_TRAINING_STAGES[key]
        d = stage.to_dict()
        assert d["id"] == key
        assert len(d["what_changes"]) > 10
        assert len(d["weight_impact"]) > 10
        assert len(d["dataset_type"]) > 10
        assert len(d["compute_intensity"]) > 5
        assert len(d["primary_goal"]) > 10
        assert len(d["key_formula"]) > 5
        assert len(d["challenges"]) >= 2
        assert len(d["best_practices"]) >= 2

    assert len(DEPLOYMENT_MODELS) == 3
    for key in ["base_model", "adapter_model", "merged_model"]:
        assert key in DEPLOYMENT_MODELS
        dm = DEPLOYMENT_MODELS[key]
        d = dm.to_dict()
        assert d["type_name"]
        assert d["memory_footprint"]
        assert d["inference_latency"]
        assert d["serving_flexibility"]
        assert len(d["tradeoffs"]) >= 2


def test_continued_pretraining_engine():
    """Validates LR scheduling, replay buffer dynamics, catastrophic forgetting, and vocab expansion."""
    # 1. LR Schedule
    peak_lr = 3.0e-5
    min_lr = 3.0e-6
    warmup_lr = ContinuedPretrainingEngine.compute_lr_schedule(
        step=5, total_steps=100, peak_lr=peak_lr, min_lr=min_lr, warmup_ratio=0.1
    )
    assert warmup_lr < peak_lr
    mid_lr = ContinuedPretrainingEngine.compute_lr_schedule(
        step=10, total_steps=100, peak_lr=peak_lr, min_lr=min_lr, warmup_ratio=0.1
    )
    assert math.isclose(mid_lr, peak_lr, rel_tol=1e-3)
    final_lr = ContinuedPretrainingEngine.compute_lr_schedule(
        step=100, total_steps=100, peak_lr=peak_lr, min_lr=min_lr, warmup_ratio=0.1
    )
    assert math.isclose(final_lr, min_lr, rel_tol=1e-3)

    # 2. Training Run Simulation with healthy replay
    med_config = DOMAIN_PRESETS["biomedical"]
    sim_healthy = ContinuedPretrainingEngine.simulate_training_run(med_config, num_points=10)
    assert sim_healthy["summary"]["domain_loss_improvement_pct"] > 30.0
    assert sim_healthy["summary"]["catastrophic_forgetting_risk"] == "MINIMAL"
    assert len(sim_healthy["trajectory"]) > 5

    # 3. Training Run Simulation with 0% replay -> catastrophic forgetting
    no_replay_config = DomainConfig(
        domain_name="No Replay Test",
        target_tokens_billion=5.0,
        base_domain_loss=4.5,
        base_general_loss=2.2,
        replay_ratio=0.01,
        total_steps=500,
    )
    sim_forgot = ContinuedPretrainingEngine.simulate_training_run(no_replay_config, num_points=10)
    assert sim_forgot["summary"]["catastrophic_forgetting_risk"] == "HIGH"
    assert sim_forgot["summary"]["general_forgetting_pct"] > 15.0

    # Moderate replay (0.08)
    mod_config = DomainConfig(
        domain_name="Moderate Replay",
        target_tokens_billion=5.0,
        base_domain_loss=4.5,
        base_general_loss=2.2,
        replay_ratio=0.08,
        total_steps=500,
    )
    sim_mod = ContinuedPretrainingEngine.simulate_training_run(mod_config, num_points=10)
    assert sim_mod["summary"]["catastrophic_forgetting_risk"] == "MODERATE"

    # 4. Vocab Expansion
    vocab_res = ContinuedPretrainingEngine.analyze_vocab_expansion(
        base_vocab_size=32000, added_domain_tokens=4000, hidden_dim=4096
    )
    assert vocab_res["new_vocab_size"] == 36000
    assert vocab_res["parameter_increase"] == 4000 * 4096
    assert vocab_res["vram_increase_fp16_mb"] > 0
    assert vocab_res["context_window_efficiency_gain_pct"] > 50.0
    assert "averaging the embeddings" in vocab_res["initialization_strategy"]


def test_instruction_sft_lab():
    """Validates Chat templates, Loss Masking (labels=-100), and training step simulation."""
    turns = [
        ChatTurn(role="system", content="Sen yardımsever bir yapay zeka asistanısın."),
        ChatTurn(role="user", content="Transformer mimarisinde neden residual connection kullanılır?"),
        ChatTurn(role="assistant", content="Residual connection gradyan kaybolmasını önler ve derin ağların eğitimini stabilize eder."),
    ]

    # 1. Formatting
    for tmpl in ["chatml", "llama3", "alpaca"]:
        formatted = InstructionSFTLab.format_conversation(turns, template_name=tmpl)
        assert len(formatted) > 50
        if tmpl == "chatml":
            assert "<|im_start|>system" in formatted
            assert "<|im_end|>" in formatted
        elif tmpl == "llama3":
            assert "<|begin_of_text|>" in formatted
            assert "<|eot_id|>" in formatted
        elif tmpl == "alpaca":
            assert "### Response:" in formatted

    # 2. Tokenization and Loss Masking
    mask_res = InstructionSFTLab.simulate_tokenization_and_masking(turns, template_name="chatml")
    stats = mask_res["statistics"]
    assert stats["total_tokens"] > 0
    assert stats["supervised_assistant_tokens"] > 0
    assert stats["masked_prompt_tokens"] > 0
    assert stats["total_tokens"] == stats["supervised_assistant_tokens"] + stats["masked_prompt_tokens"]
    assert stats["ignore_index_used"] == -100

    # Ensure system & user turns are NOT supervised, and assistant IS supervised
    stream = mask_res["token_stream"]
    assert stream[0]["role"] == "system" and not stream[0]["is_supervised"]
    assert stream[1]["role"] == "user" and not stream[1]["is_supervised"]
    assert stream[2]["role"] == "assistant" and stream[2]["is_supervised"]

    # 3. SFT Step Simulation
    step_res = InstructionSFTLab.simulate_sft_step(batch_size=4, seq_len=256, step=50)
    assert step_res["total_tokens_in_batch"] == 1024
    assert step_res["loss"] > 0
    assert step_res["perplexity"] > 1.0
    assert step_res["gradient_norm"] > 0


def test_dpo_lab():
    """Validates PyTorch DPO loss, implicit rewards, Bradley-Terry likelihood, and beta sweep."""
    # 1. Functional PyTorch DPO loss
    pol_chosen = torch.tensor([-10.5, -8.2], dtype=torch.float32)
    pol_rejected = torch.tensor([-15.1, -12.4], dtype=torch.float32)
    ref_chosen = torch.tensor([-12.0, -10.0], dtype=torch.float32)
    ref_rejected = torch.tensor([-13.0, -11.0], dtype=torch.float32)

    loss, r_w, r_l, margin = DirectPreferenceOptimizationLab.dpo_loss_functional(
        pol_chosen, pol_rejected, ref_chosen, ref_rejected, beta=0.1
    )
    assert loss.item() > 0
    assert r_w.item() > r_l.item()  # Chosen reward should exceed rejected reward
    assert margin.item() > 0

    # Reference-free test
    loss_rf, _, _, _ = DirectPreferenceOptimizationLab.dpo_loss_functional(
        pol_chosen, pol_rejected, ref_chosen, ref_rejected, beta=0.1, reference_free=True
    )
    assert loss_rf.item() > 0

    # 2. Simulate single DPO step with scalar autograd
    sim_step = DirectPreferenceOptimizationLab.simulate_dpo_step(
        policy_chosen_logp=-11.0,
        policy_rejected_logp=-15.5,
        ref_chosen_logp=-13.0,
        ref_rejected_logp=-13.2,
        beta=0.1,
    )
    assert sim_step["loss"] > 0
    assert sim_step["reward_margin"] > 0
    assert sim_step["bradley_terry_preference_prob"] > 0.5
    # Negative grad for chosen logp: pushes policy to increase chosen prob
    assert sim_step["gradients"]["dLoss_dChosenLogP"] < 0
    # Positive grad for rejected logp: pushes policy to decrease rejected prob
    assert sim_step["gradients"]["dLoss_dRejectedLogP"] > 0

    # 3. Sweep beta parameter
    sweep = DirectPreferenceOptimizationLab.sweep_beta_parameter()
    assert len(sweep) == 6
    for item in sweep:
        assert item["beta"] in [0.01, 0.05, 0.10, 0.20, 0.50, 1.00]
        assert item["loss"] > 0
        assert item["regime"] in ["Under-constrained (High Drift Risk)", "Sweet Spot (Standard DPO)", "Over-constrained (Conservative)"]

    # 4. Sample Preference Examples
    assert len(PREFERENCE_DATASET_SAMPLE) >= 3
    for p in PREFERENCE_DATASET_SAMPLE:
        d = p.to_dict()
        assert d["prompt"]
        assert d["chosen"]
        assert d["rejected"]
        assert d["category"]


def test_model_compression_lab():
    """Validates Knowledge Distillation, Magnitude & Structured Pruning, and INT8/INT4 PTQ."""
    # 1. Knowledge Distillation
    t_logits = torch.tensor([[4.5, 1.2, -0.5], [0.8, 3.9, 0.2]], dtype=torch.float32)
    s_logits = torch.tensor([[3.8, 1.5, -0.1], [1.2, 3.1, 0.5]], dtype=torch.float32)
    labels = torch.tensor([0, 1], dtype=torch.long)

    dist_res = ModelCompressionLab.compute_distillation_step(
        teacher_logits=t_logits,
        student_logits=s_logits,
        ground_truth_labels=labels,
        temperature=2.5,
        alpha=0.6,
    )
    assert dist_res["total_distillation_loss"] > 0
    assert dist_res["hard_ce_loss"] > 0
    assert dist_res["soft_kl_loss"] > 0
    assert dist_res["scaled_soft_loss"] > 0
    assert "dark knowledge" in dist_res["dark_knowledge_insight"].lower()

    # 2. Magnitude Pruning
    torch.manual_seed(42)
    weights = torch.randn(64, 64)
    prune_res = ModelCompressionLab.simulate_magnitude_pruning(weights, sparsity_target_pct=60.0)
    assert math.isclose(prune_res["actual_sparsity_pct"], 60.0, abs_tol=1.5)
    assert prune_res["total_parameters"] == 4096
    assert prune_res["pruned_zeros"] > 2000
    assert prune_res["retained_active_params"] < 2000

    # 3. Structured Pruning
    struct_res = ModelCompressionLab.simulate_structured_pruning(
        total_layers=32, total_heads_per_layer=32, hidden_dim=4096, intermediate_dim=14336,
        pruned_heads_ratio=0.25, pruned_mlp_ratio=0.20
    )
    assert struct_res["retained_heads_per_layer"] == 24
    assert struct_res["parameter_reduction_pct"] > 15.0
    assert struct_res["dense_kernel_speedup"] > 1.15

    # 4. Quantization (INT8 Symmetric & INT4 Affine)
    test_tensor = torch.randn(128, 128) * 2.5
    int8_res = ModelCompressionLab.quantize_tensor_uniform(test_tensor, bits=8, symmetric=True)
    assert int8_res["bit_width"] == 8
    assert int8_res["symmetric"] is True
    assert int8_res["sqnr_db"] > 35.0  # High fidelity for INT8
    assert int8_res["compression_ratio"] == "2.0x"

    int4_res = ModelCompressionLab.quantize_tensor_uniform(test_tensor, bits=4, symmetric=False)
    assert int4_res["bit_width"] == 4
    assert int4_res["symmetric"] is False
    assert int4_res["sqnr_db"] > 14.0
    assert int4_res["compression_ratio"] == "4.0x"
    assert int4_res["memory_reduction_pct"] == 75.0

    # 5. Format Comparison Matrix
    formats = ModelCompressionLab.compare_quantization_formats()
    assert len(formats) == 4
    names = [f["format"] for f in formats]
    assert any("FP16" in n for n in names)
    assert any("INT8" in n for n in names)
    assert any("INT4" in n for n in names)
    assert any("NF4" in n for n in names)
