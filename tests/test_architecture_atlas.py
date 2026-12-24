"""Unit Tests for Faz 14: Architecture Atlas (Bölüm 100)
Verifies all 10 neural network paradigms, mathematical forward simulators,
and the architectural comparison matrix.
"""

import pytest
from src.atlas import (
    ATLAS_CATALOG,
    ArchitectureSpec,
    ArchitectureSimulator,
    ArchitectureComparator,
)


def test_atlas_catalog_and_definitions():
    """Verify all 10 architectures exist and contain complete pedagogical metadata."""
    assert len(ATLAS_CATALOG) == 10
    required_keys = ["mlp", "cnn", "rnn_lstm", "vit", "vae", "gan", "diffusion", "gnn", "moe", "ssm_mamba"]
    for key in required_keys:
        assert key in ATLAS_CATALOG
        spec = ATLAS_CATALOG[key]
        assert spec.id == key
        assert len(spec.name) > 0
        assert len(spec.problem_statement) > 0
        assert len(spec.core_idea) > 0
        assert len(spec.math_formulation) > 0
        assert len(spec.pytorch_snippet) > 0
        assert len(spec.dominant_use_cases) > 0
        assert len(spec.key_advantages) > 0
        assert len(spec.limitations) > 0
        assert isinstance(spec.default_parameters, dict)


def test_atlas_simulators_all_architectures():
    """Run mathematical forward simulation on all 10 architectures and check output sanity."""
    # 1. MLP
    mlp_res = ArchitectureSimulator.simulate_mlp(in_features=128, hidden_features=512, out_features=64, batch_size=2)
    assert mlp_res["input_shape"] == [2, 128]
    assert mlp_res["output_shape"] == [2, 64]
    assert mlp_res["total_parameters"] > 0
    assert mlp_res["total_flops"] > 0

    # 2. CNN
    cnn_res = ArchitectureSimulator.simulate_cnn(in_channels=3, out_channels=32, kernel_size=3, img_size=32, batch_size=2)
    assert cnn_res["input_shape"] == [2, 3, 32, 32]
    assert cnn_res["receptive_field_pixels"] == 3
    assert cnn_res["total_parameters"] > 0

    # 3. LSTM
    lstm_res = ArchitectureSimulator.simulate_lstm(input_dim=64, hidden_dim=128, seq_len=16, batch_size=2)
    assert lstm_res["output_sequence_shape"] == [2, 16, 128]
    assert lstm_res["final_hidden_state_shape"] == [1, 2, 128]

    # 4. ViT
    vit_res = ArchitectureSimulator.simulate_vit(img_size=224, patch_size=16, embed_dim=384, num_heads=6)
    assert vit_res["num_patches"] == 196
    assert vit_res["sequence_length_with_cls"] == 197
    assert vit_res["attention_flops_per_layer"] > 0

    # 5. VAE
    vae_res = ArchitectureSimulator.simulate_vae(input_dim=784, latent_dim=32, batch_size=2)
    assert vae_res["latent_z_shape"] == [2, 32]
    assert "reparameterization_trace" in vae_res

    # 6. GAN
    gan_res = ArchitectureSimulator.simulate_gan(z_dim=64, img_dim=784, batch_size=4)
    assert gan_res["generated_image_shape"] == [4, 784]
    assert gan_res["discriminator_real_score"] > gan_res["discriminator_fake_score"]

    # 7. Diffusion
    diff_res = ArchitectureSimulator.simulate_diffusion(timesteps=1000, current_step=500)
    assert diff_res["current_timestep_t"] == 500
    assert diff_res["signal_percentage"] + diff_res["noise_percentage"] > 0

    # 8. GNN
    gnn_res = ArchitectureSimulator.simulate_gnn(num_nodes=6, in_features=16, out_features=32)
    assert gnn_res["num_nodes"] == 6
    assert gnn_res["output_feature_shape"] == [6, 32]

    # 9. MoE
    moe_res = ArchitectureSimulator.simulate_moe(num_experts=8, top_k=2, num_tokens=4, hidden_dim=512)
    assert moe_res["num_experts"] == 8
    assert moe_res["top_k"] == 2
    assert len(moe_res["token_assignments"]) == 4

    # 10. SSM / Mamba
    ssm_res = ArchitectureSimulator.simulate_ssm_mamba(seq_len=8, d_model=64, d_state=16)
    assert len(ssm_res["recurrent_state_norms"]) == 8
    assert ssm_res["a_bar_eigenvalues_min"] < 1.0


def test_atlas_comparator_matrix_and_radar():
    """Verify comparison matrix generation and radar scores across paradigms."""
    summaries = ArchitectureComparator.get_all_summaries()
    assert len(summaries) == 10

    # Compare 3 architectures
    comp = ArchitectureComparator.compare_architectures(["vit", "ssm_mamba", "moe"])
    assert comp["compared_count"] == 3
    assert len(comp["radar_data"]) == 3
    for r in comp["radar_data"]:
        assert "sequence_scalability" in r["scores"]
        assert "representation_power" in r["scores"]
        assert r["scores"]["sequence_scalability"] >= 1
