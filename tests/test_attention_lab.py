"""
Faz 5 - Attention Lab Birim Testleri
Scaled Dot-Product Attention, Causal Masking, Multi-Head Attention ve FlashAttention Pedagojisi.
"""

import pytest
from src.attention.attention_ops import AttentionOps, MultiHeadAttentionOps, FlashAttentionPedagogy


def test_scaled_dot_product_pipeline():
    tokens = ["Kütahya", "eğitim", "okul", "öğrenci"]
    res = AttentionOps.simulate_pipeline(tokens, d_model=4, d_k=4, causal=True)

    assert res["sequence_length"] == 4
    assert res["d_model"] == 4
    assert res["d_k"] == 4
    assert res["scale_factor"] == 2.0  # sqrt(4) = 2.0

    stages = res["stages"]
    assert "1_input_matrix_X" in stages
    assert stages["1_input_matrix_X"]["shape"] == [4, 4]
    assert stages["3_projections"]["Q"]["shape"] == [4, 4]
    assert stages["4_raw_scores"]["shape"] == [4, 4]
    assert stages["7_attention_weights"]["shape"] == [4, 4]
    assert stages["8_output"]["shape"] == [4, 4]

    # Causal Mask Doğrulaması: j > i için ağırlık 0.0 olmalı
    attn_weights = stages["7_attention_weights"]["data"]
    for i in range(4):
        for j in range(4):
            if j > i:
                assert attn_weights[i][j] == 0.0

    # Softmax Doğrulaması: Her satırın toplamı ~ 1.0 olmalı
    for i in range(4):
        row_sum = sum(attn_weights[i])
        assert round(row_sum, 2) == 1.0

    # Hücre formülleri testi
    assert len(res["cell_details"]) == 16


def test_non_causal_attention():
    tokens = ["Deep", "Learning", "Attention"]
    res = AttentionOps.simulate_pipeline(tokens, d_model=4, d_k=4, causal=False)

    attn_weights = res["stages"]["7_attention_weights"]["data"]
    # Causal False olduğunda ilk token son token'a dikkat edebilir (ağırlık > 0)
    assert attn_weights[0][2] > 0.0


def test_multi_head_attention():
    tokens = ["Yapay", "zeka", "düşünür"]
    mha_res = MultiHeadAttentionOps.simulate_mha(tokens, d_model=8, num_heads=2, causal=True)

    assert mha_res["sequence_length"] == 3
    assert mha_res["num_heads"] == 2
    assert mha_res["d_k"] == 4  # 8 // 2
    assert len(mha_res["heads"]) == 2

    # Her head bağımsız bir attention matrisine sahip
    for head in mha_res["heads"]:
        assert len(head["attention_matrix"]) == 3
        assert len(head["output_matrix"][0]) == 4

    # Concat şekli [T, d_model] = [3, 8]
    assert mha_res["concat_shape"] == [3, 8]
    assert len(mha_res["final_output"]) == 3
    assert len(mha_res["final_output"][0]) == 8

    # Parametre hesabı: 2 * (8*4*3) + (8*8) = 192 + 64 = 256
    assert mha_res["total_parameters"] == 256

    # Bölünemeyen head sayısı ValueError fırlatmalı
    with pytest.raises(ValueError):
        MultiHeadAttentionOps.simulate_mha(tokens, d_model=7, num_heads=2)


def test_flash_attention_pedagogy():
    comp = FlashAttentionPedagogy.compare_mechanisms(seq_len=2048, d_model=64)
    assert comp["sequence_length"] == 2048
    # 2048 * 2048 * 2 bytes = 8,388,608 bytes = 8 MB
    assert comp["standard_attention"]["hbm_memory_mb"] == 8.0
    assert comp["flash_attention"]["hbm_memory_mb"] == 0.0
    assert "tiling" in comp["flash_attention"]["technique"].lower()
