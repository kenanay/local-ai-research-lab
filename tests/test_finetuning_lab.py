"""
Local AI Research Lab - Faz 11: Fine-Tuning Lab & Model Adaptasyonu Unit Tests
"""

import math
import torch
import torch.nn as nn
import numpy as np
import pytest

from src.finetuning import (
    LoRAConfig,
    LoRALinear,
    inject_lora_into_model,
    merge_all_lora,
    unmerge_all_lora,
    extract_lora_weights,
    QLoRASimulator,
    NF4_QUANTILES,
    SFTDatasetBuilder,
    SFTTrainerSimulation,
)


def test_lora_linear_forward_and_scaling():
    torch.manual_seed(42)
    in_dim, out_dim = 32, 64
    base_linear = nn.Linear(in_dim, out_dim)

    # Başlangıçta base weight'in forward çıktısı
    x = torch.randn(4, in_dim)
    with torch.no_grad():
        base_out = base_linear(x)

    # LoRA Katmanı oluştur (r=4, alpha=8.0 -> scaling = 2.0)
    lora_layer = LoRALinear(base_linear, r=4, lora_alpha=8.0, lora_dropout=0.0)

    # 1. Base weights dondurulmuş olmalıdır
    assert lora_layer.base_layer.weight.requires_grad is False
    assert lora_layer.lora_A.requires_grad is True
    assert lora_layer.lora_B.requires_grad is True

    # 2. Başlangıçta B=0 olduğu için Delta W = 0 olmalı ve çıktı base_out ile birebir aynı olmalıdır
    lora_out_initial = lora_layer(x)
    assert torch.allclose(lora_out_initial, base_out, atol=1e-5)

    # 3. B matrisine küçük bir değer verelim, çıktı değişmeli
    with torch.no_grad():
        lora_layer.lora_B.fill_(0.1)

    lora_out_adapted = lora_layer(x)
    assert not torch.allclose(lora_out_adapted, base_out, atol=1e-3)

    # 4. Merge testi
    lora_layer.merge()
    assert lora_layer.merged is True
    merged_direct_out = lora_layer(x)
    assert torch.allclose(merged_direct_out, lora_out_adapted, atol=1e-4)

    # 5. Unmerge testi
    lora_layer.unmerge()
    assert lora_layer.merged is False
    unmerged_out = lora_layer(x)
    assert torch.allclose(unmerged_out, lora_out_adapted, atol=1e-4)


def test_inject_lora_into_model():
    torch.manual_seed(42)

    # Basit bir 2-katmanlı ağ
    class TinyMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.c_attn = nn.Linear(32, 32)
            self.c_proj = nn.Linear(32, 16)
            self.out_head = nn.Linear(16, 4)

        def forward(self, x):
            return self.out_head(torch.relu(self.c_proj(self.c_attn(x))))

    model = TinyMLP()
    config = LoRAConfig(r=4, lora_alpha=8.0, target_modules=["c_attn", "c_proj"])

    res = inject_lora_into_model(model, config)

    assert res["status"] == "success"
    assert res["injected_layers_count"] == 2
    assert res["trainable_percentage"] < 50.0

    # Modeldeki c_attn ve c_proj LoRALinear olmalı, out_head standart nn.Linear kalmalı
    assert isinstance(model.c_attn, LoRALinear)
    assert isinstance(model.c_proj, LoRALinear)
    assert isinstance(model.out_head, nn.Linear)

    # Yalnızca LoRA parametreleri gradyan gerektirmeli
    trainable_params = [name for name, p in model.named_parameters() if p.requires_grad]
    assert all("lora_" in name for name in trainable_params)

    # Ağırlık ayıklama
    adapter_weights = extract_lora_weights(model)
    assert len(adapter_weights) == 4  # 2 katman x (A ve B)
    assert "c_attn.lora_A" in adapter_weights
    assert "c_proj.lora_B" in adapter_weights

    # Merge all
    merged_cnt = merge_all_lora(model)
    assert merged_cnt == 2
    unmerged_cnt = unmerge_all_lora(model)
    assert unmerged_cnt == 2


def test_qlora_nf4_quantization_and_vram():
    # 1. NF4 Kuantizasyon Simülasyonu
    np.random.seed(42)
    weights = np.random.randn(256).astype(np.float32)

    quant_res = QLoRASimulator.quantize_simulate_nf4(weights)
    assert quant_res["compression_ratio"].startswith("4.0x")
    assert quant_res["memory_reduction_pct"] == 75.0
    assert quant_res["mse_reconstruction_loss"] < 0.15
    assert len(NF4_QUANTILES) == 16

    # 2. VRAM Hesaplayıcı (20M parametre için)
    vram_20m = QLoRASimulator.calculate_vram_footprint(param_count_m=20.0, lora_rank=8)
    assert vram_20m["full_fine_tuning"]["total_vram_gb"] > vram_20m["lora"]["total_vram_gb"]
    assert vram_20m["lora"]["total_vram_gb"] > vram_20m["qlora"]["total_vram_gb"]
    assert vram_20m["qlora"]["vram_saving_pct"] > 60.0

    # 3. Kıyaslama Tablosu
    table = QLoRASimulator.get_scaling_benchmark_table()
    assert len(table) == 4
    assert table[0]["model"] == "MiniGPT-20M"
    assert "GB" in table[0]["qlora_vram"]


def test_sft_dataset_builder_and_masking():
    messages = [
        {"role": "system", "content": "Sen yardımcı bir asistanısın."},
        {"role": "user", "content": "Attention nedir?"},
        {"role": "assistant", "content": "Attention mekanizması kelimeler arasındaki ilişkiyi modeller."},
    ]

    prompt, target, stats = SFTDatasetBuilder.format_chatml(messages)

    assert "<|im_start|>system" in prompt
    assert "<|im_start|>user" in prompt
    assert "<|im_start|>assistant" in prompt
    assert "kelimeler arasındaki ilişkiyi" in target
    assert stats["masked_prompt_tokens"] > 0
    assert stats["active_target_tokens"] > 0
    assert stats["mask_ratio_pct"] > 0

    # JSONL yükleme testi
    items = SFTDatasetBuilder.load_dataset("datasets/sft/messages.jsonl")
    assert len(items) >= 4
    assert items[0].id == 1
    assert len(items[0].messages) == 3


def test_sft_trainer_simulation():
    train_res = SFTTrainerSimulation.simulate_training_run(
        epochs=2,
        steps_per_epoch=10,
        learning_rate=2e-4,
        lora_rank=8,
    )

    assert train_res["total_steps"] == 20
    assert train_res["initial_loss"] > train_res["final_loss"]
    assert train_res["loss_reduction_pct"] > 40.0
    assert len(train_res["training_history"]) == 20
    assert "before_lora_output" in train_res["eval_comparison"]
    assert "after_lora_output" in train_res["eval_comparison"]
