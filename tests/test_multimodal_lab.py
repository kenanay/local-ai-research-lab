"""
Local AI Research Lab - Faz 12: Multimodal & Vision-Language Models (VLM)
Birim Test Paketi (Unit Tests)
"""

import os
import torch
import pytest
from src.multimodal import (
    ImageMetadata,
    ImagePatchExtractor,
    PatchEmbed,
    VisionEncoder,
    MultimodalProjector,
    VLMDatasetManager,
    VLMPipeline,
)


def test_image_patch_extraction_and_reconstruction():
    """
    Bölüm 39: Görüntü Yamalama (Patchify) ve Geri Birleştirme Testi.
    224x224x3 görüntü -> 14x14 = 196 yama (yama boyutu: 16x16x3 = 768).
    """
    img = torch.rand(3, 224, 224)
    patches, stats = ImagePatchExtractor.extract_patches(img, patch_size=16)

    assert patches.shape == (1, 196, 768), f"Beklenen (1, 196, 768), alınan: {patches.shape}"
    assert stats["num_patches"] == 196
    assert stats["patch_dim"] == 768
    assert stats["grid_h"] == 14
    assert stats["grid_w"] == 14

    # Geri Birleştirme
    reconstructed = ImagePatchExtractor.reconstruct_from_patches(
        patches, grid_h=14, grid_w=14, channels=3, patch_size=16
    )
    assert reconstructed.shape == (1, 3, 224, 224)
    # Rekonstrüksiyon tam olmalı
    diff = (img.unsqueeze(0) - reconstructed).abs().max().item()
    assert diff < 1e-6, f"Rekonstrüksiyon hatası çok yüksek: {diff}"

    # Sentetik Görüntü ve Metadata Testi (Bölüm 41)
    syn_tensor, meta = ImagePatchExtractor.create_synthetic_image("transformer_architecture", 224, 224)
    assert syn_tensor.shape == (3, 224, 224)
    assert meta.id.startswith("IMG-")
    assert meta.width == 224
    assert meta.height == 224
    assert len(meta.sha256) == 64
    assert "Transformer" in meta.caption


def test_vision_encoder_vit_forward():
    """
    Bölüm 40: Vision Transformer (ViT) İleri Geçiş ve Belirteç Üretim Testi.
    """
    encoder = VisionEncoder(
        img_size=224,
        patch_size=16,
        in_chans=3,
        embed_dim=128,
        depth=2,
        num_heads=4,
        include_cls_token=True
    )
    img_batch = torch.randn(2, 3, 224, 224)
    out = encoder(img_batch)

    assert "patch_tokens" in out
    assert "cls_token" in out
    assert "all_tokens" in out

    # 196 yama belirteci
    assert out["patch_tokens"].shape == (2, 196, 128)
    # [CLS] belirteci
    assert out["cls_token"].shape == (2, 128)
    # Toplam 197 belirteç (1 CLS + 196 patch)
    assert out["all_tokens"].shape == (2, 197, 128)

    stats = encoder.get_stats()
    assert stats["num_patches"] == 196
    assert stats["embed_dim"] == 128
    assert stats["total_parameters"] > 0


def test_multimodal_projector_alignment():
    """
    Bölüm 40: Multimodal Projeksiyon Katmanı (Vision -> LLM Token Space) Testi.
    """
    vision_dim = 128
    text_dim = 256
    visual_tokens = torch.randn(2, 196, vision_dim)

    # 1. Linear Mod
    linear_proj = MultimodalProjector(vision_dim=vision_dim, text_dim=text_dim, mode="linear")
    out_linear = linear_proj(visual_tokens)
    assert out_linear.shape == (2, 196, text_dim)

    # 2. 2-Katmanlı MLP Mod (Modern VLM Standardı)
    mlp_proj = MultimodalProjector(vision_dim=vision_dim, text_dim=text_dim, mode="mlp")
    out_mlp = mlp_proj(visual_tokens)
    assert out_mlp.shape == (2, 196, text_dim)

    # Analiz
    analysis = mlp_proj.analyze_alignment(visual_tokens, out_mlp)
    assert analysis["mode"] == "mlp"
    assert analysis["vision_dim"] == 128
    assert analysis["text_dim"] == 256
    assert analysis["norm_expansion_ratio"] > 0

    # Hatalı mod kontrolü
    with pytest.raises(ValueError):
        MultimodalProjector(mode="invalid_mode")


def test_vlm_dataset_loading_and_format(tmp_path):
    """
    Bölüm 40 & 41: VLM Veri Seti Okuma ve Şema Doğrulama Testi.
    """
    test_file = str(tmp_path / "vlm_test.jsonl")
    path = VLMDatasetManager.ensure_default_dataset(test_file)
    assert os.path.exists(path)

    items = VLMDatasetManager.load_dataset(test_file)
    assert len(items) >= 5, "En az 5 pedagojik VLM örneği bulunmalı"

    first = items[0]
    assert first.id == "VLM-001"
    assert len(first.images) >= 1
    assert len(first.messages) >= 2
    assert first.messages[0].role == "user"
    assert first.messages[1].role == "assistant"

    # Kullanıcı içeriğinde görsel belirteci bulunmalı
    has_image_tag = any(c.get("type") == "image" for c in first.messages[0].content)
    assert has_image_tag, "User mesajında type='image' içeriği bulunmalı"

    # Metadata kontrolü
    meta = first.metadata
    assert meta is not None
    assert "caption" in meta
    assert "sha256" in meta


def test_vlm_pipeline_and_vqa():
    """
    Bölüm 40: Uçtan Uca VLM Pipeline & Görsel Soru Cevaplama Testi.
    """
    pipeline = VLMPipeline(vision_dim=128, text_dim=256)

    img, meta = ImagePatchExtractor.create_synthetic_image("transformer_architecture", 224, 224)
    question = "Bu diyagramdaki artık bağlantının (residual connection) görevi nedir?"

    # Giriş işleme
    mm_input = pipeline.process_multimodal_input(img, question)
    assert mm_input["num_visual_tokens"] == 196
    assert mm_input["total_multimodal_tokens"] > 196
    assert mm_input["visual_tokens_shape"] == [1, 196, 256]

    # VQA Çıkarımı
    vqa_res = pipeline.generate_vqa(img, question, meta.to_dict())
    assert "multimodal_grounded_answer" in vqa_res
    assert "text_only_blind_answer" in vqa_res
    assert "visual_evidence" in vqa_res

    # Yanıtta görsel bağlam yer almalı
    assert "residual" in vqa_res["multimodal_grounded_answer"].lower() or "artık" in vqa_res["multimodal_grounded_answer"].lower()
    assert vqa_res["stats"]["visual_grounding_score"] >= 0.8
    assert vqa_res["stats"]["hallucination_reduction_pct"] > 50.0

    # Diğer VQA senaryoları (Loss, Flash, Generic, None Image)
    loss_vqa = pipeline.generate_vqa(img, "Eğitim loss ve yakınsama durumu nedir?")
    assert "loss" in loss_vqa["multimodal_grounded_answer"].lower() or "kayıp" in loss_vqa["multimodal_grounded_answer"].lower()

    flash_vqa = pipeline.generate_vqa(img, "Flash attention ve SRAM karolama nasıl çalışır?")
    assert "flash" in flash_vqa["multimodal_grounded_answer"].lower() or "sram" in flash_vqa["multimodal_grounded_answer"].lower()

    gen_vqa = pipeline.generate_vqa(None, "Bu görseldeki şekiller nedir?")
    assert len(gen_vqa["multimodal_grounded_answer"]) > 20


def test_image_patch_padding_and_categories():
    """
    Padding gerektiren görüntüler ve farklı sentetik görsel kategorileri testi.
    """
    # 220x220 görüntü 16'ya tam bölünmez, padding gerekir
    img_odd = torch.rand(3, 220, 220)
    patches, stats = ImagePatchExtractor.extract_patches(img_odd, patch_size=16)
    assert patches.shape[0] == 1
    assert stats["original_height"] == 224  # padlendi 224'e

    # loss_curve ve generic kategorileri
    img_loss, meta_loss = ImagePatchExtractor.create_synthetic_image("loss_curve", 224, 224)
    assert "Kayıp" in meta_loss.caption or "Loss" in meta_loss.caption

    img_gen, meta_gen = ImagePatchExtractor.create_synthetic_image("generic_pattern", 224, 224)
    assert "Görsel" in meta_gen.caption

