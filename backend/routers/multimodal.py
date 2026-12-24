"""Multimodal and Vision-Language Model (VLM) Lab endpoints."""

import logging
import os
from typing import Any, Dict, List, Optional

import torch
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.core.state import app_state
from src.multimodal import (
    ImageMetadata,
    ImagePatchExtractor,
    MultimodalProjector,
    PatchEmbed,
    VisionEncoder,
    ViTAttention,
    ViTBlock,
    VLMDatasetManager,
    VLMItem,
    VLMMessage,
    VLMPipeline,
)

logger = logging.getLogger(__name__)
router = APIRouter(tags=["multimodal"])

# ============================================================================
# Faz 12: Multimodal & Vision-Language Models (VLM)
# ============================================================================

class PatchifyRequest(BaseModel):
    category: str = Field(default="transformer_architecture")
    width: int = Field(default=224, ge=64, le=1024)
    height: int = Field(default=224, ge=64, le=1024)
    patch_size: int = Field(default=16, ge=4, le=64)


class EncodeProjectRequest(BaseModel):
    vision_dim: int = Field(default=384, ge=64, le=1024)
    text_dim: int = Field(default=768, ge=128, le=2048)
    mode: str = Field(default="mlp")  # "linear" or "mlp"
    depth: int = Field(default=4, ge=1, le=12)
    num_heads: int = Field(default=6, ge=1, le=16)


class VQARequest(BaseModel):
    sample_id: Optional[str] = Field(default="VLM-001")
    custom_question: Optional[str] = None
    category: Optional[str] = None


# Örnek aktif pipeline örneği


@router.get("/api/v1/multimodal/configs")
def get_multimodal_configs() -> Dict[str, Any]:
    """
    Bölüm 39 & 40: Multimodal & VLM Mimarisi Temel Konfigürasyonları ve Standartları.
    """
    return {
        "modalities": [
            {"name": "Text", "description": "Metin belirteç dizisi (Token Embeddings)"},
            {"name": "Image", "description": "2D Görsel yamaları (ViT Patches: 16x16)"},
            {"name": "Audio", "description": "Spektrogram veya ses dalga formları (Gelecek Sürüm)"},
            {"name": "Video", "description": "Zamansal görüntü kareleri dizisi (Gelecek Sürüm)"},
            {"name": "Table", "description": "Yapılandırılmış sütun ve satır verileri"}
        ],
        "vit_resolutions": [
            {"resolution": "224x224", "patch_size": 16, "num_patches": 196, "use_case": "Standart ViT-Base, hızlı ve düşük bellek"},
            {"resolution": "336x336", "patch_size": 14, "num_patches": 576, "use_case": "LLaVA-1.5 standardı, detaylı doküman ve OCR"},
            {"resolution": "448x448", "patch_size": 14, "num_patches": 1024, "use_case": "Yüksek çözünürlüklü tıbbi ve teknik diyagram"}
        ],
        "projector_modes": [
            {"mode": "linear", "name": "Linear Projection (W_proj)", "description": "Tek katmanlı doğrudan afin dönüşüm"},
            {"mode": "mlp", "name": "2-Layer MLP (Linear + GELU + Linear)", "description": "Modern VLM standardı; doğrusal olmayan anlamsal köprü"}
        ],
        "pipeline_stages": [
            {"step": 1, "name": "Patch Extraction", "formula": "Image (H, W, C) -> N x (P^2 * C)"},
            {"step": 2, "name": "Vision Encoder", "formula": "Linear(Patch) + Pos_Embed -> ViT Transformer -> Visual Tokens (D_vis)"},
            {"step": 3, "name": "Multimodal Projector", "formula": "Projector(Visual Tokens) -> LLM Token Space (D_text)"},
            {"step": 4, "name": "Multimodal Fusion", "formula": "Concat([Visual Tokens, Text Tokens]) -> Transformer Decoder -> Grounded Answer"}
        ]
    }


@router.post("/api/v1/multimodal/patchify")
def extract_image_patches(req: PatchifyRequest) -> Dict[str, Any]:
    """
    Bölüm 39: Görüntüyü yamalara (patchify) ayırır ve piksel istatistiklerini döner.
    """
    img_tensor, metadata = ImagePatchExtractor.create_synthetic_image(
        category=req.category,
        width=req.width,
        height=req.height
    )
    patches, stats = ImagePatchExtractor.extract_patches(img_tensor, patch_size=req.patch_size)

    sample_patches = []
    for i in range(min(4, stats["num_patches"])):
        p_slice = patches[0, i, :8].tolist()
        sample_patches.append({
            "patch_index": i,
            "flattened_preview": [round(float(v), 3) for v in p_slice],
            "patch_mean_intensity": round(float(patches[0, i].mean()), 3)
        })

    return {
        "metadata": metadata.to_dict(),
        "stats": stats,
        "sample_patches": sample_patches,
        "pedagogy": {
            "what_done": f"{req.width}x{req.height} boyutundaki görsel {req.patch_size}x{req.patch_size} boyutunda {stats['num_patches']} adet yamaya bölündü.",
            "why_done": (
                "Transformer modelleri 2D matrisleri doğrudan işleyemez; belirteç (token) dizisi bekler. "
                "Patchify işlemi görüntüyü kelimeler gibi düzleştirilmiş görsel belirteç dizisine dönüştürür."
            )
        }
    }


@router.post("/api/v1/multimodal/encode-and-project")
def encode_and_project_visual_tokens(req: EncodeProjectRequest) -> Dict[str, Any]:
    """
    Bölüm 40: ViT Vision Encoder ve Multimodal Projector ile görsel belirteçleri LLM uzayına hizalar.
    """
    img_tensor, _ = ImagePatchExtractor.create_synthetic_image("transformer_architecture", 224, 224)

    encoder = VisionEncoder(
        img_size=224,
        patch_size=16,
        embed_dim=req.vision_dim,
        depth=req.depth,
        num_heads=req.num_heads,
        include_cls_token=True
    )
    projector = MultimodalProjector(
        vision_dim=req.vision_dim,
        text_dim=req.text_dim,
        mode=req.mode
    )

    with torch.no_grad():
        enc_out = encoder(img_tensor.unsqueeze(0))
        patch_tokens = enc_out["patch_tokens"]  # (1, 196, vision_dim)
        projected = projector(patch_tokens)      # (1, 196, text_dim)

    alignment = projector.analyze_alignment(patch_tokens, projected)

    return {
        "encoder_stats": encoder.get_stats(),
        "projector_alignment": alignment,
        "tokens_summary": {
            "num_visual_tokens": patch_tokens.shape[1],
            "vision_dim": req.vision_dim,
            "text_dim": req.text_dim,
            "projected_sample_slice": [round(float(x), 4) for x in projected[0, 0, :6].tolist()]
        },
        "pedagogy": {
            "what_done": f"ViT {req.vision_dim}D uzayında {patch_tokens.shape[1]} belirteç üretti; {req.mode.upper()} Projector bunları LLM'in {req.text_dim}D uzayına projekte etti.",
            "why_done": "Vision Encoder ve LLM farklı vektör uzaylarında eğitilmiştir. Projector katmanı anlamsal bir köprü kurarak görsel semantiği LLM'in anlayabileceği formata dönüştürür."
        }
    }


@router.get("/api/v1/multimodal/samples")
def get_vlm_dataset_samples() -> Dict[str, Any]:
    """
    Bölüm 40 & 41: VLM çok modlu veri seti örneklerini ve görsel metadata kataloğunu getirir.
    """
    filepath = os.path.join(os.path.dirname(__file__), "..", "datasets", "multimodal", "vlm_samples.jsonl")
    filepath = os.path.normpath(filepath)

    items = VLMDatasetManager.load_dataset(filepath)
    return {
        "count": len(items),
        "samples": [it.to_dict() for it in items],
        "schema_standard": {
            "image_metadata_fields": ["id", "path", "mime_type", "width", "height", "sha256", "caption", "ocr_text", "source", "license", "document_id"],
            "messages_structure": "role (user/assistant) with content items of type 'image' or 'text'"
        }
    }


@router.post("/api/v1/multimodal/vqa-generate")
def generate_vqa_response(req: VQARequest) -> Dict[str, Any]:
    """
    Bölüm 40: Görsel Soru Cevaplama (Visual QA) çıkarımı ve Grounded vs Blind yanıt karşılaştırması.
    """
    filepath = os.path.join(os.path.dirname(__file__), "..", "datasets", "multimodal", "vlm_samples.jsonl")
    filepath = os.path.normpath(filepath)
    items = VLMDatasetManager.load_dataset(filepath)

    selected_item = None
    if req.sample_id:
        for it in items:
            if it.id == req.sample_id:
                selected_item = it
                break

    if selected_item is None and items:
        selected_item = items[0]

    category = req.category or "transformer_architecture"
    if selected_item and selected_item.images:
        if "loss" in selected_item.images[0]:
            category = "loss_curve"
        elif "transformer" in selected_item.images[0]:
            category = "transformer_architecture"

    img_tensor, meta = ImagePatchExtractor.create_synthetic_image(category, 224, 224)

    question = req.custom_question
    if not question and selected_item and selected_item.messages:
        for msg in selected_item.messages:
            if msg.role == "user":
                for c in msg.content:
                    if c.get("type") == "text":
                        question = c.get("text")
                        break

    if not question:
        question = "Bu görseldeki ana bileşenleri açıkla."

    meta_dict = selected_item.metadata if (selected_item and selected_item.metadata) else meta.to_dict()

    vqa_result = app_state.active_vlm_pipeline.generate_vqa(
        image_tensor=img_tensor,
        question=question,
        metadata=meta_dict
    )

    return {
        "sample_id": selected_item.id if selected_item else "CUSTOM",
        "category": category,
        "metadata": meta_dict,
        "result": vqa_result
    }


