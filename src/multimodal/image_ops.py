"""
Local AI Research Lab - Faz 12: Multimodal & Vision-Language Models (VLM)
Bölüm 39 & 41: Görüntü İşleme, Patchify (Yamalama) ve Görsel Veri Yönetimi
"""

import hashlib
import os
from dataclasses import dataclass, asdict
from typing import Dict, Any, List, Optional, Tuple
import torch
import torch.nn.functional as F
import numpy as np


@dataclass
class ImageMetadata:
    """
    Bölüm 41: Görsel Veri Yönetimi Standardı:
    Her görsel için zorunlu metadata şeması.
    """
    id: str
    path: str
    mime_type: str
    width: int
    height: int
    sha256: str
    caption: str
    ocr_text: str
    source: str
    license: str
    document_id: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ImagePatchExtractor:
    """
    Bölüm 39: Vision Transformer (ViT) Öncesi Görüntü Yamalama (Patchify) Motoru:
    Görüntüyü (H x W x C) N adet (P x P x C) boyutunda düzleştirilmiş görsel belirteçlere (visual tokens) ayırır.
    """

    @classmethod
    def extract_patches(
        cls,
        image: torch.Tensor,
        patch_size: int = 16
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        Görüntü tensörünü patch'lere ayırır.
        Girdi: (C, H, W) veya (B, C, H, W)
        Çıktı: (B, N, P * P * C) ve patch istatistikleri
        """
        if image.dim() == 3:
            image = image.unsqueeze(0)  # (1, C, H, W)

        B, C, H, W = image.shape
        if H % patch_size != 0 or W % patch_size != 0:
            # Gerekirse padding uygula
            pad_h = (patch_size - (H % patch_size)) % patch_size
            pad_w = (patch_size - (W % patch_size)) % patch_size
            image = F.pad(image, (0, pad_w, 0, pad_h), mode='constant', value=0.0)
            B, C, H, W = image.shape

        grid_h = H // patch_size
        grid_w = W // patch_size
        num_patches = grid_h * grid_w
        patch_dim = patch_size * patch_size * C

        # PyTorch unfold ile çakışmasız pencereler oluştur
        # unfold(dimension, size, step)
        # (B, C, H, W) -> patches
        patches = image.unfold(2, patch_size, patch_size).unfold(3, patch_size, patch_size)
        # (B, C, grid_h, grid_w, patch_size, patch_size)
        patches = patches.permute(0, 2, 3, 4, 5, 1).contiguous()
        # (B, grid_h, grid_w, patch_size, patch_size, C)
        flattened_patches = patches.view(B, num_patches, patch_dim)

        stats = {
            "batch_size": B,
            "channels": C,
            "original_height": H,
            "original_width": W,
            "patch_size": patch_size,
            "grid_h": grid_h,
            "grid_w": grid_w,
            "num_patches": num_patches,
            "patch_dim": patch_dim,
            "formula": f"N = (H/P) * (W/P) = ({H}/{patch_size}) * ({W}/{patch_size}) = {num_patches} patches",
            "flattened_vector_dim": f"P^2 * C = {patch_size}^2 * {C} = {patch_dim} dims"
        }

        return flattened_patches, stats

    @classmethod
    def reconstruct_from_patches(
        cls,
        patches: torch.Tensor,
        grid_h: int,
        grid_w: int,
        channels: int = 3,
        patch_size: int = 16
    ) -> torch.Tensor:
        """
        Düzleştirilmiş patch tensörünü tekrar (B, C, H, W) görüntüsüne birleştirir.
        """
        B, N, patch_dim = patches.shape
        H = grid_h * patch_size
        W = grid_w * patch_size

        patches = patches.view(B, grid_h, grid_w, patch_size, patch_size, channels)
        patches = patches.permute(0, 5, 1, 3, 2, 4).contiguous()
        image = patches.view(B, channels, H, W)
        return image

    @classmethod
    def create_synthetic_image(
        cls,
        category: str = "transformer_architecture",
        width: int = 224,
        height: int = 224
    ) -> Tuple[torch.Tensor, ImageMetadata]:
        """
        Pedagojik testler ve arayüz için deterministik sentetik görüntü tensörü ve metadata üretir.
        """
        # (3, H, W) float32 [0.0, 1.0]
        t = torch.zeros(3, height, width, dtype=torch.float32)

        if category == "transformer_architecture":
            # Katman gradyanı (Mavi/Mor arka plan + simüle kutular)
            for c in range(3):
                col_grad = torch.linspace(0.1, 0.4 + (c * 0.2), width)
                t[c] = col_grad.repeat(height, 1)
            # Blok kutuları simülasyonu
            t[:, 30:80, 50:170] = 0.85   # Attention Box
            t[:, 110:160, 50:170] = 0.70  # FFN Box
            caption = "Transformer Blok Mimarisi: Multi-Head Self-Attention ve FFN Katmanları"
            ocr_text = "Multi-Head Attention | LayerNorm | FeedForward Network | Residual Add"

        elif category == "loss_curve":
            # Koyu arka plan + azalan eğri simülasyonu
            t[0, :, :] = 0.05
            t[1, :, :] = 0.08
            t[2, :, :] = 0.12
            for x in range(width):
                decay = np.exp(-3.5 * (x / width))
                y = int(30 + decay * (height - 60))
                val = torch.tensor([0.2, 0.9, 0.4], dtype=torch.float32).unsqueeze(1)
                t[:, max(0, y-2):min(height, y+3), x] = val
            caption = "Eğitim Yakınsama Eğrisi: SFT ve LoRA Kayıp Düşüşü (3.42 -> 1.18)"
            ocr_text = "Epoch 1-3 | Loss Curve | Convergence Rate = 65.5% | Stable"

        else:
            # Standart test deseni (ızgara / grid)
            for c in range(3):
                t[c] = torch.rand(height, width) * 0.3 + 0.2
            t[:, ::16, :] = 1.0
            t[:, :, ::16] = 1.0
            caption = "Genel Çok Modlu Görsel Veri Test Örneği"
            ocr_text = "Grid Pattern | 16x16 Patches | Visual Tokens"

        # SHA256 hesabı
        raw_bytes = t.numpy().tobytes()
        sha256_hash = hashlib.sha256(raw_bytes).hexdigest()

        meta = ImageMetadata(
            id=f"IMG-{sha256_hash[:8].upper()}",
            path=f"images/{category}.png",
            mime_type="image/png",
            width=width,
            height=height,
            sha256=sha256_hash,
            caption=caption,
            ocr_text=ocr_text,
            source="Local AI Research Lab Multimodal Engine",
            license="MIT / CC-BY-4.0",
            document_id="DOC-VLM-001"
        )

        return t, meta
