"""
Local AI Research Lab - Faz 12: Multimodal & Vision-Language Models (VLM)
Bölüm 40: Vision Transformer (ViT) Encoder Mimarisi
"""

import math
from typing import Dict, Any, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEmbed(nn.Module):
    """
    2D Görüntüyü Yamalara Bölüp Vektör Uzayına Yansıtıcı (Patch Embedding):
    (B, C, H, W) -> (B, N, D_vision)
    """
    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_chans: int = 3,
        embed_dim: int = 384
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = (img_size // patch_size, img_size // patch_size)
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.patch_dim = patch_size * patch_size * in_chans

        # Çakışmasız konvolüsyon ile doğrudan patch projeksiyonu (veya linear layer)
        self.proj = nn.Conv2d(
            in_chans,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        # (B, D, grid_h, grid_w)
        x = self.proj(x)
        # (B, D, N) -> (B, N, D)
        x = x.flatten(2).transpose(1, 2)
        return x


class ViTAttention(nn.Module):
    """
    Vision Transformer Çok Başlı Dikkat Mekanizması (Multi-Head Self-Attention).
    """
    def __init__(self, dim: int, num_heads: int = 6, qkv_bias: bool = True):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, num_heads, N, head_dim)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)

        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        out = self.proj(out)
        return out, attn


class ViTBlock(nn.Module):
    """
    Vision Transformer Bloğu (Pre-LN Transformer Layer).
    """
    def __init__(self, dim: int, num_heads: int = 6, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = ViTAttention(dim, num_heads=num_heads)
        self.norm2 = nn.LayerNorm(dim)

        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(mlp_hidden_dim, dim)
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        normed_x = self.norm1(x)
        attn_out, attn_weights = self.attn(normed_x)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x, attn_weights


class VisionEncoder(nn.Module):
    """
    Bölüm 40: Vision Transformer (ViT) Görüntü Kodlayıcı:
    Görüntü tensörünü alır, yamalara böler, pozisyonel kodlama ekler ve
    görsel belirteç dizisi (visual tokens) üretir.
    """
    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_chans: int = 3,
        embed_dim: int = 384,
        depth: int = 4,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        include_cls_token: bool = True
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        if embed_dim % num_heads != 0:
            for h in [8, 6, 4, 2, 1]:
                if embed_dim % h == 0:
                    num_heads = h
                    break
        self.depth = depth
        self.num_heads = num_heads
        self.include_cls_token = include_cls_token

        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim
        )
        num_patches = self.patch_embed.num_patches
        self.num_patches = num_patches

        # [CLS] Token
        if include_cls_token:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
            total_tokens = num_patches + 1
        else:
            self.cls_token = None
            total_tokens = num_patches

        # Pozisyonel Kodlama (Öğrenilebilir)
        self.pos_embed = nn.Parameter(torch.randn(1, total_tokens, embed_dim) * 0.02)

        # Transformer Katmanları
        self.blocks = nn.ModuleList([
            ViTBlock(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> Dict[str, Any]:
        """
        x: (B, C, H, W)
        Döner:
          - visual_tokens: (B, num_patches, embed_dim)
          - cls_token: (B, embed_dim) [opsiyonel]
          - all_tokens: (B, total_tokens, embed_dim)
        """
        B = x.shape[0]
        # (B, num_patches, embed_dim)
        patches = self.patch_embed(x)

        if self.include_cls_token and self.cls_token is not None:
            cls_tokens = self.cls_token.expand(B, -1, -1)
            tokens = torch.cat((cls_tokens, patches), dim=1)
        else:
            tokens = patches

        # Pozisyonel kodlama ekle
        tokens = tokens + self.pos_embed

        last_attn = None
        for block in self.blocks:
            tokens, last_attn = block(tokens)

        tokens = self.norm(tokens)

        if self.include_cls_token:
            cls_out = tokens[:, 0]
            patch_out = tokens[:, 1:]
        else:
            cls_out = tokens.mean(dim=1)
            patch_out = tokens

        return {
            "patch_tokens": patch_out,
            "cls_token": cls_out,
            "all_tokens": tokens,
            "num_patches": self.num_patches,
            "embed_dim": self.embed_dim,
            "last_attention": last_attn,
        }

    def get_stats(self) -> Dict[str, Any]:
        total_params = sum(p.numel() for p in self.parameters())
        return {
            "img_size": f"{self.img_size}x{self.img_size}",
            "patch_size": f"{self.patch_size}x{self.patch_size}",
            "num_patches": self.num_patches,
            "embed_dim": self.embed_dim,
            "depth": self.depth,
            "num_heads": self.num_heads,
            "total_parameters": total_params,
            "include_cls_token": self.include_cls_token,
        }
