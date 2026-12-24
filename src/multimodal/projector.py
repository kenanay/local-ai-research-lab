"""
Local AI Research Lab - Faz 12: Multimodal & Vision-Language Models (VLM)
Bölüm 40: Multimodal Projeksiyon Katmanı (Vision-to-Text Projector)
"""

from typing import Dict, Any, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultimodalProjector(nn.Module):
    """
    Bölüm 40: Multimodal Projeksiyon Katmanı (Vision -> LLM Token Space):
    Görsel kodlayıcıdan (Vision Encoder) çıkan D_vision boyutlu görsel belirteçleri,
    büyük dil modelinin (LLM) D_text boyutlu metin embedding uzayına hizalar.
    """
    def __init__(
        self,
        vision_dim: int = 384,
        text_dim: int = 768,
        mode: str = "mlp",  # "linear", "mlp"
        dropout: float = 0.0
    ):
        super().__init__()
        self.vision_dim = vision_dim
        self.text_dim = text_dim
        self.mode = mode

        if mode == "linear":
            # Doğrudan tek katmanlı lineer dönüşüm
            self.net = nn.Linear(vision_dim, text_dim)
        elif mode == "mlp":
            # 2 Katmanlı MLP (LLaVA-1.5 / modern VLM standardı)
            hidden_dim = text_dim
            self.net = nn.Sequential(
                nn.Linear(vision_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, text_dim)
            )
        else:
            raise ValueError(f"Bilinmeyen projeksiyon modu: {mode}. 'linear' veya 'mlp' olmalı.")

    def forward(self, visual_tokens: torch.Tensor) -> torch.Tensor:
        """
        Girdi: (B, N_patches, vision_dim)
        Çıktı: (B, N_patches, text_dim) -> LLM token embedding uzayıyla birebir uyumlu
        """
        return self.net(visual_tokens)

    def analyze_alignment(
        self,
        visual_tokens: torch.Tensor,
        projected_tokens: torch.Tensor
    ) -> Dict[str, Any]:
        """
        Projeksiyon öncesi ve sonrası boyut, norm ve istatistiki dönüşümü hesaplar.
        """
        v_norm = visual_tokens.norm(dim=-1).mean().item()
        p_norm = projected_tokens.norm(dim=-1).mean().item()

        return {
            "mode": self.mode,
            "vision_dim": self.vision_dim,
            "text_dim": self.text_dim,
            "input_shape": list(visual_tokens.shape),
            "projected_shape": list(projected_tokens.shape),
            "input_mean_norm": round(v_norm, 4),
            "projected_mean_norm": round(p_norm, 4),
            "norm_expansion_ratio": round(p_norm / max(1e-6, v_norm), 4),
            "formula": (
                "X_text_tokens = Linear(GELU(Linear(X_vision_tokens)))"
                if self.mode == "mlp" else
                "X_text_tokens = W_proj @ X_vision_tokens"
            ),
            "pedagogy": (
                f"{self.vision_dim} boyutlu görsel uzay, LLM'in {self.text_dim} boyutlu metin uzayına eşlendi. "
                "Böylece görsel belirteçler Transformer blokları içinde normal kelime belirteçleri gibi dikkat (attention) alabilir."
            )
        }
