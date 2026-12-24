"""
Local AI Research Lab - Faz 11: Fine-Tuning Lab & Model Adaptasyonu
Bölüm 37: LoRA (Low-Rank Adaptation) Motoru
"""

import math
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LoRAConfig:
    """LoRA Hiperparametre Konfigürasyonu"""
    r: int = 8  # Düşük rank boyutu (tipik: 4, 8, 16, 32)
    lora_alpha: float = 16.0  # Ölçekleme katsayısı (scaling: alpha / r)
    target_modules: List[str] = field(
        default_factory=lambda: ["c_attn", "c_proj", "q_proj", "v_proj", "out_proj"]
    )
    lora_dropout: float = 0.05
    merge_weights: bool = False

    @property
    def scaling(self) -> float:
        return self.lora_alpha / self.r if self.r > 0 else 1.0


class LoRALinear(nn.Module):
    """
    LoRA Katmanı:
    W_0 (frozen) ağırlık matrisine düşük ranklı Delta W = (alpha / r) * (B * A) ekler.
    Forward:
        h = W_0 x + (alpha / r) * (x A^T) B^T
    """

    def __init__(
        self,
        base_layer: nn.Linear,
        r: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.05,
        merge_weights: bool = False,
    ):
        super().__init__()
        self.base_layer = base_layer
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / r if r > 0 else 1.0
        self.merged = False
        self.merge_weights = merge_weights

        # Ana model ağırlıklarını dondur (requires_grad = False)
        self.base_layer.weight.requires_grad = False
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad = False

        if r > 0:
            # LoRA A matrisi: Gaussian N(0, 1/r) ile başlar
            self.lora_A = nn.Parameter(torch.empty(r, self.in_features))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

            # LoRA B matrisi: Sıfır ile başlar (eğitim başında Delta W = 0)
            self.lora_B = nn.Parameter(torch.zeros(self.out_features, r))

            self.dropout = nn.Dropout(p=lora_dropout) if lora_dropout > 0.0 else nn.Identity()
        else:
            self.register_parameter("lora_A", None)
            self.register_parameter("lora_B", None)
            self.dropout = nn.Identity()

    def merge(self) -> None:
        """LoRA adaptörünü ana ağırlıkla birleştirir: W_0 = W_0 + (alpha / r) * B * A"""
        if self.r > 0 and not self.merged:
            delta_w = (self.lora_B @ self.lora_A) * self.scaling
            self.base_layer.weight.data.add_(delta_w)
            self.merged = True

    def unmerge(self) -> None:
        """Birleştirilmiş ağırlığı geri çözer: W_0 = W_0 - (alpha / r) * B * A"""
        if self.r > 0 and self.merged:
            delta_w = (self.lora_B @ self.lora_A) * self.scaling
            self.base_layer.weight.data.sub_(delta_w)
            self.merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Eğer birleştirilmişse doğrudan base_layer forward yapılır (sıfır ek inferans gecikmesi)
        if self.merged or self.r == 0:
            return self.base_layer(x)

        # Standart forward: W_0 x
        result = self.base_layer(x)

        # LoRA adaptörü: (alpha / r) * ((dropout(x) @ A^T) @ B^T)
        lora_out = (self.dropout(x) @ self.lora_A.T) @ self.lora_B.T
        result = result + lora_out * self.scaling
        return result


def inject_lora_into_model(model: nn.Module, config: LoRAConfig) -> Dict[str, Any]:
    """
    Model içerisindeki hedef modülleri (target_modules) tespit eder,
    ana model ağırlıklarını dondurur ve LoRALinear katmanlarını enjekte eder.
    """
    # 1. Tüm ana parametreleri dondur
    for param in model.parameters():
        param.requires_grad = False

    total_base_params = sum(p.numel() for p in model.parameters())
    injected_count = 0
    lora_params = 0

    # 2. Modülleri dolaşarak target_modules ile eşleşen Linear katmanları değiştir
    for name, module in list(model.named_modules()):
        for child_name, child_module in list(module.named_children()):
            if isinstance(child_module, nn.Linear):
                # Hedef modül ismi kontrolü
                is_target = any(tgt in f"{name}.{child_name}" or tgt == child_name for tgt in config.target_modules)
                if is_target:
                    lora_layer = LoRALinear(
                        base_layer=child_module,
                        r=config.r,
                        lora_alpha=config.lora_alpha,
                        lora_dropout=config.lora_dropout,
                        merge_weights=config.merge_weights,
                    )
                    setattr(module, child_name, lora_layer)
                    injected_count += 1
                    # A ve B parametrelerini topla
                    lora_params += lora_layer.lora_A.numel() + lora_layer.lora_B.numel()

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    trainable_pct = (trainable_params / max(1, total_base_params)) * 100

    return {
        "status": "success",
        "injected_layers_count": injected_count,
        "total_model_params": total_base_params,
        "lora_trainable_params": trainable_params,
        "trainable_percentage": round(trainable_pct, 3),
        "param_reduction_ratio": round(total_base_params / max(1, trainable_params), 1),
        "rank": config.r,
        "alpha": config.lora_alpha,
        "scaling": config.scaling,
        "target_modules": config.target_modules,
    }


def merge_all_lora(model: nn.Module) -> int:
    """Tüm modeldeki LoRA katmanlarını ana ağırlıklarla birleştirir."""
    merged_count = 0
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.merge()
            merged_count += 1
    return merged_count


def unmerge_all_lora(model: nn.Module) -> int:
    """Tüm modeldeki birleştirilmiş LoRA katmanlarını çözer."""
    unmerged_count = 0
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.unmerge()
            unmerged_count += 1
    return unmerged_count


def extract_lora_weights(model: nn.Module) -> Dict[str, torch.Tensor]:
    """
    Yalnızca eğitilen LoRA A ve B matrislerini içeren hafif adaptör state_dict'ini ayıklar.
    """
    adapter_dict: Dict[str, torch.Tensor] = {}
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            if module.lora_A is not None:
                adapter_dict[f"{name}.lora_A"] = module.lora_A.data.cpu()
            if module.lora_B is not None:
                adapter_dict[f"{name}.lora_B"] = module.lora_B.data.cpu()
    return adapter_dict
