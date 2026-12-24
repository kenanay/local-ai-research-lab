"""
Local AI Research Lab - Faz 11: Fine-Tuning Lab & Model Adaptasyonu
Bölüm 37: QLoRA (Quantized Low-Rank Adaptation) & VRAM Analiz Motoru
"""

import math
from dataclasses import dataclass
from typing import Dict, Any, List
import numpy as np


# 4-bit NormalFloat (NF4) Kuantizasyon Seviyeleri (Teorik Normal Dağılım Kuantilleri)
NF4_QUANTILES = [
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
    0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0
]


class QLoRASimulator:
    """
    QLoRA 4-bit NormalFloat (NF4) ve Donanım Bellek (VRAM) Hesaplayıcısı:
    Full Fine-Tuning, LoRA ve QLoRA yöntemlerinin bellek ayak izini karşılaştırır.
    """
    NF4_QUANTILES = NF4_QUANTILES


    @classmethod
    def quantize_simulate_nf4(cls, values: np.ndarray) -> Dict[str, Any]:
        """
        Girdi tensörünü 4-bit NF4 formatına simüle ederek sıkıştırır ve rekonstrüksiyon hatasını (MSE) hesaplar.
        """
        if len(values) == 0:
            return {"mse_error": 0.0, "compression_ratio": "4.0x"}

        absmax = float(np.max(np.abs(values))) or 1.0
        normalized = values / absmax

        # En yakın NF4 kuantine yuvarla
        quantized_indices = np.zeros_like(normalized, dtype=np.int32)
        dequantized = np.zeros_like(normalized, dtype=np.float32)

        nf4_arr = np.array(NF4_QUANTILES)
        for i, val in enumerate(normalized.flat):
            idx = int(np.argmin(np.abs(nf4_arr - val)))
            quantized_indices.flat[i] = idx
            dequantized.flat[i] = nf4_arr[idx]

        reconstructed = dequantized * absmax
        mse = float(np.mean((values - reconstructed) ** 2))

        return {
            "original_elements": values.size,
            "absmax_scale": round(absmax, 4),
            "compression_ratio": "4.0x (16-bit -> 4-bit)",
            "memory_reduction_pct": 75.0,
            "mse_reconstruction_loss": round(mse, 6),
            "nf4_levels": len(NF4_QUANTILES),
        }

    @classmethod
    def calculate_vram_footprint(
        cls,
        param_count_m: float,
        batch_size: int = 4,
        seq_len: int = 512,
        lora_rank: int = 8,
        hidden_dim: int = 768,
    ) -> Dict[str, Any]:
        """
        Belirli bir parametre sayısı için Full FT vs LoRA vs QLoRA VRAM tüketimini hesaplar (GB cinsinden).
        """
        n_params = param_count_m * 1e6

        # 1. Full Fine-Tuning
        # Model (FP16): 2 byte
        # Gradients (FP16): 2 byte
        # AdamW Optimizer states (FP32 master + momentum + variance): 4 + 4 + 4 = 12 byte
        # Toplam: 16 byte / parametre
        full_weights_gb = (n_params * 2) / (1024**3)
        full_grad_gb = (n_params * 2) / (1024**3)
        full_opt_gb = (n_params * 12) / (1024**3)
        # Aktivasyon belleği yaklaşık
        activation_gb = (batch_size * seq_len * hidden_dim * 16 * 2) / (1024**3)
        full_total_gb = full_weights_gb + full_grad_gb + full_opt_gb + activation_gb

        # 2. LoRA (Frozen FP16 Base + Trainable Adapters)
        # LoRA adapter parametre oranı: ~%1.5
        adapter_ratio = (2 * lora_rank) / max(1, hidden_dim)  # (in + out) * r / (in * out)
        lora_params = n_params * adapter_ratio

        lora_base_weights_gb = (n_params * 2) / (1024**3)  # Frozen FP16
        lora_adapter_weights_gb = (lora_params * 2) / (1024**3)
        lora_grad_gb = (lora_params * 2) / (1024**3)
        lora_opt_gb = (lora_params * 12) / (1024**3)
        lora_total_gb = lora_base_weights_gb + lora_adapter_weights_gb + lora_grad_gb + lora_opt_gb + activation_gb

        # 3. QLoRA (Frozen 4-bit NF4 Base + Trainable Adapters)
        # Base weights 4-bit (0.5 byte / param) + Double Quantization overhead (~0.05 byte)
        qlora_base_weights_gb = (n_params * 0.55) / (1024**3)
        qlora_total_gb = qlora_base_weights_gb + lora_adapter_weights_gb + lora_grad_gb + lora_opt_gb + activation_gb

        return {
            "model_size_params": f"{param_count_m}M",
            "batch_size": batch_size,
            "seq_len": seq_len,
            "lora_rank": lora_rank,
            "full_fine_tuning": {
                "weights_gb": round(full_weights_gb, 2),
                "gradients_gb": round(full_grad_gb, 2),
                "optimizer_gb": round(full_opt_gb, 2),
                "total_vram_gb": round(full_total_gb, 2),
                "feasibility_mac_16gb": full_total_gb <= 12.0,
            },
            "lora": {
                "base_weights_gb": round(lora_base_weights_gb, 2),
                "adapter_weights_gb": round(lora_adapter_weights_gb, 4),
                "optimizer_gb": round(lora_opt_gb, 4),
                "total_vram_gb": round(lora_total_gb, 2),
                "vram_saving_pct": round(((full_total_gb - lora_total_gb) / full_total_gb) * 100, 1),
                "feasibility_mac_16gb": lora_total_gb <= 12.0,
            },
            "qlora": {
                "base_weights_4bit_gb": round(qlora_base_weights_gb, 2),
                "adapter_weights_gb": round(lora_adapter_weights_gb, 4),
                "optimizer_gb": round(lora_opt_gb, 4),
                "total_vram_gb": round(qlora_total_gb, 2),
                "vram_saving_pct": round(((full_total_gb - qlora_total_gb) / full_total_gb) * 100, 1),
                "feasibility_mac_16gb": qlora_total_gb <= 12.0,
            },
        }

    @classmethod
    def get_scaling_benchmark_table(cls) -> List[Dict[str, Any]]:
        """
        Farklı model büyüklükleri için hazır kıyaslama tablosu döner.
        """
        tiers = [
            {"name": "MiniGPT-20M", "params_m": 20.0, "hidden": 384},
            {"name": "MiniGPT-50M", "params_m": 50.0, "hidden": 512},
            {"name": "MiniGPT-100M", "params_m": 100.0, "hidden": 768},
            {"name": "Llama-3-8B (Referans)", "params_m": 8000.0, "hidden": 4096},
        ]

        table: List[Dict[str, Any]] = []
        for tier in tiers:
            res = cls.calculate_vram_footprint(
                param_count_m=tier["params_m"],
                batch_size=4,
                seq_len=512,
                lora_rank=8,
                hidden_dim=tier["hidden"],
            )
            table.append({
                "model": tier["name"],
                "params": f"{tier['params_m']}M",
                "full_vram": f"{res['full_fine_tuning']['total_vram_gb']} GB",
                "lora_vram": f"{res['lora']['total_vram_gb']} GB",
                "qlora_vram": f"{res['qlora']['total_vram_gb']} GB",
                "qlora_savings": f"%{res['qlora']['vram_saving_pct']}",
                "runnable_on_mac16": "Evet ✅" if res['qlora']['feasibility_mac_16gb'] else "Ek Bellek Gerekli ⚠️",
            })
        return table
