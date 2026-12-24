"""
Local AI Research Lab - Faz 9: Evaluation Lab & Model Karşılaştırma
Model Karşılaştırma Motoru ve Pareto Frontier Analizi (Bölüm 32).
"""

from dataclasses import dataclass
from typing import Dict, List, Any, Optional
import math


@dataclass
class ModelComparisonTier:
    name: str
    params_m: float
    val_loss: float
    perplexity: float
    tokens_per_sec: int
    latency_ms_per_token: float
    vram_gb: float
    f1_score: float
    exact_match_pct: float
    speed_category: str
    vram_category: str
    pareto_efficiency_score: float


class ModelComparator:
    """
    Bölüm 32: Farklı ölçekteki modelleri aynı benchmark ve veri setinde karşılaştırır.
    'Model büyüdükçe gerçekten ne kazanıldığını' ölçmek için Pareto analizi üretir.
    """
    def __init__(self):
        # Varsayılan Section 32 Model Tiers
        self.default_tiers = [
            {
                "name": "MiniGPT-20M",
                "params_m": 20.0,
                "val_loss": 3.21,
                "tokens_per_sec": 142,
                "vram_gb": 1.2,
                "f1_score": 64.2,
                "exact_match_pct": 42.0,
                "speed_category": "yüksek",
                "vram_category": "düşük"
            },
            {
                "name": "MiniGPT-50M",
                "params_m": 50.0,
                "val_loss": 2.83,
                "tokens_per_sec": 88,
                "vram_gb": 2.8,
                "f1_score": 79.5,
                "exact_match_pct": 58.0,
                "speed_category": "orta",
                "vram_category": "orta"
            },
            {
                "name": "MiniGPT-100M",
                "params_m": 100.0,
                "val_loss": 2.49,
                "tokens_per_sec": 44,
                "vram_gb": 5.4,
                "f1_score": 89.8,
                "exact_match_pct": 74.0,
                "speed_category": "düşük",
                "vram_category": "yüksek"
            }
        ]

    def compare_models(self, custom_tiers: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """
        Modelleri kıyaslar, Perplexity ve Pareto verimlilik skorlarını hesaplar.
        """
        raw_tiers = custom_tiers or self.default_tiers
        results: List[ModelComparisonTier] = []

        for item in raw_tiers:
            loss = item["val_loss"]
            ppl = round(math.exp(loss), 2)
            tps = item.get("tokens_per_sec", 100)
            latency = round(1000.0 / max(1, tps), 2)
            vram = item.get("vram_gb", 2.0)
            f1 = item.get("f1_score", 70.0)

            # Pareto verimlilik skoru: Doğruluk / (VRAM * Gecikme)
            eff_score = round((f1 / (vram * latency + 1e-6)) * 10.0, 2)

            tier = ModelComparisonTier(
                name=item["name"],
                params_m=item["params_m"],
                val_loss=loss,
                perplexity=ppl,
                tokens_per_sec=tps,
                latency_ms_per_token=latency,
                vram_gb=vram,
                f1_score=f1,
                exact_match_pct=item.get("exact_match_pct", 50.0),
                speed_category=item.get("speed_category", "orta"),
                vram_category=item.get("vram_category", "orta"),
                pareto_efficiency_score=eff_score
            )
            results.append(tier)

        # Markdown tablo üretimi (Bölüm 32 formatı)
        md_table_lines = [
            "| Model | Parametre | Val Loss | Hız | VRAM | PPL | F1 (%) |",
            "|---|---:|---:|---:|---:|---:|---:|"
        ]
        for r in results:
            md_table_lines.append(
                f"| {r.name} | {int(r.params_m)}M | {r.val_loss} | {r.speed_category} | {r.vram_category} | {r.perplexity} | {r.f1_score}% |"
            )
        md_table = "\n".join(md_table_lines)

        # Pareto Frontier Analizi Yorumu
        scaling_gains = []
        for i in range(1, len(results)):
            prev, curr = results[i - 1], results[i]
            param_mult = curr.params_m / prev.params_m
            loss_drop = round(prev.val_loss - curr.val_loss, 2)
            f1_gain = round(curr.f1_score - prev.f1_score, 1)
            vram_increase = round(curr.vram_gb / prev.vram_gb, 1)
            scaling_gains.append({
                "from_model": prev.name,
                "to_model": curr.name,
                "param_multiplier": f"{param_mult}x",
                "loss_reduction": loss_drop,
                "f1_improvement": f"+{f1_gain}%",
                "vram_cost_multiplier": f"{vram_increase}x",
                "insight": f"Parametre {param_mult} kat arttığında F1 skoru +%{f1_gain} artarken VRAM gereksinimi {vram_increase} katına çıkmaktadır."
            })

        return {
            "title": "Bölüm 32: Model Karşılaştırma & Pareto Analizi",
            "models": [r.__dict__ for r in results],
            "markdown_table": md_table,
            "scaling_analysis": scaling_gains,
            "pareto_optimal_model": max(results, key=lambda x: x.pareto_efficiency_score).name,
            "conclusion": "Model büyüdükçe Val Loss düşmekte ve F1 artmaktadır, ancak donanım maliyeti (VRAM ve gecikme) lineer üzeri artış göstermektedir."
        }
