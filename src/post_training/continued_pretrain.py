"""
Continued Pretraining & Domain-Adaptive Pretraining (DAPT) Engine (Bölüm 101)
Simulates domain adaptation, catastrophic forgetting mitigation via data replay,
learning rate scheduling, and tokenizer vocabulary expansion.
"""

import math
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional


@dataclass
class DomainConfig:
    domain_name: str
    target_tokens_billion: float
    base_domain_loss: float
    base_general_loss: float
    peak_lr: float = 3.0e-5
    min_lr: float = 3.0e-6
    warmup_ratio: float = 0.03
    replay_ratio: float = 0.15  # 15% general pretrain data replay
    total_steps: int = 1000

    def to_dict(self) -> Dict[str, Any]:
        return {
            "domain_name": self.domain_name,
            "target_tokens_billion": self.target_tokens_billion,
            "base_domain_loss": self.base_domain_loss,
            "base_general_loss": self.base_general_loss,
            "peak_lr": self.peak_lr,
            "min_lr": self.min_lr,
            "warmup_ratio": self.warmup_ratio,
            "replay_ratio": self.replay_ratio,
            "total_steps": self.total_steps,
        }


DOMAIN_PRESETS: Dict[str, DomainConfig] = {
    "biomedical": DomainConfig(
        domain_name="Biomedical & Clinical (PubMed / MIMIC)",
        target_tokens_billion=10.0,
        base_domain_loss=4.85,
        base_general_loss=2.20,
        peak_lr=3.5e-5,
        replay_ratio=0.15,
    ),
    "legal": DomainConfig(
        domain_name="Legal & Jurisprudence (Court Opinions / Statutes)",
        target_tokens_billion=6.0,
        base_domain_loss=4.40,
        base_general_loss=2.20,
        peak_lr=3.0e-5,
        replay_ratio=0.20,
    ),
    "code": DomainConfig(
        domain_name="Code & Repositories (Python / Rust / C++)",
        target_tokens_billion=25.0,
        base_domain_loss=5.10,
        base_general_loss=2.20,
        peak_lr=4.0e-5,
        replay_ratio=0.10,
    ),
    "turkish_finance": DomainConfig(
        domain_name="Turkish Financial & Regulatory (BDDK / SPK / BIST)",
        target_tokens_billion=4.0,
        base_domain_loss=4.65,
        base_general_loss=2.20,
        peak_lr=3.0e-5,
        replay_ratio=0.18,
    ),
}


class ContinuedPretrainingEngine:
    """
    Simulates domain-adaptive continued pretraining, tracking loss trajectory,
    learning rate decay, catastrophic forgetting, and vocabulary expansion.
    """

    @staticmethod
    def compute_lr_schedule(step: int, total_steps: int, peak_lr: float, min_lr: float, warmup_ratio: float) -> float:
        """
        Cosine learning rate schedule with linear warmup.
        """
        warmup_steps = max(1, int(total_steps * warmup_ratio))
        if step < warmup_steps:
            return peak_lr * (step + 1) / warmup_steps
        
        progress = (step - warmup_steps) / max(1, (total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr + (peak_lr - min_lr) * cosine_decay

    @staticmethod
    def simulate_training_run(
        config: DomainConfig,
        num_points: int = 20,
    ) -> Dict[str, Any]:
        """
        Simulates the training dynamics of Continued Pretraining over time.
        Demonstrates:
        1. Domain Loss dropping from initial high values down to specialized convergence.
        2. General Loss behavior:
           - If replay_ratio < 0.05: Catastrophic forgetting causes general loss to increase drastically.
           - If replay_ratio >= 0.15: General loss remains stable or slightly improves.
        """
        step_interval = max(1, config.total_steps // num_points)
        trajectory = []

        curr_domain_loss = config.base_domain_loss
        curr_general_loss = config.base_general_loss

        # Theoretical minimum domain loss asymptotic bound
        target_domain_loss = config.base_domain_loss * 0.52

        for step in range(0, config.total_steps + 1, step_interval):
            lr = ContinuedPretrainingEngine.compute_lr_schedule(
                step=step,
                total_steps=config.total_steps,
                peak_lr=config.peak_lr,
                min_lr=config.min_lr,
                warmup_ratio=config.warmup_ratio,
            )

            progress = step / max(1, config.total_steps)

            # Domain loss decreases with smooth exponential saturation
            decay_factor = math.exp(-3.2 * progress)
            domain_loss = target_domain_loss + (config.base_domain_loss - target_domain_loss) * decay_factor
            domain_ppl = math.exp(min(12.0, domain_loss))

            # General loss dynamics (Catastrophic forgetting effect)
            if config.replay_ratio < 0.05:
                # Severe catastrophic forgetting
                forgetting_drift = 1.6 * (progress ** 1.3)
                general_loss = config.base_general_loss + forgetting_drift
            elif config.replay_ratio < 0.12:
                # Moderate forgetting
                forgetting_drift = 0.20 * (progress ** 1.1)
                general_loss = config.base_general_loss + forgetting_drift
            else:
                # Healthy replay maintains or slightly optimizes general ability
                general_loss = config.base_general_loss - 0.08 * progress

            general_ppl = math.exp(min(12.0, general_loss))
            forgetting_index = max(0.0, (general_loss - config.base_general_loss) / config.base_general_loss * 100.0)

            trajectory.append({
                "step": step,
                "learning_rate": lr,
                "domain_loss": round(domain_loss, 4),
                "domain_perplexity": round(domain_ppl, 2),
                "general_loss": round(general_loss, 4),
                "general_perplexity": round(general_ppl, 2),
                "forgetting_index_pct": round(forgetting_index, 2),
            })

        final_step = trajectory[-1]
        domain_gain_pct = ((config.base_domain_loss - final_step["domain_loss"]) / config.base_domain_loss) * 100.0

        return {
            "config": config.to_dict(),
            "summary": {
                "initial_domain_loss": config.base_domain_loss,
                "final_domain_loss": final_step["domain_loss"],
                "domain_loss_improvement_pct": round(domain_gain_pct, 2),
                "initial_domain_ppl": round(math.exp(config.base_domain_loss), 2),
                "final_domain_ppl": final_step["domain_perplexity"],
                "initial_general_loss": config.base_general_loss,
                "final_general_loss": final_step["general_loss"],
                "general_forgetting_pct": final_step["forgetting_index_pct"],
                "catastrophic_forgetting_risk": "HIGH" if final_step["forgetting_index_pct"] > 15 else (
                    "MODERATE" if final_step["forgetting_index_pct"] > 5 else "MINIMAL"
                ),
            },
            "trajectory": trajectory,
        }

    @staticmethod
    def analyze_vocab_expansion(
        base_vocab_size: int,
        added_domain_tokens: int,
        hidden_dim: int,
    ) -> Dict[str, Any]:
        """
        Analyzes the impact of adding new domain-specific subword tokens.
        - Calculates new embedding parameter count and memory overhead.
        - Explains embedding initialization strategy (subword averaging).
        """
        old_params = base_vocab_size * hidden_dim
        new_vocab_size = base_vocab_size + added_domain_tokens
        new_params = new_vocab_size * hidden_dim
        param_increase = new_params - old_params
        param_increase_mb = (param_increase * 2) / (1024 * 1024)  # FP16 = 2 bytes

        # Token fertility estimation
        # Domain terms typically split into 3-5 subwords with general tokenizer,
        # but into 1-2 tokens after domain vocabulary expansion.
        original_fertility = 3.4
        improved_fertility = 1.3
        sequence_length_reduction_pct = ((original_fertility - improved_fertility) / original_fertility) * 100.0

        return {
            "base_vocab_size": base_vocab_size,
            "added_domain_tokens": added_domain_tokens,
            "new_vocab_size": new_vocab_size,
            "hidden_dim": hidden_dim,
            "original_embedding_params": old_params,
            "new_embedding_params": new_params,
            "parameter_increase": param_increase,
            "vram_increase_fp16_mb": round(param_increase_mb, 2),
            "fertility_before_tokens_per_word": original_fertility,
            "fertility_after_tokens_per_word": improved_fertility,
            "context_window_efficiency_gain_pct": round(sequence_length_reduction_pct, 2),
            "initialization_strategy": (
                "New token embeddings should be initialized by averaging the embeddings of their "
                "constituent subwords in the original vocabulary (e.g., E['myocardial'] = mean(E['myo'], E['card'], E['ial'])) "
                "to prevent catastrophic gradient shock during the initial training steps."
            ),
        }
