"""
Sampling & Decoding Strategies Engine (Bölüm 33.2 & Faz 16)
Implements Greedy, Temperature, Repetition Penalty, Top-K, Top-P (Nucleus),
Min-P sampling, and Beam Search tree exploration with PyTorch tensors.
"""

import math
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Tuple
import torch
import torch.nn.functional as F


@dataclass
class SamplingConfig:
    temperature: float = 0.7
    top_k: int = 40
    top_p: float = 0.90
    min_p: float = 0.05
    repetition_penalty: float = 1.15
    seed: Optional[int] = 42

    def to_dict(self) -> Dict[str, Any]:
        return {
            "temperature": self.temperature,
            "top_k": self.top_k,
            "top_p": self.top_p,
            "min_p": self.min_p,
            "repetition_penalty": self.repetition_penalty,
            "seed": self.seed,
        }


class SamplingSimulator:
    """
    Executes and traces the multi-stage decoding pipeline:
    Logits -> Repetition Penalty -> Temperature -> Top-K -> Top-P -> Min-P -> Softmax -> Selected Token.
    """

    @staticmethod
    def apply_repetition_penalty(
        logits: torch.Tensor,
        context_token_ids: List[int],
        penalty: float = 1.15,
    ) -> torch.Tensor:
        """
        Applies repetition penalty to logits of tokens that already appeared:
            if logit > 0: logit = logit / penalty
            if logit <= 0: logit = logit * penalty
        """
        if penalty == 1.0 or not context_token_ids:
            return logits

        penalized_logits = logits.clone()
        for token_id in set(context_token_ids):
            if token_id < len(penalized_logits):
                val = penalized_logits[token_id]
                if val > 0:
                    penalized_logits[token_id] = val / penalty
                else:
                    penalized_logits[token_id] = val * penalty
        return penalized_logits

    @staticmethod
    def apply_top_k(logits: torch.Tensor, top_k: int) -> torch.Tensor:
        """
        Retains only top_k tokens, masking all other logits to -inf.
        """
        if top_k <= 0 or top_k >= len(logits):
            return logits

        filtered = logits.clone()
        k_val = torch.topk(filtered, top_k).values[-1]
        filtered[filtered < k_val] = float("-inf")
        return filtered

    @staticmethod
    def apply_top_p(logits: torch.Tensor, top_p: float) -> torch.Tensor:
        """
        Nucleus (Top-P) sampling: retains tokens whose cumulative probability mass <= top_p.
        """
        if top_p >= 1.0 or top_p <= 0.0:
            return logits

        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

        # Remove tokens with cumulative probability above top_p (shift right by 1 to keep at least 1)
        sorted_indices_to_remove = cumulative_probs > top_p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0

        indices_to_remove = sorted_indices[sorted_indices_to_remove]
        filtered = logits.clone()
        filtered[indices_to_remove] = float("-inf")
        return filtered

    @staticmethod
    def apply_min_p(logits: torch.Tensor, min_p: float) -> torch.Tensor:
        """
        Min-P sampling: filters out tokens with probability < (min_p * max_prob).
        Dynamically adapts cutoff threshold based on confidence.
        """
        if min_p <= 0.0 or min_p >= 1.0:
            return logits

        probs = F.softmax(logits, dim=-1)
        max_prob = torch.max(probs)
        threshold = min_p * max_prob

        filtered = logits.clone()
        filtered[probs < threshold] = float("-inf")
        return filtered

    @staticmethod
    def simulate_sampling_step(
        vocab: List[str],
        base_logits: List[float],
        context_token_ids: List[int] = [],
        config: Optional[SamplingConfig] = None,
    ) -> Dict[str, Any]:
        """
        Simulates the entire step-by-step sampling pipeline on a given set of tokens and logits.
        """
        if config is None:
            config = SamplingConfig()

        if config.seed is not None:
            torch.manual_seed(config.seed)

        t_logits = torch.tensor(base_logits, dtype=torch.float32)

        # 1. Base probabilities
        raw_probs = F.softmax(t_logits, dim=-1)

        # 2. Repetition penalty
        penalized_logits = SamplingSimulator.apply_repetition_penalty(
            t_logits, context_token_ids, penalty=config.repetition_penalty
        )

        # 3. Temperature scaling
        temp = max(1e-4, config.temperature)
        temp_scaled_logits = penalized_logits / temp

        # 4. Top-K filter
        top_k_filtered = SamplingSimulator.apply_top_k(temp_scaled_logits, config.top_k)

        # 5. Top-P filter
        top_p_filtered = SamplingSimulator.apply_top_p(top_k_filtered, config.top_p)

        # 6. Min-P filter
        final_filtered_logits = SamplingSimulator.apply_min_p(top_p_filtered, config.min_p)

        # 7. Final probabilities
        final_probs = F.softmax(final_filtered_logits, dim=-1)

        # 8. Sample token
        if config.temperature < 0.01:
            # Greedy
            selected_token_idx = int(torch.argmax(final_probs).item())
            sampling_mode = "Greedy (ArgMax)"
        else:
            selected_token_idx = int(torch.multinomial(final_probs, num_samples=1).item())
            sampling_mode = "Stochastic Multinomial"

        # Build token comparison table
        token_analysis = []
        for i, token in enumerate(vocab):
            raw_p = float(raw_probs[i].item())
            fin_p = float(final_probs[i].item())
            is_masked = math.isinf(float(final_filtered_logits[i].item()))
            is_repeated = i in context_token_ids

            token_analysis.append({
                "token_id": i,
                "token_str": token,
                "raw_logit": round(base_logits[i], 3),
                "raw_prob": round(raw_p, 4),
                "is_repeated_in_context": is_repeated,
                "penalized_logit": round(float(penalized_logits[i].item()), 3),
                "is_filtered_out": is_masked,
                "final_prob": round(fin_p, 4) if not is_masked else 0.0,
                "is_selected": (i == selected_token_idx),
            })

        # Sort by final_prob descending
        token_analysis.sort(key=lambda x: x["final_prob"], reverse=True)

        return {
            "config": config.to_dict(),
            "sampling_mode": sampling_mode,
            "selected_token": {
                "token_id": selected_token_idx,
                "token_str": vocab[selected_token_idx],
                "probability": round(float(final_probs[selected_token_idx].item()), 4),
            },
            "active_candidates_count": int((~torch.isinf(final_filtered_logits)).sum().item()),
            "total_vocab_size": len(vocab),
            "tokens": token_analysis,
            "pedagogical_insight": (
                f"Sıcaklık T={config.temperature} ile olasılıklar { 'keskinleştirildi (düşük entropi)' if config.temperature < 1.0 else 'düzleştirildi (yüksek çeşitlilik)'}. "
                f"Top-K ({config.top_k}), Top-P ({config.top_p}) ve Min-P ({config.min_p}) filtreleri {len(vocab)} adaydan "
                f"{int((~torch.isinf(final_filtered_logits)).sum().item())} adayı aktif tuttu. "
                f"Seçilen token '{vocab[selected_token_idx]}' (olasılık: %{round(float(final_probs[selected_token_idx].item())*100, 1)})."
            ),
        }

    @staticmethod
    def simulate_beam_search(
        beam_width: int = 3,
        num_steps: int = 3,
        length_penalty_alpha: float = 0.6,
    ) -> Dict[str, Any]:
        """
        Simulates Beam Search path exploration step-by-step.
        At each step, expands all B beams into candidate tokens, scores them via cumulative
        log-probabilities, applies length normalization, and keeps top B candidates.
        """
        # Predefined mock vocabulary and step distributions
        mock_candidates_step_1 = [
            ("Yapay", -0.22),
            ("Derin", -0.85),
            ("Makine", -1.45),
            ("Büyük", -2.10),
        ]

        mock_expansions_step_2 = {
            "Yapay": [("zeka", -0.15), ("öğrenme", -1.20), ("sinir", -1.80)],
            "Derin": [("öğrenme", -0.18), ("ağlar", -0.95), ("mimari", -2.10)],
            "Makine": [("öğrenimi", -0.30), ("zeka", -1.50), ("vizyonu", -2.40)],
        }

        mock_expansions_step_3 = {
            "Yapay zeka": [("modelleri", -0.20), ("sistemleri", -0.65), ("araştırması", -1.30)],
            "Yapay öğrenme": [("algoritmaları", -0.40), ("yöntemleri", -0.80)],
            "Derin öğrenme": [("modelleri", -0.25), ("katmanları", -0.70)],
            "Derin ağlar": [("üzerinde", -0.50), ("için", -0.90)],
            "Makine öğrenimi": [("yaklaşımları", -0.35), ("dersi", -1.10)],
        }

        # Step 1: Initial B beams
        beams = []
        for word, logp in mock_candidates_step_1[:beam_width]:
            score = logp / ((5 + 1) ** length_penalty_alpha / (5 + 1) ** length_penalty_alpha)
            beams.append({
                "sequence": word,
                "cumulative_logp": logp,
                "normalized_score": round(score, 3),
            })

        step_traces = [{"step": 1, "active_beams": list(beams)}]

        # Step 2: Expand beams
        candidates_step_2 = []
        for b in beams:
            next_words = mock_expansions_step_2.get(b["sequence"], [("...", -1.0)])
            for w, lp in next_words:
                cum_logp = b["cumulative_logp"] + lp
                # Length penalty: (5 + L)^alpha / (5 + 1)^alpha
                len_penalty = ((5 + 2) ** length_penalty_alpha) / ((5 + 1) ** length_penalty_alpha)
                norm_score = cum_logp / len_penalty
                candidates_step_2.append({
                    "sequence": f"{b['sequence']} {w}",
                    "cumulative_logp": round(cum_logp, 3),
                    "normalized_score": round(norm_score, 3),
                })

        candidates_step_2.sort(key=lambda x: x["normalized_score"], reverse=True)
        beams = candidates_step_2[:beam_width]
        step_traces.append({"step": 2, "active_beams": list(beams)})

        # Step 3: Expand beams
        candidates_step_3 = []
        for b in beams:
            next_words = mock_expansions_step_3.get(b["sequence"], [("...", -1.0)])
            for w, lp in next_words:
                cum_logp = b["cumulative_logp"] + lp
                len_penalty = ((5 + 3) ** length_penalty_alpha) / ((5 + 1) ** length_penalty_alpha)
                norm_score = cum_logp / len_penalty
                candidates_step_3.append({
                    "sequence": f"{b['sequence']} {w}",
                    "cumulative_logp": round(cum_logp, 3),
                    "normalized_score": round(norm_score, 3),
                })

        candidates_step_3.sort(key=lambda x: x["normalized_score"], reverse=True)
        beams = candidates_step_3[:beam_width]
        step_traces.append({"step": 3, "active_beams": list(beams)})

        best_beam = beams[0]

        return {
            "beam_width": beam_width,
            "length_penalty_alpha": length_penalty_alpha,
            "total_steps": num_steps,
            "best_sequence": best_beam["sequence"],
            "best_score": best_beam["normalized_score"],
            "step_traces": step_traces,
            "explanation": (
                f"Beam Search, her adımda en olası {beam_width} aday diziyi paralel olarak takip eder. "
                f"Açgözlü (Greedy) aramanın yerel optimumlara takılmasını engeller; "
                f"uzunluk cezası katsayısı α={length_penalty_alpha} kısa dizilerin haksız avantajını dengeler."
            ),
        }
