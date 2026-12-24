"""Mini-GPT Engine (Faz 7).

Complete Causal Decoder Transformer implementation with an Explanation-First pedagogical design:
- MiniGPTConfig & MiniGPT model architecture (stacked Pre-LN Transformer blocks + LM Head)
- Causal Language Modeling & Next-Token Prediction
- Sampling Strategies: Greedy, Temperature scaling, Top-K, Top-P (Nucleus), Repetition Penalty
- Step-by-step Generation Tracer with probability distributions and candidate logits
- Cross-Entropy Loss & Perplexity evaluation.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union
import math
import numpy as np

from src.transformer.transformer_block import (
    LayerNormOps,
    FeedForwardOps,
    PositionalEncodingOps,
)


@dataclass
class MiniGPTConfig:
    """Configuration class for MiniGPT model."""
    vocab_size: int = 256          # Character or subword vocabulary size
    max_seq_len: int = 128         # Maximum context window
    d_model: int = 64              # Embedding / model dimension
    num_heads: int = 4             # Number of attention heads
    num_layers: int = 3            # Number of stacked Transformer blocks
    d_ff: int = 256                # Feed-forward expansion dimension (4 * d_model)
    norm_type: str = "rmsnorm"     # 'rmsnorm' or 'pre_ln'
    weight_tying: bool = True      # Share weights between token embedding and LM head
    dropout: float = 0.0           # Dropout probability (0 for deterministic simulation)
    seed: int = 42


class MiniGPT:
    """Causal Decoder Transformer Model (Mini-GPT)."""

    def __init__(self, config: Optional[MiniGPTConfig] = None):
        self.config = config or MiniGPTConfig()
        self.rng = np.random.RandomState(self.config.seed)
        self._init_weights()

        # Simple default character vocabulary for deterministic generation
        self.char_vocab = (
            " abcdefghijklmnopqrstuvwxyzçğıöşü"
            "ABCDEFGHIJKLMNOPQRSTUVWXYZÇĞİÖŞÜ"
            "0123456789.,!?:;\"'-()\n"
        )
        self.char_to_id = {ch: i for i, ch in enumerate(self.char_vocab)}
        self.id_to_char = {i: ch for i, ch in enumerate(self.char_vocab)}

    def _init_weights(self) -> None:
        """Initialize all model weights using Xavier/He normal scaling."""
        cfg = self.config
        scale = 1.0 / np.sqrt(cfg.d_model)

        # 1. Embeddings
        self.token_embeddings = self.rng.randn(cfg.vocab_size, cfg.d_model) * scale
        self.pos_embeddings = PositionalEncodingOps.sinusoidal(cfg.max_seq_len, cfg.d_model)

        # 2. Stacked Transformer Blocks
        self.layers = []
        d_k = cfg.d_model // cfg.num_heads

        for _ in range(cfg.num_layers):
            layer = {
                # MHA weights
                "w_q": self.rng.randn(cfg.d_model, cfg.d_model) * scale,
                "w_k": self.rng.randn(cfg.d_model, cfg.d_model) * scale,
                "w_v": self.rng.randn(cfg.d_model, cfg.d_model) * scale,
                "w_o": self.rng.randn(cfg.d_model, cfg.d_model) * scale,
                # Norm 1 weights (gamma)
                "norm1_gamma": np.ones(cfg.d_model, dtype=np.float64),
                "norm1_beta": np.zeros(cfg.d_model, dtype=np.float64),
                # FFN weights
                "w1": self.rng.randn(cfg.d_model, cfg.d_ff) * scale,
                "b1": np.zeros(cfg.d_ff, dtype=np.float64),
                "w2": self.rng.randn(cfg.d_ff, cfg.d_model) * (1.0 / np.sqrt(cfg.d_ff)),
                "b2": np.zeros(cfg.d_model, dtype=np.float64),
                # Norm 2 weights
                "norm2_gamma": np.ones(cfg.d_model, dtype=np.float64),
                "norm2_beta": np.zeros(cfg.d_model, dtype=np.float64),
            }
            self.layers.append(layer)

        # 3. Final Normalization
        self.final_norm_gamma = np.ones(cfg.d_model, dtype=np.float64)
        self.final_norm_beta = np.zeros(cfg.d_model, dtype=np.float64)

        # 4. LM Head (Unembedding)
        if cfg.weight_tying:
            self.lm_head = self.token_embeddings.T  # (d_model, vocab_size)
        else:
            self.lm_head = self.rng.randn(cfg.d_model, cfg.vocab_size) * scale

    def encode(self, text: str) -> List[int]:
        """Convert text string into token IDs."""
        return [self.char_to_id.get(ch, 0) for ch in text]

    def decode(self, token_ids: List[int]) -> str:
        """Convert token IDs back to text string."""
        return "".join([self.id_to_char.get(tid, "") for tid in token_ids])

    def forward(
        self,
        token_ids: List[int],
        return_intermediates: bool = False,
    ) -> Tuple[np.ndarray, Optional[Dict[str, Any]]]:
        """Run full forward pass of MiniGPT.

        Args:
            token_ids: Sequence of integer token IDs [seq_len]
            return_intermediates: Whether to record per-layer attention maps and activations

        Returns:
            logits: Array of shape (seq_len, vocab_size)
            intermediates: Optional dictionary containing attention weights and hidden states
        """
        cfg = self.config
        seq_len = len(token_ids)
        if seq_len > cfg.max_seq_len:
            token_ids = token_ids[-cfg.max_seq_len:]
            seq_len = len(token_ids)

        # 1. Embeddings: Token Embedding + Positional Encoding
        tok_emb = self.token_embeddings[token_ids]  # (seq_len, d_model)
        pos_emb = self.pos_embeddings[:seq_len]     # (seq_len, d_model)
        h = tok_emb + pos_emb                       # (seq_len, d_model)

        d_k = cfg.d_model // cfg.num_heads
        intermediates = {"layer_attentions": [], "layer_hidden_norms": []} if return_intermediates else None

        # Causal Attention Mask: Future tokens set to -inf
        causal_mask = np.triu(np.full((seq_len, seq_len), -1e9, dtype=np.float64), k=1)

        # 2. Forward through stacked Transformer blocks (Pre-LN or RMSNorm)
        for l_idx, layer in enumerate(self.layers):
            # --- MHA Sub-layer ---
            if cfg.norm_type == "rmsnorm":
                h_norm1, _ = LayerNormOps.rms_norm(h, layer["norm1_gamma"])
            else:
                h_norm1, _ = LayerNormOps.layer_norm(h, layer["norm1_gamma"], layer["norm1_beta"])

            q = np.matmul(h_norm1, layer["w_q"])
            k = np.matmul(h_norm1, layer["w_k"])
            v = np.matmul(h_norm1, layer["w_v"])

            # Reshape into multiple heads: (num_heads, seq_len, d_k)
            q_h = q.reshape(seq_len, cfg.num_heads, d_k).transpose(1, 0, 2)
            k_h = k.reshape(seq_len, cfg.num_heads, d_k).transpose(1, 0, 2)
            v_h = v.reshape(seq_len, cfg.num_heads, d_k).transpose(1, 0, 2)

            # Scaled Dot-Product with Causal Mask
            scores = np.matmul(q_h, k_h.transpose(0, 2, 1)) / np.sqrt(d_k)
            scores_masked = scores + causal_mask

            # Stable Softmax
            exp_scores = np.exp(scores_masked - np.max(scores_masked, axis=-1, keepdims=True))
            attn_weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)

            attn_out = np.matmul(attn_weights, v_h)  # (num_heads, seq_len, d_k)
            attn_concat = attn_out.transpose(1, 0, 2).reshape(seq_len, cfg.d_model)
            mha_proj = np.matmul(attn_concat, layer["w_o"])

            # Residual Connection #1
            h = h + mha_proj

            # --- FFN Sub-layer ---
            if cfg.norm_type == "rmsnorm":
                h_norm2, _ = LayerNormOps.rms_norm(h, layer["norm2_gamma"])
            else:
                h_norm2, _ = LayerNormOps.layer_norm(h, layer["norm2_gamma"], layer["norm2_beta"])

            ffn_h1 = FeedForwardOps.gelu(np.matmul(h_norm2, layer["w1"]) + layer["b1"])
            ffn_out = np.matmul(ffn_h1, layer["w2"]) + layer["b2"]

            # Residual Connection #2
            h = h + ffn_out

            if return_intermediates:
                intermediates["layer_attentions"].append(np.round(attn_weights[0], 4).tolist())
                intermediates["layer_hidden_norms"].append(round(float(np.linalg.norm(h)), 4))

        # 3. Final Normalization
        if cfg.norm_type == "rmsnorm":
            h_final, _ = LayerNormOps.rms_norm(h, self.final_norm_gamma)
        else:
            h_final, _ = LayerNormOps.layer_norm(h, self.final_norm_gamma, self.final_norm_beta)

        # 4. LM Head Projection: (seq_len, d_model) x (d_model, vocab_size) -> (seq_len, vocab_size)
        if cfg.weight_tying:
            logits = np.matmul(h_final, self.token_embeddings.T)
        else:
            logits = np.matmul(h_final, self.lm_head)

        return logits, intermediates

    def compute_loss(
        self,
        token_ids: List[int],
    ) -> Dict[str, Any]:
        """Compute Cross-Entropy Loss and Perplexity for a sequence of token IDs."""
        if len(token_ids) < 2:
            return {"loss": 0.0, "perplexity": 1.0, "token_count": len(token_ids)}

        logits, _ = self.forward(token_ids[:-1])  # Predict token t+1 from tokens <= t
        targets = token_ids[1:]
        T = len(targets)

        # Numerically stable Log-Softmax
        max_logits = np.max(logits, axis=-1, keepdims=True)
        log_sum_exp = max_logits + np.log(np.sum(np.exp(logits - max_logits), axis=-1, keepdims=True))
        log_probs = logits - log_sum_exp  # (T, vocab_size)

        # Extract target log probabilities
        target_log_probs = log_probs[np.arange(T), targets]
        loss = -float(np.mean(target_log_probs))
        ppl = float(np.exp(min(loss, 20.0)))  # Cap to prevent numerical overflow

        return {
            "loss": round(loss, 4),
            "perplexity": round(ppl, 2),
            "token_count": len(token_ids),
            "pedagogy": (
                "Cross-Entropy kaybı, modelin gerçek sonraki token'a atadığı log-olasılığı ölçer. "
                "Perplexity (PPL = exp(Loss)), modelin bir sonraki token'ı seçerken kaç olası aday arasında "
                "kararsız kaldığını gösterir (Örn: PPL=10 demek model ortalama 10 kelime arasında tereddüt ediyor demektir)."
            ),
        }


class SamplingEngine:
    """Implementations of sampling strategies for autoregressive generation."""

    @staticmethod
    def sample_next_token(
        logits: np.ndarray,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        past_tokens: Optional[List[int]] = None,
        rng: Optional[np.random.RandomState] = None,
    ) -> Tuple[int, Dict[str, Any]]:
        """Apply sampling techniques to single position logits and pick next token.

        Args:
            logits: 1D array of unnormalized logits of shape (vocab_size,)
            temperature: Softmax temperature (> 0.0)
            top_k: Top-K filtering (0 or <= 0 disables)
            top_p: Nucleus top-P filtering (1.0 disables)
            repetition_penalty: Penalty factor applied to past token logits (> 1.0)
            past_tokens: List of already generated token IDs for repetition penalty
            rng: RandomState instance

        Returns:
            selected_token_id, metadata with top candidates and probabilities
        """
        if rng is None:
            rng = np.random.RandomState(42)

        logits = np.copy(logits)
        vocab_size = len(logits)

        # 1. Repetition Penalty (Keskar et al. 2019)
        if repetition_penalty != 1.0 and past_tokens:
            for tid in set(past_tokens):
                if 0 <= tid < vocab_size:
                    if logits[tid] > 0:
                        logits[tid] /= repetition_penalty
                    else:
                        logits[tid] *= repetition_penalty

        # 2. Temperature Scaling
        temp = max(float(temperature), 1e-4)
        scaled_logits = logits / temp

        # 3. Top-K Filtering
        if top_k > 0 and top_k < vocab_size:
            indices_to_remove = scaled_logits < np.partition(scaled_logits, -top_k)[-top_k]
            scaled_logits[indices_to_remove] = -1e9

        # 4. Stable Softmax
        exp_logits = np.exp(scaled_logits - np.max(scaled_logits))
        probs = exp_logits / np.sum(exp_logits)

        # 5. Top-P (Nucleus) Filtering (Holtzman et al. 2019)
        if 0.0 < top_p < 1.0:
            sorted_indices = np.argsort(probs)[::-1]
            sorted_probs = probs[sorted_indices]
            cumulative_probs = np.cumsum(sorted_probs)

            # Remove tokens with cumulative probability above threshold
            sorted_indices_to_remove = cumulative_probs > top_p
            # Shift right by 1 to keep at least first token above threshold
            sorted_indices_to_remove[1:] = sorted_indices_to_remove[:-1]
            sorted_indices_to_remove[0] = False

            indices_to_remove = sorted_indices[sorted_indices_to_remove]
            probs[indices_to_remove] = 0.0
            prob_sum = np.sum(probs)
            if prob_sum > 0:
                probs = probs / prob_sum
            else:
                # Fallback to greedy top-1 if all zeroed
                probs[sorted_indices[0]] = 1.0

        # Extract Top-5 Candidates for visualization
        top5_indices = np.argsort(probs)[::-1][:5]
        top_candidates = [
            {
                "token_id": int(idx),
                "probability": round(float(probs[idx]), 4),
                "percentage": round(float(probs[idx]) * 100, 2),
                "raw_logit": round(float(logits[idx]), 3),
            }
            for idx in top5_indices
        ]

        # 6. Final Selection
        if temperature < 0.05:
            # Greedy search
            selected_id = int(np.argmax(probs))
            sampling_mode = "Greedy (ArgMax)"
        else:
            selected_id = int(rng.choice(len(probs), p=probs))
            sampling_mode = f"Sampling (T={temp:.2f}, K={top_k}, P={top_p:.2f})"

        meta = {
            "selected_token_id": selected_id,
            "selected_probability": round(float(probs[selected_id]), 4),
            "sampling_mode": sampling_mode,
            "top_candidates": top_candidates,
            "entropy": round(-float(np.sum(probs * np.log(probs + 1e-12))), 4),
        }
        return selected_id, meta


class GenerationSimulator:
    """End-to-end Autoregressive Text Generation Pipeline with step tracing."""

    @staticmethod
    def generate_text(
        prompt: str,
        model: Optional[MiniGPT] = None,
        max_new_tokens: int = 16,
        temperature: float = 0.8,
        top_k: int = 10,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Execute full autoregressive text generation with pedagogical step tracing."""
        if model is None:
            model = MiniGPT()

        rng = np.random.RandomState(seed)
        prompt_tokens = model.encode(prompt)
        if not prompt_tokens:
            prompt_tokens = [model.char_to_id.get(" ", 0)]

        current_tokens = list(prompt_tokens)
        step_traces = []

        # Autoregressive Generation Loop: predict next token, append, repeat
        for step_idx in range(max_new_tokens):
            logits, intermediates = model.forward(current_tokens, return_intermediates=True)
            last_logits = logits[-1]  # Logits for the next position

            next_token_id, sample_meta = SamplingEngine.sample_next_token(
                logits=last_logits,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                past_tokens=current_tokens,
                rng=rng,
            )

            # Map token IDs to readable character strings for display
            for cand in sample_meta["top_candidates"]:
                cand["token_str"] = model.decode([cand["token_id"]])
                if cand["token_str"] == " ":
                    cand["token_str"] = "␣ (Boşluk)"
                elif cand["token_str"] == "\n":
                    cand["token_str"] = "↵ (Alt Satır)"

            selected_char = model.decode([next_token_id])
            display_char = selected_char
            if display_char == " ":
                display_char = "␣ (Boşluk)"
            elif display_char == "\n":
                display_char = "↵ (Alt Satır)"

            step_traces.append({
                "step_index": step_idx + 1,
                "context_text": model.decode(current_tokens),
                "generated_token_id": next_token_id,
                "generated_token_str": display_char,
                "probability": sample_meta["selected_probability"],
                "sampling_mode": sample_meta["sampling_mode"],
                "top_candidates": sample_meta["top_candidates"],
                "entropy": sample_meta["entropy"],
            })

            current_tokens.append(next_token_id)

        generated_text = model.decode(current_tokens)
        new_text = model.decode(current_tokens[len(prompt_tokens):])
        loss_eval = model.compute_loss(current_tokens)

        return {
            "prompt": prompt,
            "generated_text": generated_text,
            "new_text": new_text,
            "prompt_length": len(prompt_tokens),
            "generated_length": len(current_tokens) - len(prompt_tokens),
            "total_length": len(current_tokens),
            "steps": step_traces,
            "loss_eval": loss_eval,
            "hyperparameters": {
                "max_new_tokens": max_new_tokens,
                "temperature": temperature,
                "top_k": top_k,
                "top_p": top_p,
                "repetition_penalty": repetition_penalty,
                "seed": seed,
            },
            "pedagogical_insights": {
                "autoregressive_nature": (
                    "Oto-regresif üretim (Autoregressive Generation), her adımda sadece tek bir yeni token "
                    "üretir (Next-Token Prediction) ve bu token'ı bir sonraki adım için prompt girdisinin sonuna ekler."
                ),
                "sampling_role": (
                    "Sıcaklık (Temperature), olasılık dağılımının sivrilik derecesini yönetir: Düşük sıcaklık "
                    "modeli daha deterministik ve tutucu yaparken; yüksek sıcaklık sürpriz ve yaratıcılığı artırır."
                ),
                "kv_cache_preview": (
                    f"Mevcut {len(current_tokens)} token uzunluğunda her adımda tüm dizi yeniden hesaplandı ($O(T^2)$). "
                    "Faz 16'da göreceğimiz KV Cache tekniği ile önceki adımların Key/Value tensörleri saklanarak bu işlem $O(T)$'ye indirilir."
                ),
            },
        }
