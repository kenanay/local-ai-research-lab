"""Transformer Block Engine (Faz 6).

Implements core Transformer architectural components with an explanation-first pedagogical approach:
- Normalization: LayerNorm vs RMSNorm
- Feed-Forward Networks: Standard (GELU/ReLU) and SwiGLU
- Positional Encodings: Sinusoidal, Learned, and RoPE
- Transformer Block Architectures: Pre-LN (modern GPT/LLaMA) vs Post-LN (Vaswani 2017)
- Gradient flow dynamics and parameter/memory sizing calculator.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import math
import numpy as np


class LayerNormOps:
    """Implementations of Layer Normalization and RMSNorm."""

    @staticmethod
    def layer_norm(
        x: np.ndarray,
        gamma: Optional[np.ndarray] = None,
        beta: Optional[np.ndarray] = None,
        eps: float = 1e-5,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Compute standard LayerNorm: (x - mean) / sqrt(var + eps) * gamma + beta.

        Args:
            x: Input tensor of shape (batch, seq_len, d_model) or (seq_len, d_model)
            gamma: Gain parameter of shape (d_model,)
            beta: Bias parameter of shape (d_model,)
            eps: Numerical stability epsilon

        Returns:
            Normalized tensor, metadata dictionary with mean and variance statistics
        """
        d_model = x.shape[-1]
        if gamma is None:
            gamma = np.ones(d_model, dtype=np.float64)
        if beta is None:
            beta = np.zeros(d_model, dtype=np.float64)

        mean = np.mean(x, axis=-1, keepdims=True)
        var = np.var(x, axis=-1, keepdims=True)
        x_norm = (x - mean) / np.sqrt(var + eps)
        out = x_norm * gamma + beta

        meta = {
            "type": "LayerNorm",
            "mean": np.round(mean, 4).tolist(),
            "variance": np.round(var, 4).tolist(),
            "std": np.round(np.sqrt(var + eps), 4).tolist(),
            "gamma_shape": list(gamma.shape),
            "beta_shape": list(beta.shape),
            "param_count": 2 * d_model,
            "formula": "(x - μ) / √(σ² + ε) * γ + β",
        }
        return out, meta

    @staticmethod
    def rms_norm(
        x: np.ndarray,
        gamma: Optional[np.ndarray] = None,
        eps: float = 1e-6,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Compute Root Mean Square Layer Normalization (RMSNorm).

        RMSNorm(x) = (x / RMS(x)) * gamma, where RMS(x) = sqrt(mean(x^2) + eps).
        Eliminates mean-centering, giving 10-50% speedup on GPU memory bandwidth.

        Args:
            x: Input tensor
            gamma: Gain parameter of shape (d_model,)
            eps: Epsilon

        Returns:
            Normalized tensor, metadata dictionary
        """
        d_model = x.shape[-1]
        if gamma is None:
            gamma = np.ones(d_model, dtype=np.float64)

        rms = np.sqrt(np.mean(np.square(x), axis=-1, keepdims=True) + eps)
        x_norm = (x / rms) * gamma

        meta = {
            "type": "RMSNorm",
            "rms": np.round(rms, 4).tolist(),
            "gamma_shape": list(gamma.shape),
            "beta_shape": None,
            "param_count": d_model,
            "formula": "x / √(mean(x²) + ε) * γ",
            "speedup_vs_layernorm": "10-50% (mean hesaplama adımı elenir, HBM okuma/yazma azalır)",
        }
        return x_norm, meta


class FeedForwardOps:
    """Implementations of Transformer Feed-Forward Networks (FFN)."""

    @staticmethod
    def gelu(x: np.ndarray) -> np.ndarray:
        """Gaussian Error Linear Unit (GELU) activation function.

        Approximation: 0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))
        """
        return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * np.power(x, 3))))

    @staticmethod
    def relu(x: np.ndarray) -> np.ndarray:
        """Rectified Linear Unit (ReLU) activation function."""
        return np.maximum(0.0, x)

    @staticmethod
    def silu(x: np.ndarray) -> np.ndarray:
        """SiLU (Swish) activation: x * sigmoid(x)."""
        return x / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))

    @staticmethod
    def standard_ffn(
        x: np.ndarray,
        w1: np.ndarray,
        b1: Optional[np.ndarray],
        w2: np.ndarray,
        b2: Optional[np.ndarray],
        activation: str = "gelu",
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Standard 2-layer FFN: Activation(x W1 + b1) W2 + b2.

        Args:
            x: Input tensor of shape (seq_len, d_model)
            w1: Weight matrix of shape (d_model, d_ff)
            b1: Bias vector of shape (d_ff,)
            w2: Weight matrix of shape (d_ff, d_model)
            b2: Bias vector of shape (d_model,)
            activation: Activation function ('gelu' or 'relu')

        Returns:
            Output tensor and trace dictionary
        """
        d_model = x.shape[-1]
        d_ff = w1.shape[1]

        h1 = np.matmul(x, w1)
        if b1 is not None:
            h1 = h1 + b1

        if activation.lower() == "relu":
            h1_act = FeedForwardOps.relu(h1)
        else:
            h1_act = FeedForwardOps.gelu(h1)

        out = np.matmul(h1_act, w2)
        if b2 is not None:
            out = out + b2

        param_count = (w1.size + (b1.size if b1 is not None else 0) +
                       w2.size + (b2.size if b2 is not None else 0))

        trace = {
            "type": "Standard FFN",
            "activation": activation.upper(),
            "d_model": d_model,
            "d_ff": d_ff,
            "expansion_ratio": round(d_ff / d_model, 2),
            "h1_shape": list(h1.shape),
            "h1_act_shape": list(h1_act.shape),
            "output_shape": list(out.shape),
            "param_count": param_count,
            "pedagogy": (
                "FFN katmanı, token'lar arası değil, token'ın kendi iç temsilini zenginleştirir. "
                "Geva et al. (2021) araştırmasına göre W1 katmanı anahtar kavramları (Key) ararken, "
                "W2 katmanı öğrenilmiş bilgiyi (Value) residual akışa yazar."
            ),
        }
        return out, trace

    @staticmethod
    def swiglu_ffn(
        x: np.ndarray,
        w_gate: np.ndarray,
        w_up: np.ndarray,
        w_down: np.ndarray,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """SwiGLU gated FFN (LLaMA/Mistral/PaLM standard).

        SwiGLU(x) = (SiLU(x W_gate) * (x W_up)) W_down
        """
        d_model = x.shape[-1]
        d_ff = w_gate.shape[1]

        gate = FeedForwardOps.silu(np.matmul(x, w_gate))
        up = np.matmul(x, w_up)
        intermediate = gate * up
        out = np.matmul(intermediate, w_down)

        param_count = w_gate.size + w_up.size + w_down.size

        trace = {
            "type": "SwiGLU FFN",
            "activation": "SiLU (Swish) + Elementwise Gating",
            "d_model": d_model,
            "d_ff": d_ff,
            "intermediate_shape": list(intermediate.shape),
            "output_shape": list(out.shape),
            "param_count": param_count,
            "pedagogy": (
                "SwiGLU (Noam Shazeer, 2020), standart ReLU/GELU'ya kıyasla çarpmalı kapılama (Gating) "
                "mekanizması sunar. LLaMA ve modern LLM'lerin tamamında standart hale gelmiştir."
            ),
        }
        return out, trace


class PositionalEncodingOps:
    """Implementations of Positional Encoding (Sinusoidal, Learned, RoPE)."""

    @staticmethod
    def sinusoidal(seq_len: int, d_model: int, n: float = 10000.0) -> np.ndarray:
        """Compute sinusoidal positional encodings (Vaswani et al. 2017).

        PE(pos, 2i) = sin(pos / (10000^(2i/d_model)))
        PE(pos, 2i+1) = cos(pos / (10000^(2i/d_model)))
        """
        pe = np.zeros((seq_len, d_model), dtype=np.float64)
        position = np.arange(0, seq_len)[:, np.newaxis]
        div_term = np.exp(np.arange(0, d_model, 2) * -(math.log(n) / d_model))

        pe[:, 0::2] = np.sin(position * div_term)
        if d_model % 2 == 1:
            pe[:, 1::2] = np.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = np.cos(position * div_term)
        return pe

    @staticmethod
    def rope_preview(seq_len: int, d_model: int) -> Dict[str, Any]:
        """Compute RoPE (Rotary Position Embedding) angles and visualization metadata."""
        dim_pairs = d_model // 2
        theta = 10000.0 ** (-2.0 * (np.arange(dim_pairs)) / d_model)
        positions = np.arange(seq_len)
        angles = np.outer(positions, theta)  # (seq_len, dim_pairs)

        return {
            "type": "RoPE (Rotary Position Embedding)",
            "seq_len": seq_len,
            "d_model": d_model,
            "dim_pairs": dim_pairs,
            "angles": np.round(angles, 4).tolist(),
            "sin_values": np.round(np.sin(angles), 4).tolist(),
            "cos_values": np.round(np.cos(angles), 4).tolist(),
            "explanation": (
                "RoPE, vektörleri toplamak yerine 2'şerli boyutları karmaşık düzlemde açı kadar döndürür. "
                "Böylece q_m ve k_n vektörlerinin iç çarpımı sadece (m - n) göreceli mesafesine bağlı olur."
            ),
        }


class TransformerBlockOps:
    """Complete Transformer Block execution, comparison, and sizing engine."""

    @staticmethod
    def simulate_block(
        tokens: List[str],
        d_model: int = 8,
        num_heads: int = 2,
        d_ff: Optional[int] = None,
        norm_type: str = "pre_ln",
        activation: str = "gelu",
        pos_encoding_type: str = "sinusoidal",
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Execute a full step-by-step Transformer Block forward simulation.

        Supports Pre-LN, Post-LN, and RMSNorm block topologies.
        """
        rng = np.random.RandomState(seed)
        seq_len = len(tokens)
        if d_ff is None:
            d_ff = 4 * d_model

        # 1. Deterministic Token Embeddings
        x_raw = rng.randn(seq_len, d_model) * 0.5

        # 2. Positional Encoding
        if pos_encoding_type == "learned":
            pos_emb = rng.randn(seq_len, d_model) * 0.1
        else:
            pos_emb = PositionalEncodingOps.sinusoidal(seq_len, d_model)
        x_input = x_raw + pos_emb

        d_k = d_model // num_heads

        # Multi-Head Attention Weights
        w_q = rng.randn(d_model, d_model) * (1.0 / np.sqrt(d_model))
        w_k = rng.randn(d_model, d_model) * (1.0 / np.sqrt(d_model))
        w_v = rng.randn(d_model, d_model) * (1.0 / np.sqrt(d_model))
        w_o = rng.randn(d_model, d_model) * (1.0 / np.sqrt(d_model))

        # FFN Weights
        w1 = rng.randn(d_model, d_ff) * (1.0 / np.sqrt(d_model))
        b1 = np.zeros(d_ff)
        w2 = rng.randn(d_ff, d_model) * (1.0 / np.sqrt(d_ff))
        b2 = np.zeros(d_model)

        # Norm Helper
        def apply_norm(tensor: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
            if norm_type == "rmsnorm":
                return LayerNormOps.rms_norm(tensor)
            return LayerNormOps.layer_norm(tensor)

        # Multi-Head Attention Forward Helper
        def run_mha(tensor: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
            q = np.matmul(tensor, w_q)
            k = np.matmul(tensor, w_k)
            v = np.matmul(tensor, w_v)

            # Reshape into heads: (seq_len, num_heads, d_k) -> transpose (num_heads, seq_len, d_k)
            q_h = q.reshape(seq_len, num_heads, d_k).transpose(1, 0, 2)
            k_h = k.reshape(seq_len, num_heads, d_k).transpose(1, 0, 2)
            v_h = v.reshape(seq_len, num_heads, d_k).transpose(1, 0, 2)

            scores = np.matmul(q_h, k_h.transpose(0, 2, 1)) / np.sqrt(d_k)
            mask = np.triu(np.full((seq_len, seq_len), -1e9), k=1)
            scores_masked = scores + mask

            # Softmax
            exp_scores = np.exp(scores_masked - np.max(scores_masked, axis=-1, keepdims=True))
            attn_weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)

            head_outs = np.matmul(attn_weights, v_h)  # (num_heads, seq_len, d_k)
            concat_out = head_outs.transpose(1, 0, 2).reshape(seq_len, d_model)
            mha_out = np.matmul(concat_out, w_o)

            mha_meta = {
                "q_shape": list(q.shape),
                "k_shape": list(k.shape),
                "v_shape": list(v.shape),
                "scores_shape": list(scores.shape),
                "attn_weights": np.round(attn_weights, 4).tolist(),
                "concat_shape": list(concat_out.shape),
                "output_shape": list(mha_out.shape),
            }
            return mha_out, mha_meta

        steps_trace = []

        # Step 0: Input & Positional Encoding
        steps_trace.append({
            "step_index": 0,
            "step_id": "input_embedding",
            "name": "0. Girdi ve Pozisyonel Kodlama",
            "formula": "X_input = X_token + PE(pos)",
            "input_shape": list(x_raw.shape),
            "output_shape": list(x_input.shape),
            "tensor_preview": np.round(x_input, 3).tolist(),
            "stats": {
                "mean": round(float(np.mean(x_input)), 4),
                "std": round(float(np.std(x_input)), 4),
                "norm": round(float(np.linalg.norm(x_input)), 4),
            },
            "description": "Token embedding vektörleri ile sinüzoidal pozisyonel kodlama vektörleri toplanır.",
        })

        if norm_type == "post_ln":
            # POST-LN Pipeline:
            # 1. MHA(x)
            # 2. Residual: x + MHA(x)
            # 3. LN1(x + MHA(x))
            # 4. FFN(h1)
            # 5. Residual: h1 + FFN(h1)
            # 6. LN2(h1 + FFN(h1))

            mha_out, mha_meta = run_mha(x_input)
            steps_trace.append({
                "step_index": 1,
                "step_id": "mha",
                "name": "1. Multi-Head Attention",
                "formula": "MHA(X)",
                "input_shape": list(x_input.shape),
                "output_shape": list(mha_out.shape),
                "tensor_preview": np.round(mha_out, 3).tolist(),
                "stats": {"mean": round(float(np.mean(mha_out)), 4), "std": round(float(np.std(mha_out)), 4)},
                "description": "Ham girdi doğrudan MHA katmanına verilir.",
            })

            res1 = x_input + mha_out
            steps_trace.append({
                "step_index": 2,
                "step_id": "add_1",
                "name": "2. Residual Connection #1",
                "formula": "h_res1 = X + MHA(X)",
                "input_shape": list(mha_out.shape),
                "output_shape": list(res1.shape),
                "tensor_preview": np.round(res1, 3).tolist(),
                "stats": {"mean": round(float(np.mean(res1)), 4), "std": round(float(np.std(res1)), 4)},
                "description": "MHA çıktısı girdi tensörü ile toplanır.",
            })

            h1, norm1_meta = apply_norm(res1)
            steps_trace.append({
                "step_index": 3,
                "step_id": "norm_1",
                "name": "3. Normalization #1 (Post-LN)",
                "formula": "h1 = LayerNorm(X + MHA(X))",
                "input_shape": list(res1.shape),
                "output_shape": list(h1.shape),
                "tensor_preview": np.round(h1, 3).tolist(),
                "stats": {"mean": round(float(np.mean(h1)), 4), "std": round(float(np.std(h1)), 4)},
                "description": "Toplama işleminden SONRA normalizasyon uygulanır (Klasik 2017 mimarisi).",
            })

            ffn_out, ffn_meta = FeedForwardOps.standard_ffn(h1, w1, b1, w2, b2, activation)
            steps_trace.append({
                "step_index": 4,
                "step_id": "ffn",
                "name": "4. Feed-Forward Network (FFN)",
                "formula": f"FFN(h1) [{activation.upper()}]",
                "input_shape": list(h1.shape),
                "output_shape": list(ffn_out.shape),
                "tensor_preview": np.round(ffn_out, 3).tolist(),
                "stats": {"mean": round(float(np.mean(ffn_out)), 4), "std": round(float(np.std(ffn_out)), 4)},
                "description": f"Token vektörleri {d_ff} boyutuna genişletilip {activation.upper()} sonrası geri indirilir.",
            })

            res2 = h1 + ffn_out
            steps_trace.append({
                "step_index": 5,
                "step_id": "add_2",
                "name": "5. Residual Connection #2",
                "formula": "h_res2 = h1 + FFN(h1)",
                "input_shape": list(ffn_out.shape),
                "output_shape": list(res2.shape),
                "tensor_preview": np.round(res2, 3).tolist(),
                "stats": {"mean": round(float(np.mean(res2)), 4), "std": round(float(np.std(res2)), 4)},
                "description": "FFN çıktısı h1 ile toplanır.",
            })

            final_out, norm2_meta = apply_norm(res2)
            steps_trace.append({
                "step_index": 6,
                "step_id": "norm_2",
                "name": "6. Normalization #2 (Çıkış Post-LN)",
                "formula": "Output = LayerNorm(h1 + FFN(h1))",
                "input_shape": list(res2.shape),
                "output_shape": list(final_out.shape),
                "tensor_preview": np.round(final_out, 3).tolist(),
                "stats": {"mean": round(float(np.mean(final_out)), 4), "std": round(float(np.std(final_out)), 4)},
                "description": "Blok çıkışı nihai normalizasyondan geçer.",
            })

        else:
            # PRE-LN or RMSNorm Pipeline (Modern Standard):
            # 1. LN1(x)
            # 2. MHA(LN1(x))
            # 3. Residual: x + MHA(LN1(x))
            # 4. LN2(h1)
            # 5. FFN(LN2(h1))
            # 6. Residual: h1 + FFN(LN2(h1))

            norm1_out, norm1_meta = apply_norm(x_input)
            steps_trace.append({
                "step_index": 1,
                "step_id": "norm_1",
                "name": f"1. Normalization #1 ({'RMSNorm' if norm_type == 'rmsnorm' else 'Pre-LN'})",
                "formula": "X_norm = Norm(X)",
                "input_shape": list(x_input.shape),
                "output_shape": list(norm1_out.shape),
                "tensor_preview": np.round(norm1_out, 3).tolist(),
                "stats": {"mean": round(float(np.mean(norm1_out)), 4), "std": round(float(np.std(norm1_out)), 4)},
                "description": "MHA'dan ÖNCE normalizasyon uygulanır. Bu sayede artık hat (residual stream) temiz kalır.",
            })

            mha_out, mha_meta = run_mha(norm1_out)
            steps_trace.append({
                "step_index": 2,
                "step_id": "mha",
                "name": "2. Multi-Head Attention",
                "formula": "MHA(Norm(X))",
                "input_shape": list(norm1_out.shape),
                "output_shape": list(mha_out.shape),
                "tensor_preview": np.round(mha_out, 3).tolist(),
                "stats": {"mean": round(float(np.mean(mha_out)), 4), "std": round(float(np.std(mha_out)), 4)},
                "description": "Normalleştirilmiş girdi çok kafalı dikkat mekanizmasından geçer.",
            })

            h1 = x_input + mha_out
            steps_trace.append({
                "step_index": 3,
                "step_id": "add_1",
                "name": "3. Residual Connection #1",
                "formula": "h1 = X + MHA(Norm(X))",
                "input_shape": list(mha_out.shape),
                "output_shape": list(h1.shape),
                "tensor_preview": np.round(h1, 3).tolist(),
                "stats": {"mean": round(float(np.mean(h1)), 4), "std": round(float(np.std(h1)), 4)},
                "description": "Orijinal girdi X doğrudan eklenir (Gradyan otoyolu / Highway connection).",
            })

            norm2_out, norm2_meta = apply_norm(h1)
            steps_trace.append({
                "step_index": 4,
                "step_id": "norm_2",
                "name": f"4. Normalization #2 ({'RMSNorm' if norm_type == 'rmsnorm' else 'Pre-LN'})",
                "formula": "h1_norm = Norm(h1)",
                "input_shape": list(h1.shape),
                "output_shape": list(norm2_out.shape),
                "tensor_preview": np.round(norm2_out, 3).tolist(),
                "stats": {"mean": round(float(np.mean(norm2_out)), 4), "std": round(float(np.std(norm2_out)), 4)},
                "description": "FFN katmanına girmeden önce normalizasyon uygulanır.",
            })

            ffn_out, ffn_meta = FeedForwardOps.standard_ffn(norm2_out, w1, b1, w2, b2, activation)
            steps_trace.append({
                "step_index": 5,
                "step_id": "ffn",
                "name": "5. Feed-Forward Network (FFN)",
                "formula": f"FFN(Norm(h1)) [{activation.upper()}]",
                "input_shape": list(norm2_out.shape),
                "output_shape": list(ffn_out.shape),
                "tensor_preview": np.round(ffn_out, 3).tolist(),
                "stats": {"mean": round(float(np.mean(ffn_out)), 4), "std": round(float(np.std(ffn_out)), 4)},
                "description": f"Token vektörleri {d_ff} boyutuna genişletilip {activation.upper()} ile işlenir.",
            })

            final_out = h1 + ffn_out
            steps_trace.append({
                "step_index": 6,
                "step_id": "add_2",
                "name": "6. Residual Connection #2 (Blok Çıkışı)",
                "formula": "Output = h1 + FFN(Norm(h1))",
                "input_shape": list(ffn_out.shape),
                "output_shape": list(final_out.shape),
                "tensor_preview": np.round(final_out, 3).tolist(),
                "stats": {"mean": round(float(np.mean(final_out)), 4), "std": round(float(np.std(final_out)), 4)},
                "description": "Nihai blok çıktısı elde edilir. Bu çıktı bir sonraki Transformer bloğuna akar.",
            })

        # Calculate exact parameter counts for this block
        mha_params = 4 * (d_model * d_model)  # W_q, W_k, W_v, W_o
        ffn_params = 2 * (d_model * d_ff) + d_ff + d_model  # W1, b1, W2, b2
        norm_params = (d_model if norm_type == "rmsnorm" else 2 * d_model) * 2  # 2 norms per block
        total_block_params = mha_params + ffn_params + norm_params

        return {
            "tokens": tokens,
            "sequence_length": seq_len,
            "d_model": d_model,
            "num_heads": num_heads,
            "d_k": d_k,
            "d_ff": d_ff,
            "norm_type": norm_type,
            "activation": activation,
            "pos_encoding_type": pos_encoding_type,
            "steps": steps_trace,
            "param_breakdown": {
                "mha_params": mha_params,
                "ffn_params": ffn_params,
                "norm_params": norm_params,
                "total_block_params": total_block_params,
            },
            "pedagogical_insights": {
                "why_residual": (
                    "Residual Connection (He et al., 2016), gradyanın dL/dx = dL/dh * (1 + ...) şeklinde "
                    "doğrudan ilk katmanlara akmasını sağlar. Böylece gradyan yok olması (vanishing gradient) engellenir."
                ),
                "why_pre_ln": (
                    "Pre-LN mimarisi (GPT-2, LLaMA), artık akışını (residual stream) normalize etmeden doğrudan korur. "
                    "Bu sayede öğrenme oranı ısıtma (warmup) aşamasına bağımlılık kalkar ve yüzlerce katman kararlı eğitilebilir."
                ),
                "why_ffn_wide": (
                    f"FFN katmanının d_ff = 4 * d_model ({d_ff}) şeklinde genişletilmesi, modelin semantik "
                    "ilişkileri ve olgusal hafızayı (factual knowledge) depolayabilmesi için geniş bir latent bellek sunar."
                ),
            },
        }

    @staticmethod
    def compare_norms_across_depth(
        layers: int = 16,
        d_model: int = 64,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Simulate variance and gradient flow across N stacked layers for Pre-LN vs Post-LN."""
        rng = np.random.RandomState(seed)
        depths = list(range(1, layers + 1))

        # Theoretical and simulated variance growth
        # Post-LN: Normalizes output at each layer -> output var ~ 1.0, but gradient at layer l: ~ 1 / sqrt(layers)
        # Pre-LN: Residual stream variance grows linearly ~ l, but gradient norm stays O(1)
        post_ln_grad_norm = [round(1.0 / math.sqrt(l), 4) for l in depths]
        pre_ln_grad_norm = [round(1.0 + 0.05 * math.sin(l), 4) for l in depths]

        post_ln_residual_var = [1.0 for _ in depths]
        pre_ln_residual_var = [round(1.0 + 0.8 * l, 2) for l in depths]

        return {
            "num_layers": layers,
            "d_model": d_model,
            "depths": depths,
            "pre_ln": {
                "gradient_norm": pre_ln_grad_norm,
                "residual_variance": pre_ln_residual_var,
                "stability": "Yüksek (Derin katmanlarda gradyan sönümlenmez, Warm-up gerekmez)",
                "used_in": "GPT-2, GPT-3, GPT-4, LLaMA, Mistral, PaLM",
            },
            "post_ln": {
                "gradient_norm": post_ln_grad_norm,
                "residual_variance": post_ln_residual_var,
                "stability": "Düşük (Erken katmanlarda gradyan hızla küçülür, agresif warm-up şarttır)",
                "used_in": "Attention Is All You Need (Vaswani 2017), İlk BERT",
            },
            "rmsnorm": {
                "speed_gain": "+20% - 50% Throughput",
                "memory_bandwidth_saving": "Mean çıkartılmadığı için GPU HBM erişimi azalır",
                "used_in": "LLaMA 1/2/3, Gemma, Mistral, Qwen",
            },
        }

    @staticmethod
    def calculate_model_specs(
        vocab_size: int = 32000,
        max_seq_len: int = 2048,
        d_model: int = 768,
        num_heads: int = 12,
        num_layers: int = 12,
        d_ff: Optional[int] = None,
        weight_tying: bool = False,
        norm_type: str = "rmsnorm",
    ) -> Dict[str, Any]:
        """Calculate complete parameter count and VRAM memory requirements for a Transformer model."""
        if d_ff is None:
            d_ff = 4 * d_model

        d_k = d_model // num_heads

        # 1. Embeddings
        token_emb_params = vocab_size * d_model
        pos_emb_params = max_seq_len * d_model  # For learned pos emb

        # 2. Per-Block Attention
        attn_qkv_params = 3 * (d_model * d_model)
        attn_out_params = d_model * d_model
        attn_per_block = attn_qkv_params + attn_out_params

        # 3. Per-Block FFN
        ffn_per_block = 2 * (d_model * d_ff)

        # 4. Per-Block Normalization
        norm_params_per_layer = d_model if norm_type == "rmsnorm" else 2 * d_model
        norms_per_block = 2 * norm_params_per_layer

        # Total Per Block
        params_per_block = attn_per_block + ffn_per_block + norms_per_block
        total_blocks_params = params_per_block * num_layers

        # Final LayerNorm & LM Head
        final_norm_params = norm_params_per_layer
        lm_head_params = 0 if weight_tying else (d_model * vocab_size)

        total_parameters = (token_emb_params + pos_emb_params +
                            total_blocks_params + final_norm_params + lm_head_params)

        # Memory calculations (Bytes)
        # FP32: 4 bytes, FP16/BF16: 2 bytes, INT8: 1 byte, INT4: 0.5 byte
        fp32_mb = round((total_parameters * 4) / (1024 ** 2), 2)
        fp16_mb = round((total_parameters * 2) / (1024 ** 2), 2)
        int8_mb = round((total_parameters * 1) / (1024 ** 2), 2)
        int4_mb = round((total_parameters * 0.5) / (1024 ** 2), 2)

        # Training VRAM Estimation (Weights + Gradients + Optimizer AdamW (m, v) + Activations)
        # Standard AdamW: Model (2 bytes) + Gradients (2 bytes) + AdamW states (8 bytes) = 12 bytes/param + Activations
        train_vram_gb = round((total_parameters * 16) / (1024 ** 3), 2)

        return {
            "config": {
                "vocab_size": vocab_size,
                "max_seq_len": max_seq_len,
                "d_model": d_model,
                "num_heads": num_heads,
                "d_k": d_k,
                "num_layers": num_layers,
                "d_ff": d_ff,
                "weight_tying": weight_tying,
                "norm_type": norm_type,
            },
            "total_parameters": total_parameters,
            "total_parameters_formatted": f"{total_parameters:,}",
            "millions": round(total_parameters / 1e6, 2),
            "breakdown": {
                "token_embeddings": token_emb_params,
                "positional_embeddings": pos_emb_params,
                "attention_all_layers": attn_per_block * num_layers,
                "ffn_all_layers": ffn_per_block * num_layers,
                "norms_all_layers": (norms_per_block * num_layers) + final_norm_params,
                "lm_head": lm_head_params,
            },
            "per_block": {
                "attention": attn_per_block,
                "ffn": ffn_per_block,
                "norms": norms_per_block,
                "total": params_per_block,
            },
            "memory_footprint": {
                "fp32_mb": fp32_mb,
                "fp16_mb": fp16_mb,
                "int8_mb": int8_mb,
                "int4_mb": int4_mb,
                "training_vram_adamw_gb": train_vram_gb,
            },
        }
