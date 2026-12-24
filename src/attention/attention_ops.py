"""
Faz 5 - Attention Lab Hesaplama ve Simülasyon Motoru
Scaled Dot-Product Attention, Multi-Head Attention (MHA) ve FlashAttention mimarisi.
"""

import math
import hashlib
from typing import List, Dict, Any, Optional
import torch
import torch.nn.functional as F


class AttentionOps:
    """Scaled Dot-Product Attention ve pedagojik 13 aşamalı hesaplama motoru."""

    @staticmethod
    def _generate_deterministic_embeddings(tokens: List[str], d_model: int) -> List[List[float]]:
        """Token semantiğini temsil eden deterministik, normalize embedding vektörleri üretir."""
        embeddings = []
        for idx, token in enumerate(tokens):
            h = hashlib.sha256(f"{token}_{idx}_embed".encode()).hexdigest()
            raw = [((int(h[i:i+4], 16) / 65535.0) * 2.0 - 1.0) for i in range(0, min(len(h)-4, d_model*4), 4)]
            while len(raw) < d_model:
                raw.append(math.sin(len(raw) + idx))
            raw = raw[:d_model]
            norm = math.sqrt(sum(x*x for x in raw)) or 1.0
            embeddings.append([round(x / norm, 4) for x in raw])
        return embeddings

    @staticmethod
    def _generate_weight_matrix(in_dim: int, out_dim: int, seed_prefix: str) -> List[List[float]]:
        """Deterministik ve ortogonalimsi projeksiyon ağırlık matrisi üretir."""
        weights = []
        for i in range(in_dim):
            row = []
            for j in range(out_dim):
                h = hashlib.sha256(f"{seed_prefix}_{i}_{j}".encode()).hexdigest()
                val = ((int(h[:4], 16) / 65535.0) * 2.0 - 1.0) / math.sqrt(in_dim)
                row.append(round(val, 4))
            weights.append(row)
        return weights

    @classmethod
    def simulate_pipeline(
        cls,
        tokens: List[str],
        d_model: int = 4,
        d_k: int = 4,
        causal: bool = True,
        temperature: float = 1.0
    ) -> Dict[str, Any]:
        """
        13 Aşamalı Scaled Dot-Product Attention Pipeline Simülasyonu:
        1. Input X (T x d_model)
        2. W_q, W_k, W_v (d_model x d_k)
        3. Q, K, V Projeksiyonları (T x d_k)
        4. QK^T Ham Skorlar (T x T)
        5. Ölçekleme: QK^T / sqrt(d_k)
        6. Causal Maskeleme (-inf)
        7. Softmax (Toplam = 1.0)
        8. Attention Ağırlıkları (Heatmap)
        9. Output Context Vektörleri O = A x V (T x d_k)
        """
        T = len(tokens)
        if T == 0:
            raise ValueError("En az 1 token girilmelidir.")

        # 1. Input Matrix X (T x d_model)
        X = cls._generate_deterministic_embeddings(tokens, d_model)

        # 2. Weight Matrices (d_model x d_k)
        W_q = cls._generate_weight_matrix(d_model, d_k, "W_q")
        W_k = cls._generate_weight_matrix(d_model, d_k, "W_k")
        W_v = cls._generate_weight_matrix(d_model, d_k, "W_v")

        # PyTorch Tensörlerine Çevir
        t_X = torch.tensor(X, dtype=torch.float32)
        t_Wq = torch.tensor(W_q, dtype=torch.float32)
        t_Wk = torch.tensor(W_k, dtype=torch.float32)
        t_Wv = torch.tensor(W_v, dtype=torch.float32)

        # 3. Linear Projections: Q = X @ W_q, K = X @ W_k, V = X @ W_v
        t_Q = torch.matmul(t_X, t_Wq)
        t_K = torch.matmul(t_X, t_Wk)
        t_V = torch.matmul(t_X, t_Wv)

        Q = [[round(v, 4) for v in row] for row in t_Q.tolist()]
        K = [[round(v, 4) for v in row] for row in t_K.tolist()]
        V = [[round(v, 4) for v in row] for row in t_V.tolist()]

        # 4. Raw Scores S = Q @ K^T (T x T)
        t_raw_scores = torch.matmul(t_Q, t_K.transpose(-2, -1))
        raw_scores = [[round(v, 4) for v in row] for row in t_raw_scores.tolist()]

        # 5. Scaling: S / sqrt(d_k)
        scale_factor = math.sqrt(d_k)
        t_scaled_scores = t_raw_scores / scale_factor
        if temperature > 0 and temperature != 1.0:
            t_scaled_scores = t_scaled_scores / temperature

        scaled_scores = [[round(v, 4) for v in row] for row in t_scaled_scores.tolist()]

        # 6. Causal Masking
        mask_matrix = []
        t_masked_scores = t_scaled_scores.clone()
        for i in range(T):
            row_mask = []
            for j in range(T):
                if causal and j > i:
                    row_mask.append(0)  # Masked
                    t_masked_scores[i, j] = -1e9
                else:
                    row_mask.append(1)  # Visible
            mask_matrix.append(row_mask)

        # 7. Softmax: A = Softmax(Masked_Scaled_Scores)
        t_attn_weights = F.softmax(t_masked_scores, dim=-1)
        attn_weights = [[round(v, 4) for v in row] for row in t_attn_weights.tolist()]

        # 8. Output Context Matrix: O = A @ V (T x d_k)
        t_output = torch.matmul(t_attn_weights, t_V)
        output_matrix = [[round(v, 4) for v in row] for row in t_output.tolist()]

        # Adım adım hücre detayları (Cell formulas)
        cell_details = []
        for i in range(T):
            for j in range(T):
                q_vec = Q[i]
                k_vec = K[j]
                raw_dot = raw_scores[i][j]
                scaled_val = scaled_scores[i][j]
                is_masked = bool(causal and j > i)
                weight = attn_weights[i][j]

                # Formül dökümü
                dot_terms = [f"({q_vec[l]} × {k_vec[l]})" for l in range(min(d_k, 4))]
                if d_k > 4:
                    dot_terms.append(f"... + {d_k - 4} terim")
                dot_str = " + ".join(dot_terms)

                formula = (
                    f"Token[{i}]('{tokens[i]}') -> Token[{j}]('{tokens[j]}'):\n"
                    f"Ham Skor Q·Kᵀ = {dot_str} = {raw_dot}\n"
                    f"Ölçeklenmiş = {raw_dot} / √{d_k} = {scaled_val}\n"
                    f"Maske Durumu: {'-∞ (Gelecek Token Maskelendi)' if is_masked else 'Görünür'}\n"
                    f"Softmax Dikkat Ağırlığı A[{i}][{j}] = {weight:.4f} ({weight * 100:.1f}%)"
                )

                cell_details.append({
                    "row": i,
                    "col": j,
                    "query_token": tokens[i],
                    "key_token": tokens[j],
                    "raw_score": raw_dot,
                    "scaled_score": scaled_val,
                    "is_masked": is_masked,
                    "attention_weight": weight,
                    "formula": formula
                })

        # Donanımsal ve Pedagojik Açıklamalar
        pedagogy = {
            "why_scaling": (
                f"Neden √d_k ({scale_factor:.2f})'ye bölüyoruz? Eğer Q ve K bileşenleri ortalama 0, "
                f"varyans 1 ise, dot product'ın varyansı d_k={d_k} olur. Boyut büyüdükçe dot product aşırı büyür "
                f"ve Softmax'ı doyum noktasına iterek gradyanları sıfırlar (Vanishing Gradient). "
                f"√d_k ölçeklemesi varyansı 1'e geri getirir."
            ),
            "why_causal_mask": (
                "Oto-regresif (GPT tipi) modeller sonraki kelimeyi tahmin ederken gelecekteki token'ları göremez. "
                "Causal Mask gelecekteki pozisyonlara -∞ vererek Softmax çıkışında dikkat ağırlıklarını tam olarak 0.0 yapar."
            ),
            "complexity": (
                f"T={T} token için Attention Matrisi {T}x{T} = {T*T} elemandır. "
                f"Karmaşıklık O(T² · d)'dir. Context uzunluğu 2 katına çıkarsa hesaplama ve bellek 4 katına çıkar."
            )
        }

        return {
            "tokens": tokens,
            "sequence_length": T,
            "d_model": d_model,
            "d_k": d_k,
            "causal": causal,
            "temperature": temperature,
            "scale_factor": round(scale_factor, 4),
            "stages": {
                "1_input_matrix_X": {"shape": [T, d_model], "data": X},
                "2_weights": {
                    "W_q": {"shape": [d_model, d_k], "data": W_q},
                    "W_k": {"shape": [d_model, d_k], "data": W_k},
                    "W_v": {"shape": [d_model, d_k], "data": W_v}
                },
                "3_projections": {
                    "Q": {"shape": [T, d_k], "data": Q},
                    "K": {"shape": [T, d_k], "data": K},
                    "V": {"shape": [T, d_k], "data": V}
                },
                "4_raw_scores": {"shape": [T, T], "data": raw_scores},
                "5_scaled_scores": {"shape": [T, T], "data": scaled_scores},
                "6_mask": {"shape": [T, T], "data": mask_matrix},
                "7_attention_weights": {"shape": [T, T], "data": attn_weights},
                "8_output": {"shape": [T, d_k], "data": output_matrix}
            },
            "cell_details": cell_details,
            "pedagogy": pedagogy
        }


class MultiHeadAttentionOps:
    """Çoklu Başlı Dikkat (Multi-Head Attention - MHA) Simülasyonu."""

    @classmethod
    def simulate_mha(
        cls,
        tokens: List[str],
        d_model: int = 8,
        num_heads: int = 2,
        causal: bool = True
    ) -> Dict[str, Any]:
        """
        Multi-Head Attention Simülasyonu:
        - d_k = d_model / num_heads
        - Her kafa için bağımsız Q_h, K_h, V_h
        - Her kafa için bağımsız Attention Heatmap
        - Concat(Head_1, ..., Head_h)
        - W_O Çıkış Projeksiyonu
        """
        T = len(tokens)
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) baş sayısına ({num_heads}) kalansız bölünmelidir!")

        d_k = d_model // num_heads

        # Girdi Matrisi X (T x d_model)
        X = AttentionOps._generate_deterministic_embeddings(tokens, d_model)
        t_X = torch.tensor(X, dtype=torch.float32)

        heads_data = []
        head_outputs = []

        for h in range(num_heads):
            # Her kafa için ayrı projeksiyon matrisleri
            W_q_h = AttentionOps._generate_weight_matrix(d_model, d_k, f"head_{h}_Wq")
            W_k_h = AttentionOps._generate_weight_matrix(d_model, d_k, f"head_{h}_Wk")
            W_v_h = AttentionOps._generate_weight_matrix(d_model, d_k, f"head_{h}_Wv")

            t_Wq = torch.tensor(W_q_h, dtype=torch.float32)
            t_Wk = torch.tensor(W_k_h, dtype=torch.float32)
            t_Wv = torch.tensor(W_v_h, dtype=torch.float32)

            t_Q = torch.matmul(t_X, t_Wq)
            t_K = torch.matmul(t_X, t_Wk)
            t_V = torch.matmul(t_X, t_Wv)

            # Scaled Dot Product
            scores = torch.matmul(t_Q, t_K.transpose(-2, -1)) / math.sqrt(d_k)
            if causal:
                for i in range(T):
                    for j in range(T):
                        if j > i:
                            scores[i, j] = -1e9

            attn = F.softmax(scores, dim=-1)
            out_h = torch.matmul(attn, t_V)

            heads_data.append({
                "head_index": h,
                "name": f"Head {h + 1}",
                "role_hypothesis": (
                    "Sözdizimsel / Önceki Token Bağıntısı" if h == 0 else
                    "Semantik / Uzak Bağıntı" if h == 1 else
                    f"Özelleşmiş Dikkat Ekseni #{h + 1}"
                ),
                "d_k": d_k,
                "attention_matrix": [[round(v, 4) for v in row] for row in attn.tolist()],
                "output_matrix": [[round(v, 4) for v in row] for row in out_h.tolist()]
            })
            head_outputs.append(out_h)

        # Concatenate: Concat(Head_1, ..., Head_h) -> [T, d_model]
        t_concat = torch.cat(head_outputs, dim=-1)
        concat_matrix = [[round(v, 4) for v in row] for row in t_concat.tolist()]

        # Linear Output Projection: W_O (d_model x d_model)
        W_o = AttentionOps._generate_weight_matrix(d_model, d_model, "W_o_proj")
        t_Wo = torch.tensor(W_o, dtype=torch.float32)
        t_mha_output = torch.matmul(t_concat, t_Wo)
        mha_output_matrix = [[round(v, 4) for v in row] for row in t_mha_output.tolist()]

        total_parameters = (
            num_heads * (d_model * d_k * 3)  # W_q, W_k, W_v
            + (d_model * d_model)             # W_o
        )

        return {
            "tokens": tokens,
            "sequence_length": T,
            "d_model": d_model,
            "num_heads": num_heads,
            "d_k": d_k,
            "causal": causal,
            "total_parameters": total_parameters,
            "heads": heads_data,
            "concat_shape": [T, d_model],
            "concat_matrix": concat_matrix,
            "W_o_shape": [d_model, d_model],
            "final_output": mha_output_matrix,
            "pedagogy": {
                "why_multi_head": (
                    f"Tek bir dikkat kafası (Single-Head) tüm token ilişkilerini tek bir ortalama dağılıma sıkıştırmak zorundadır. "
                    f"{num_heads} farklı kafa ile model; biri özne-yüklem ilişkisine, diğeri zamansal dizilime, "
                    f"bir diğeri ise niteleme sıfatlarına aynı anda ve bağımsız alt-uzaylarda (d_k={d_k}) odaklanabilir."
                ),
                "concat_logic": (
                    f"Tüm {num_heads} kafa çıktısı ({num_heads} × {d_k} = {d_model}) yatayda birleştirilerek (Concat), "
                    f"orijinal d_model={d_model} boyutundaki bilgi uzayına W_O matrisi ile geri projeksiyon yapılır."
                )
            }
        }


class FlashAttentionPedagogy:
    """FlashAttention vs Standart Attention Donanım ve Bellek Karşılaştırması."""

    @staticmethod
    def compare_mechanisms(seq_len: int = 1024, d_model: int = 64) -> Dict[str, Any]:
        """Standart Attention ile FlashAttention arasındaki bellek ve HBM/SRAM farkını hesaplar."""
        # 1. Standart Attention:
        # T x T boyutunda Attention Matrisi HBM (High Bandwidth Memory - VRAM) üzerinde saklanır.
        attn_matrix_elements = seq_len * seq_len
        attn_matrix_bytes = attn_matrix_elements * 2  # fp16/bf16
        attn_matrix_mb = attn_matrix_bytes / (1024 * 1024)

        # 2. FlashAttention (Dao et al.):
        # Tiling yöntemiyle Q, K, V blokları SRAM (L1/L2 on-chip cache) içine alınır,
        # T x T matrisi HBM'e ASLA yazılmaz. Online Softmax ile tek geçişte hesaplanır.
        sram_block_size = 128
        flash_memory_bytes = sram_block_size * d_model * 2 * 4  # Blok boyutu
        flash_memory_kb = flash_memory_bytes / 1024

        return {
            "sequence_length": seq_len,
            "d_model": d_model,
            "standard_attention": {
                "hbm_memory_mb": round(attn_matrix_mb, 2),
                "hbm_io_complexity": "O(T²)",
                "bottleneck": "Memory-Bound (VRAM Bant Genişliği Darboğazı)"
            },
            "flash_attention": {
                "on_chip_sram_kb": round(flash_memory_kb, 2),
                "hbm_memory_mb": 0.0,
                "hbm_io_complexity": "O(T)",
                "speedup_typical": "2x - 4x daha hızlı",
                "technique": "Online Softmax + Tiling (Bloklu Hesaplama)"
            },
            "summary": (
                f"T={seq_len} uzunluğunda standart attention {attn_matrix_mb:.2f} MB VRAM harcarken, "
                f"FlashAttention T×T matrisini VRAM'e hiç yazmaz (0 MB). "
                f"Hesaplamayı GPU SRAM çekirdeklerinde tiling ile yaparak bellek aktarım gecikmesini ortadan kaldırır."
            )
        }
