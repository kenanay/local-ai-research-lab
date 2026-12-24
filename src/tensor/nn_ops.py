"""
Neural Network Temelleri, Aktivasyonlar ve Backpropagation Modülü (Faz 4)

Linear Katman ($y = xW^T + b$), Aktivasyonlar (ReLU, GELU, Softmax),
Transformer FFN Bloğu ve Otomatik Türev (Forward, Loss, Backward, SGD).
"""

import math
from typing import Dict, Any, List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class NNOps:
    """Temel sinir ağı katmanları, aktivasyonlar ve gradyan akışı simülatörü."""

    @staticmethod
    def compute_activations(inputs: List[float]) -> Dict[str, Any]:
        """
        Verilen giriş vektörü için ReLU, GELU ve Softmax değerlerini
        ve yerel türevlerini (gradient) hesaplar.
        """
        t_in = torch.tensor(inputs, dtype=torch.float32, requires_grad=True)

        # 1. ReLU
        relu_out = F.relu(t_in)
        # ReLU türevi: x > 0 için 1, x <= 0 için 0
        relu_grad = (t_in > 0).float().tolist()

        # 2. GELU (Gaussian Error Linear Unit - Transformer standardı)
        gelu_out = F.gelu(t_in)
        
        # GELU türevi sayısal hesabı
        gelu_out.backward(torch.ones_like(t_in), retain_graph=True)
        gelu_grad = [round(g, 4) for g in t_in.grad.tolist()]
        t_in.grad.zero_()

        # 3. Softmax (Stabil softmax)
        softmax_out = F.softmax(t_in, dim=-1)

        data_points = []
        for idx, val in enumerate(inputs):
            data_points.append({
                "x": round(val, 3),
                "relu": round(relu_out[idx].item(), 4),
                "relu_derivative": relu_grad[idx],
                "gelu": round(gelu_out[idx].item(), 4),
                "gelu_derivative": gelu_grad[idx],
                "softmax": round(softmax_out[idx].item(), 4)
            })

        return {
            "inputs": inputs,
            "data_points": data_points,
            "comparisons": {
                "relu_vs_gelu": "GELU, negatif bölgede x < 0 iken tamamen sıfırlamak yerine küçük negatif değerlere izin verir (smooth). Bu durum 'Dying ReLU' (ölü nöron) sorununu ortadan kaldırır.",
                "why_gelu_in_transformers": "GPT, LLaMA, BERT ve modern tüm LLM'ler standart MLP bloklarında GELU (veya SwiGLU) aktivasyon fonksiyonunu kullanır.",
                "softmax_sum": round(sum(p["softmax"] for p in data_points), 4)
            }
        }

    @staticmethod
    def simulate_linear_forward_backward(
        input_vector: List[float],
        target_vector: List[float],
        learning_rate: float = 0.05
    ) -> Dict[str, Any]:
        """
        Tek bir Linear katman için:
        Forward Pass ($y = xW^T + b$) -> MSE Loss -> Backward Pass ($\nabla W, \nabla b$)
        -> SGD Parametre Güncellemesi adımlarını tam şeffaflıkla hesaplar.
        """
        in_features = len(input_vector)
        out_features = len(target_vector)

        # Belirlenebilir (deterministic) başlangıç ağırlıkları
        torch.manual_seed(42)
        linear = nn.Linear(in_features, out_features, bias=True)
        # Ağırlıkları ve bias'ı float tensöre dönüştür
        x = torch.tensor([input_vector], dtype=torch.float32)
        target = torch.tensor([target_vector], dtype=torch.float32)

        # Başlangıç ağırlıkları kopyası
        w_initial = linear.weight.detach().clone().numpy().tolist()
        b_initial = linear.bias.detach().clone().numpy().tolist()

        # 1. Forward Pass
        y_pred = linear(x)
        y_pred_list = [round(v, 4) for v in y_pred.squeeze(0).tolist()]

        # 2. Loss Hesabı (MSE: 0.5 * (y_pred - target)^2)
        loss = 0.5 * F.mse_loss(y_pred, target, reduction='sum')
        loss_val = round(loss.item(), 5)

        # 3. Backward Pass (Gradyan Hesabı)
        loss.backward()
        w_grad = linear.weight.grad.detach().clone().numpy().tolist()
        b_grad = linear.bias.grad.detach().clone().numpy().tolist()

        # 4. SGD Parametre Güncellemesi: W_new = W_old - lr * grad
        with torch.no_grad():
            linear.weight -= learning_rate * linear.weight.grad
            linear.bias -= learning_rate * linear.bias.grad

        w_updated = linear.weight.detach().clone().numpy().tolist()
        b_updated = linear.bias.detach().clone().numpy().tolist()

        # Detaylı adım adım formüller
        calculations = []
        for out_idx in range(out_features):
            terms = [f"({round(input_vector[in_idx], 2)} × {round(w_initial[out_idx][in_idx], 3)})" for in_idx in range(in_features)]
            calc_str = " + ".join(terms) + f" + {round(b_initial[out_idx], 3)} = {y_pred_list[out_idx]}"
            
            error = round(y_pred_list[out_idx] - target_vector[out_idx], 4)
            calculations.append({
                "output_idx": out_idx,
                "predicted": y_pred_list[out_idx],
                "target": target_vector[out_idx],
                "error": error,
                "forward_formula": f"y[{out_idx}] = " + calc_str,
                "bias_gradient": round(b_grad[out_idx], 4),
                "weight_gradients": [round(g, 4) for g in w_grad[out_idx]],
                "new_bias": round(b_updated[out_idx], 4)
            })

        total_parameters = in_features * out_features + out_features

        return {
            "in_features": in_features,
            "out_features": out_features,
            "total_parameters": total_parameters,
            "input_vector": input_vector,
            "target_vector": target_vector,
            "learning_rate": learning_rate,
            "initial_weights": [[round(v, 3) for v in row] for row in w_initial],
            "initial_bias": [round(v, 3) for v in b_initial],
            "predictions": y_pred_list,
            "loss": loss_val,
            "loss_function": "MSE Loss: L = 0.5 · Σ (y_pred - target)²",
            "weight_gradients": [[round(v, 4) for v in row] for row in w_grad],
            "bias_gradients": [round(v, 4) for v in b_grad],
            "updated_weights": [[round(v, 3) for v in row] for row in w_updated],
            "updated_bias": [round(v, 3) for v in b_updated],
            "step_details": calculations,
            "pedagogy": {
                "chain_rule": "Zincir Kuralı (Chain Rule): ∂L/∂W = (∂L/∂y) · (∂y/∂W) = (y - target) · x",
                "gradient_step": "Ağırlık Güncellemesi: W ← W - η · ∇W (Kayıp yüzeyinde eğim yönünün tersine adım)"
            }
        }

    @staticmethod
    def simulate_transformer_ffn(
        d_model: int = 4,
        d_ff: Optional[int] = None,
        sequence_length: int = 3
    ) -> Dict[str, Any]:
        """
        Transformer mimarisinin standart 2 katmanlı Feed-Forward Network (FFN)
        bloğunu simüle eder:
        x -> Linear(d_model, d_ff) -> GELU -> Linear(d_ff, d_model) -> Output
        Standart kural: d_ff = 4 * d_model
        """
        if d_ff is None:
            d_ff = 4 * d_model

        torch.manual_seed(42)
        # Token dizilimi tensörü: [1, sequence_length, d_model]
        x = torch.randn(1, sequence_length, d_model)

        fc1 = nn.Linear(d_model, d_ff)
        fc2 = nn.Linear(d_ff, d_model)

        # Adım 1: İlk Projeksiyon (Genişletme: d_model -> 4*d_model)
        h1 = fc1(x)
        # Adım 2: Non-linear aktivasyon (GELU)
        h1_act = F.gelu(h1)
        # Adım 3: İkinci Projeksiyon (Geri daraltma: 4*d_model -> d_model)
        out = fc2(h1_act)

        param_fc1 = d_model * d_ff + d_ff
        param_fc2 = d_ff * d_model + d_model
        total_ffn_params = param_fc1 + param_fc2

        return {
            "d_model": d_model,
            "d_ff": d_ff,
            "expansion_factor": f"{d_ff // d_model}x ({d_model} -> {d_ff} -> {d_model})",
            "sequence_length": sequence_length,
            "input_shape": list(x.shape),
            "hidden_expanded_shape": list(h1.shape),
            "output_shape": list(out.shape),
            "parameters": {
                "layer_1_fc1": f"[{d_ff}, {d_model}] + [{d_ff}] = {param_fc1:,} parametre",
                "layer_2_fc2": f"[{d_model}, {d_ff}] + [{d_model}] = {param_fc2:,} parametre",
                "total_params": total_ffn_params
            },
            "sample_input_token": [round(v, 3) for v in x[0, 0].tolist()],
            "sample_hidden_expanded": [round(v, 3) for v in h1_act[0, 0, :8].tolist()],
            "sample_output_token": [round(v, 3) for v in out[0, 0].tolist()],
            "pedagogy": {
                "why_ffn_expansion": "Self-attention katmanı tokenlar arasındaki ilişkiyi öğrenirken, FFN bloğu her tokenın kendi semantik bilgilerini 4 kat genişleyen yüksek boyutlu uzayda zenginleştirir (Key-Value hafızası gibi çalışır).",
                "position_wise": "FFN bloğu her token pozisyonuna tamamen bağımsız ve paralel olarak uygulanır (Position-wise Feed-Forward Network)."
            }
        }
