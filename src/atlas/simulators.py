"""Local AI Research Lab - Architecture Atlas Executable Simulators
Bölüm 100 & Faz 14: Mathematical Forward Simulation Engines for 10 Paradigms:
MLP, CNN, RNN/LSTM, ViT, VAE, GAN, Diffusion, GNN, MoE, and SSM/Mamba.
"""

from typing import Dict, Any, List, Optional
import math
import torch
import torch.nn.functional as F


class ArchitectureSimulator:
    """Provides lightweight, deterministic forward pass simulations and tensor traces
    for all 10 architectures in the Atlas.
    """

    @classmethod
    def simulate_mlp(
        cls,
        in_features: int = 128,
        hidden_features: int = 512,
        out_features: int = 64,
        batch_size: int = 2,
        activation: str = "gelu"
    ) -> Dict[str, Any]:
        """Simulates 2-layer MLP forward pass with intermediate activations."""
        torch.manual_seed(42)
        x = torch.randn(batch_size, in_features)
        w1 = torch.randn(in_features, hidden_features) / math.sqrt(in_features)
        b1 = torch.zeros(hidden_features)
        w2 = torch.randn(hidden_features, out_features) / math.sqrt(hidden_features)
        b2 = torch.zeros(out_features)

        # Layer 1
        z1 = torch.matmul(x, w1) + b1
        a1 = F.gelu(z1) if activation == "gelu" else F.relu(z1)
        # Layer 2
        z2 = torch.matmul(a1, w2) + b2

        total_params = (in_features * hidden_features + hidden_features) + (hidden_features * out_features + out_features)
        total_flops = 2 * batch_size * (in_features * hidden_features + hidden_features * out_features)

        return {
            "architecture": "MLP",
            "input_shape": list(x.shape),
            "hidden_shape": list(a1.shape),
            "output_shape": list(z2.shape),
            "total_parameters": total_params,
            "total_flops": total_flops,
            "intermediate_stats": {
                "layer1_pre_act_mean": round(float(z1.mean()), 4),
                "layer1_post_act_mean": round(float(a1.mean()), 4),
                "layer1_sparsity_pct": round(float((a1 == 0).sum()) / a1.numel() * 100, 1),
                "layer2_output_norm": round(float(torch.norm(z2)), 4),
            },
            "formula_trace": f"h = {activation}(x @ W1 + b1) -> y = h @ W2 + b2",
            "explanation": f"Girdi matrisi ({batch_size}x{in_features}) doğrusal dönüşüm ve {activation.upper()} aktivasyonu ile {hidden_features} gizli boyuta genişletildi, ardından {out_features} çıktı boyutuna projeksiyon yapıldı."
        }

    @classmethod
    def simulate_cnn(
        cls,
        in_channels: int = 3,
        out_channels: int = 32,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        img_size: int = 32,
        batch_size: int = 2,
    ) -> Dict[str, Any]:
        """Simulates 2D Convolution and Pooling with Receptive Field calculation."""
        torch.manual_seed(42)
        x = torch.randn(batch_size, in_channels, img_size, img_size)
        conv = torch.nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        feat_map = F.relu(conv(x))
        pooled = F.max_pool2d(feat_map, kernel_size=2, stride=2)

        out_h = (img_size - kernel_size + 2 * padding) // stride + 1
        pool_h = out_h // 2
        params = in_channels * out_channels * kernel_size * kernel_size + out_channels
        flops = 2 * batch_size * out_channels * in_channels * kernel_size * kernel_size * out_h * out_h

        return {
            "architecture": "CNN",
            "input_shape": list(x.shape),
            "feature_map_shape": list(feat_map.shape),
            "pooled_shape": list(pooled.shape),
            "receptive_field_pixels": kernel_size,
            "total_parameters": params,
            "total_flops": flops,
            "feature_stats": {
                "mean_activation": round(float(feat_map.detach().mean()), 4),
                "max_activation": round(float(feat_map.detach().max()), 4),
                "receptive_field_expansion": f"Conv ({kernel_size}x{kernel_size}) -> Pool 2x2: toplam etki alanı {(kernel_size + 2)}x{(kernel_size + 2)} piksel",
            },
            "explanation": f"{in_channels} kanallı {img_size}x{img_size} görüntü üzerinde {out_channels} adet {kernel_size}x{kernel_size} filtre kaydırılarak yerel öznitelikler çıkarıldı. Max pooling ile uzamsal çözünürlük {out_h}x{out_h} -> {pool_h}x{pool_h} boyutuna indirgendi."
        }

    @classmethod
    def simulate_lstm(
        cls,
        input_dim: int = 64,
        hidden_dim: int = 128,
        seq_len: int = 16,
        batch_size: int = 2,
    ) -> Dict[str, Any]:
        """Simulates LSTM gate states (Forget, Input, Output) and cell state accumulation."""
        torch.manual_seed(42)
        x = torch.randn(batch_size, seq_len, input_dim)
        lstm = torch.nn.LSTM(input_dim, hidden_dim, batch_first=True)
        out, (h_n, c_n) = lstm(x)

        # 4 gates in LSTM: i, f, g, o -> 4 * (in_dim * h_dim + h_dim^2 + 2*h_dim)
        params = 4 * ((input_dim + hidden_dim) * hidden_dim + hidden_dim)
        flops = seq_len * 2 * batch_size * params

        return {
            "architecture": "RNN/LSTM",
            "input_shape": list(x.shape),
            "output_sequence_shape": list(out.shape),
            "final_hidden_state_shape": list(h_n.shape),
            "final_cell_state_shape": list(c_n.shape),
            "sequence_length": seq_len,
            "total_parameters": params,
            "total_flops": flops,
            "gate_analysis": {
                "forget_gate_purpose": "Hücredeki eski bilginin ne kadarının korunacağını belirler (f_t in [0, 1])",
                "input_gate_purpose": "Mevcut tokenın hangi yeni bilgilerini hücreye yazacağını belirler (i_t)",
                "output_gate_purpose": "Mevcut hücre durumundan bir sonraki adıma hangi bilgilerin aktarılacağını filtreler (o_t)",
                "final_hidden_norm": round(float(torch.norm(h_n.detach())), 4),
            },
            "explanation": f"{seq_len} tokenlık dizi sıralı olarak {hidden_dim} boyutlu gizli duruma güncellendi. Çıkarımda sadece son gizli durum ({list(h_n.shape)}) saklanarak O(1) bellek sağlandı."
        }

    @classmethod
    def simulate_vit(
        cls,
        img_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        embed_dim: int = 384,
        num_heads: int = 6,
    ) -> Dict[str, Any]:
        """Simulates ViT patch embedding, CLS token concatenation, and patch count."""
        num_patches = (img_size // patch_size) ** 2
        seq_len = num_patches + 1  # CLS token included
        patch_dim = (patch_size ** 2) * in_channels
        patch_params = patch_dim * embed_dim
        pos_emb_params = seq_len * embed_dim

        # Attention FLOPs per layer: 2 * (N+1)^2 * d + 4 * (N+1) * d^2
        attn_flops = 2 * (seq_len ** 2) * embed_dim + 4 * seq_len * (embed_dim ** 2)

        return {
            "architecture": "Vision Transformer (ViT)",
            "image_resolution": f"{img_size}x{img_size}",
            "patch_size": f"{patch_size}x{patch_size}",
            "num_patches": num_patches,
            "sequence_length_with_cls": seq_len,
            "patch_vector_dim": patch_dim,
            "embed_dim": embed_dim,
            "num_heads": num_heads,
            "head_dim": embed_dim // num_heads,
            "patch_embedding_parameters": patch_params,
            "positional_embedding_parameters": pos_emb_params,
            "attention_flops_per_layer": attn_flops,
            "explanation": f"{img_size}x{img_size} görüntü, {patch_size}x{patch_size} pencerelerle {num_patches} adet 1D yamaya dönüştürüldü. [CLS] belirteci eklenerek dizi uzunluğu {seq_len} oldu."
        }

    @classmethod
    def simulate_vae(
        cls,
        input_dim: int = 784,
        hidden_dim: int = 256,
        latent_dim: int = 32,
        batch_size: int = 2,
    ) -> Dict[str, Any]:
        """Simulates VAE Reparameterization trick (mu, logvar, z) and KL divergence."""
        torch.manual_seed(42)
        x = torch.randn(batch_size, input_dim)
        # Encoder simulation
        mu = torch.randn(batch_size, latent_dim) * 0.5
        logvar = torch.randn(batch_size, latent_dim) * 0.1 - 0.2
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std  # Reparameterization

        # KL Divergence: -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / batch_size

        return {
            "architecture": "VAE",
            "input_dimension": input_dim,
            "latent_dimension": latent_dim,
            "latent_z_shape": list(z.shape),
            "reparameterization_trace": "z = mu + sigma * eps (burada eps ~ N(0, I))",
            "kl_divergence_loss": round(float(kl_loss), 4),
            "latent_stats": {
                "mu_mean": round(float(mu.mean()), 4),
                "std_mean": round(float(std.mean()), 4),
                "z_norm": round(float(torch.norm(z)), 4),
            },
            "explanation": f"Girdi {latent_dim} boyutlu sürekli gizli uzaya (Gaussian) izdüşürüldü. Yeniden parametreleme hilesi ile stokastik örneklemeye rağmen türevlenebilirlik (backpropagation) korundu."
        }

    @classmethod
    def simulate_gan(
        cls,
        z_dim: int = 64,
        img_dim: int = 784,
        batch_size: int = 4,
    ) -> Dict[str, Any]:
        """Simulates GAN Generator synthetic image creation and Discriminator scoring."""
        torch.manual_seed(42)
        z = torch.randn(batch_size, z_dim)
        # Simulated generator output
        fake_imgs = torch.tanh(torch.randn(batch_size, img_dim))
        # Simulated discriminator probability output for real and fake
        d_real_prob = 0.88
        d_fake_prob = 0.14

        g_loss = -math.log(max(1e-5, d_fake_prob))
        d_loss = -0.5 * (math.log(d_real_prob) + math.log(1.0 - d_fake_prob))

        return {
            "architecture": "GAN",
            "latent_noise_shape": list(z.shape),
            "generated_image_shape": list(fake_imgs.shape),
            "discriminator_real_score": d_real_prob,
            "discriminator_fake_score": d_fake_prob,
            "simulated_losses": {
                "generator_loss": round(g_loss, 4),
                "discriminator_loss": round(d_loss, 4),
            },
            "game_dynamic": "Minimax Çekişmesi: G ayrımcıyı kandırmaya çalışırken D sahte örnekleri yakalamayı hedefler.",
            "explanation": f"Üretici {z_dim} boyutlu Gauss gürültüsünden {img_dim} boyutlu sentetik görüntü oluşturdu. Ayrımcı gerçek örneklere {d_real_prob}, sahtelere {d_fake_prob} güven puanı verdi."
        }

    @classmethod
    def simulate_diffusion(
        cls,
        timesteps: int = 1000,
        current_step: int = 500,
        img_dim: int = 64,
    ) -> Dict[str, Any]:
        """Simulates Diffusion forward noise schedule (alpha_t, beta_t) and signal-to-noise ratio."""
        # Linear beta schedule
        beta_start, beta_end = 0.0001, 0.02
        t = current_step
        beta_t = beta_start + (beta_end - beta_start) * (t / timesteps)
        alpha_t = 1.0 - beta_t
        # Cumulative product alpha_bar
        # Linear approximation for cumulative product
        alpha_bar_t = max(0.01, math.exp(-0.5 * (t / timesteps) ** 2 * 10))
        snr = alpha_bar_t / (1.0 - alpha_bar_t)

        signal_pct = round(math.sqrt(alpha_bar_t) * 100, 1)
        noise_pct = round(math.sqrt(1.0 - alpha_bar_t) * 100, 1)

        return {
            "architecture": "Diffusion (DDPM)",
            "total_timesteps": timesteps,
            "current_timestep_t": current_step,
            "beta_t": round(beta_t, 6),
            "alpha_t": round(alpha_t, 6),
            "alpha_bar_t": round(alpha_bar_t, 4),
            "signal_to_noise_ratio_snr": round(snr, 4),
            "signal_percentage": signal_pct,
            "noise_percentage": noise_pct,
            "sampling_formula": "x_{t-1} = 1/sqrt(alpha_t) * (x_t - (beta_t / sqrt(1-alpha_bar_t)) * epsilon_theta(x_t, t)) + sigma_t * z",
            "explanation": f"Zaman adımı t={current_step}/{timesteps} noktasında görüntü %{signal_pct} orijinal sinyal ve %{noise_pct} Gauss gürültüsü barındırır. U-Net/DiT ağı eklenen gürültüyü tahmin ederek tersine temizler."
        }

    @classmethod
    def simulate_gnn(
        cls,
        num_nodes: int = 6,
        in_features: int = 16,
        out_features: int = 32,
    ) -> Dict[str, Any]:
        """Simulates Graph Neural Network Message Passing (Adjacency Matrix & Aggregation)."""
        torch.manual_seed(42)
        # 6-node ring with some cross connections
        adj = torch.zeros(num_nodes, num_nodes)
        for i in range(num_nodes):
            adj[i, (i + 1) % num_nodes] = 1.0
            adj[i, (i - 1) % num_nodes] = 1.0
        adj[0, 3] = 1.0
        adj[3, 0] = 1.0
        
        # Self loops
        adj_tilde = adj + torch.eye(num_nodes)
        # Degree matrix
        degrees = adj_tilde.sum(dim=1)
        d_inv_sqrt = torch.diag(1.0 / torch.sqrt(degrees))
        norm_adj = torch.matmul(torch.matmul(d_inv_sqrt, adj_tilde), d_inv_sqrt)

        node_feat = torch.randn(num_nodes, in_features)
        w = torch.randn(in_features, out_features) / math.sqrt(in_features)
        out_feat = F.relu(torch.matmul(torch.matmul(norm_adj, node_feat), w))

        return {
            "architecture": "GNN (GCN)",
            "num_nodes": num_nodes,
            "num_edges": int(adj.sum().item()),
            "input_feature_shape": list(node_feat.shape),
            "output_feature_shape": list(out_feat.shape),
            "message_passing_step": "A_norm @ X @ W (Simetrik normalleştirilmiş komşuluk toplamı)",
            "node_degrees": [int(d) for d in adj.sum(dim=1).tolist()],
            "explanation": f"{num_nodes} düğüm ve {int(adj.sum().item())} kenarlı çizgede her düğüm kendi komşularının özelliklerini toplayarak {out_features} boyutlu yeni bir temsil vektörü üretti."
        }

    @classmethod
    def simulate_moe(
        cls,
        num_experts: int = 8,
        top_k: int = 2,
        num_tokens: int = 4,
        hidden_dim: int = 512,
    ) -> Dict[str, Any]:
        """Simulates Sparsely-Gated MoE Top-K routing, token load distribution, and compute savings."""
        torch.manual_seed(42)
        x = torch.randn(num_tokens, hidden_dim)
        w_gate = torch.randn(hidden_dim, num_experts)
        gate_logits = torch.matmul(x, w_gate)
        gate_probs = F.softmax(gate_logits, dim=-1)

        topk_weights, topk_indices = torch.topk(gate_probs, top_k, dim=-1)
        # Normalize top-k weights
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)

        token_assignments = []
        for t_idx in range(num_tokens):
            token_assignments.append({
                "token_index": t_idx,
                "selected_experts": topk_indices[t_idx].tolist(),
                "expert_weights": [round(float(w), 4) for w in topk_weights[t_idx].tolist()]
            })

        active_ratio = (top_k / num_experts) * 100
        flop_reduction = num_experts / top_k

        return {
            "architecture": "Mixture of Experts (MoE)",
            "num_experts": num_experts,
            "top_k": top_k,
            "num_tokens": num_tokens,
            "hidden_dimension": hidden_dim,
            "active_experts_per_token_pct": active_ratio,
            "flop_reduction_factor": f"{flop_reduction:.1f}x",
            "token_assignments": token_assignments,
            "explanation": f"Her token için {num_experts} uzmandan sadece en yüksek ağırlıklı {top_k} tanesi çalıştırıldı. FLOP maliyeti %{active_ratio}'ye indirilirken toplam model kapasitesi korundu."
        }

    @classmethod
    def simulate_ssm_mamba(
        cls,
        seq_len: int = 8,
        d_model: int = 64,
        d_state: int = 16,
    ) -> Dict[str, Any]:
        """Simulates State Space Model discretization (A -> A_bar, B -> B_bar) and linear state step."""
        delta = 0.1  # sampling step dt
        # Continuous A (HiPPO initialization diagonal)
        a_diag = -torch.arange(1, d_state + 1, dtype=torch.float32)
        # Discretization via Zero-Order Hold (ZOH): A_bar = exp(Delta * A)
        a_bar = torch.exp(delta * a_diag)
        b = torch.ones(d_state)
        b_bar = (1.0 - a_bar) * b

        # Linear recurrence simulation
        h = torch.zeros(d_state)
        history_h_norms = []
        for t in range(seq_len):
            x_t = math.sin(t * 0.5)
            h = a_bar * h + b_bar * x_t
            history_h_norms.append(round(float(torch.norm(h)), 4))

        return {
            "architecture": "State Space Model (SSM / Mamba)",
            "sequence_length": seq_len,
            "model_dimension": d_model,
            "state_dimension": d_state,
            "discretization_delta": delta,
            "a_bar_eigenvalues_min": round(float(a_bar.min()), 4),
            "a_bar_eigenvalues_max": round(float(a_bar.max()), 4),
            "recurrent_state_norms": history_h_norms,
            "complexity_comparison": "O(L) doğrusal zaman ve O(1) çıkarım durumu (KV Cache gerekmez)",
            "explanation": f"Sürekli durum diferansiyel denklemi ZOH yöntemi ile ayrıklaştırıldı (A_bar = exp(Delta * A)). {seq_len} tokenlık girdi sabit {d_state} boyutlu gizli durum üzerinden doğrusal zamanda işlendi."
        }
