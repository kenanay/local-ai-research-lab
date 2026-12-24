"""Local AI Research Lab - Architecture Atlas Definitions
Bölüm 100 & Faz 14: Deep Learning & AI Architecture Atlas
Catalog of 10 foundational neural network paradigms beyond standard Transformers.
"""

from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional


@dataclass
class ArchitectureSpec:
    id: str
    name: str
    acronym: str
    category: str  # 'Foundational', 'Computer Vision', 'Generative', 'Sequential', 'Advanced Modern'
    invention_year: int
    pioneers: str
    problem_statement: str
    core_idea: str
    math_formulation: str
    complexity_time: str
    complexity_space: str
    inductive_bias: str
    key_advantages: List[str]
    limitations: List[str]
    dominant_use_cases: List[str]
    comparison_with_transformer: str
    pytorch_snippet: str
    reference_papers: List[str]
    default_parameters: Dict[str, Any]


ATLAS_CATALOG: Dict[str, ArchitectureSpec] = {
    "mlp": ArchitectureSpec(
        id="mlp",
        name="Multilayer Perceptron (Feedforward Network)",
        acronym="MLP",
        category="Foundational",
        invention_year=1986,
        pioneers="Rumelhart, Hinton, Williams",
        problem_statement="Doğrusal olmayan (non-linear) karmaşık fonksiyonları ve girdi-çıktı haritalamalarını genelleyebilmek.",
        core_idea="Girdilerin ağırlıklı matris çarpımı ve ardından doğrusal olmayan bir aktivasyon fonksiyonundan (GELU, ReLU) geçirilmesi. Katmanların ardışık bağlanması Evrensel Yaklaşım Teoremi'ni (Universal Approximation Theorem) sağlar.",
        math_formulation="h^{(l+1)} = \\sigma\\left(W^{(l)} h^{(l)} + b^{(l)}\\right)",
        complexity_time="O(d_{in} \\cdot d_{out}) matris çarpım maliyeti",
        complexity_space="O(d_{in} \\cdot d_{out}) parametre boyutu",
        inductive_bias="Zayıf (Weak): Konumsal, zamansal veya hiyerarşik yapı varsayımı yoktur. Her özellik birbirine eşit bağlanır (fully connected).",
        key_advantages=[
            "Herhangi bir sürekli fonksiyonu yeterli nöron ile yaklaşık olarak öğrenebilir",
            "Tüm modern derin modellerin (Transformer FFN katmanları dahil) temel hesaplama bloğudur",
            "Donanım (GEMM) üzerinde maksimum paralel verimle çalışır"
        ],
        limitations=[
            "Girdi boyutunun sabit olmasını gerektirir; değişken uzunluklu dizileri doğal olarak işleyemez",
            "Uzamsal veya zamansal ilişkileri (yerellik) dikkate almadığı için yüksek boyutlu verilerde aşırı parametre gerektirir"
        ],
        dominant_use_cases=[
            "Tabüler veri modelleme",
            "Transformer mimarilerinin FFN / MLP blokları",
            "Sınıflandırma ve regresyon kafaları (Head layers)"
        ],
        comparison_with_transformer="Transformer mimarisindeki iki temel bileşenden biridir (Self-Attention tokenlar arası etkileşimi kurarken, MLP her tokenın kendi özellik temsilini dönüştürür).",
        pytorch_snippet="""import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, in_features, hidden_features, out_features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_features),
            nn.GELU(),
            nn.Linear(hidden_features, out_features)
        )
    def forward(self, x):
        return self.net(x)""",
        reference_papers=["Learning representations by back-propagating errors (Rumelhart et al., 1986)"],
        default_parameters={"in_features": 128, "hidden_features": 512, "out_features": 64, "activation": "gelu"}
    ),

    "cnn": ArchitectureSpec(
        id="cnn",
        name="Convolutional Neural Network",
        acronym="CNN",
        category="Computer Vision",
        invention_year=1998,
        pioneers="Yann LeCun (LeNet), Krizhevsky (AlexNet)",
        problem_statement="Görüntü gibi 2D/3D uzamsal ızgaralarda piksel yerelliğini ve öteleme simetrisini (translation invariance) yakalamak.",
        core_idea="Küçük öğrenilebilir çekirdeklerin (kernel / filtre) görüntü üzerinde kaydırılarak (convolution) yerel özellikleri çıkarması ve ağırlıkların uzamsal olarak paylaşılması.",
        math_formulation="S(i, j) = (I * K)(i, j) = \\sum_m \\sum_n I(i+m, j+n) K(m, n)",
        complexity_time="O(C_{in} \\cdot C_{out} \\cdot K_h \\cdot K_w \\cdot H \\cdot W)",
        complexity_space="O(C_{in} \\cdot C_{out} \\cdot K_h \\cdot K_w) - Parametre sayısı görüntü çözünürlüğünden bağımsızdır!",
        inductive_bias="Güçlü (Strong): Yerellik (Locality) ve Öteleme Değişmezliği (Translation Invariance). Yan yana pikseller birbirine bağlıdır.",
        key_advantages=[
            "Ağırlık paylaşımı sayesinde MLP'ye göre kat kat daha az parametre kullanır",
            "Farklı görüntü boyutlarına doğal uyum sağlar",
            "Hiyerarşik özellik çıkarımı: İlk katmanlar kenarları, derin katmanlar nesneleri öğrenir"
        ],
        limitations=[
            "Küçük çekirdekler nedeniyle küresel bağlamı (global context) ancak çok derin katmanlarda yakalayabilir",
            "Dizisel ve dil verilerinde uzun menzilli ilişkileri kurmakta zorlanır"
        ],
        dominant_use_cases=[
            "Görüntü sınıflandırma (ResNet, ConvNeXt)",
            "Nesne tespiti (YOLO, Faster-RCNN)",
            "Tıbbi görüntüleme ve segmentasyon (U-Net)"
        ],
        comparison_with_transformer="Vision Transformer (ViT) küresel dikkati doğrudan kurarken, CNN güçlü yerellik önyargısı (inductive bias) sayesinde az veriyle daha hızlı ve kararlı öğrenir.",
        pytorch_snippet="""import torch.nn as nn

class ConvNetBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU()
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))""",
        reference_papers=["Gradient-based learning applied to document recognition (LeCun et al., 1998)", "ImageNet Classification with Deep CNNs (Krizhevsky et al., 2012)"],
        default_parameters={"in_channels": 3, "out_channels": 32, "kernel_size": 3, "stride": 1, "padding": 1, "img_size": 32}
    ),

    "rnn_lstm": ArchitectureSpec(
        id="rnn_lstm",
        name="Recurrent Neural Network & Long Short-Term Memory",
        acronym="RNN/LSTM",
        category="Sequential",
        invention_year=1997,
        pioneers="Hochreiter & Schmidhuber (LSTM), Cho et al. (GRU)",
        problem_statement="Değişken uzunluklu dizilerde geçmiş bilgiyi adım adım saklamak ve kaybolan gradyan (vanishing gradient) sorununu aşmak.",
        core_idea="Her zaman adımında gizli durumu (hidden state) güncellemek ve LSTM'de üç kapı (Forget, Input, Output) ile hücre durumunda (cell state) bilginin kesintisiz akmasını sağlamak.",
        math_formulation="f_t = \\sigma(W_f [h_{t-1}, x_t] + b_f), \\quad c_t = f_t \\odot c_{t-1} + i_t \\odot \\tilde{c}_t, \\quad h_t = o_t \\odot \\tanh(c_t)",
        complexity_time="O(T \\cdot d^2) - Zaman adımı boyunca sıralı hesaplama",
        complexity_space="O(d^2) parametre; çıkarımda O(d) bellek (sabit gizli durum)",
        inductive_bias="Güçlü (Strong): Zamansal sıralama ve adım adım Markovian durum geçişi.",
        key_advantages=[
            "Çıkarımda sabit O(1) bellek: KV Cache gerektirmez, sadece mevcut hidden state saklanır",
            "Sonsuz uzunlukta diziler adım adım beslenebilir",
            "Düşük parametre sayısıyla hafif gömülü cihazlarda çalışabilir"
        ],
        limitations=[
            "Eğitim paralelleştirilemez: t adımını hesaplamak için t-1 adımının bitmesi zorunludur (O(T) sıralı gecikme)",
            "Çok uzun bağlamlarda (1000+ token) geçmiş ayrıntılar unutulur"
        ],
        dominant_use_cases=[
            "Zaman serisi tahmini ve sinyal işleme",
            "Ses tanıma ve gömülü konuşma modelleri",
            "Eski nesil makine çevirisi (Seq2Seq)"
        ],
        comparison_with_transformer="Transformer, RNN'in sıralı döngüsünü kaldırıp tüm diziyi aynı anda paralel işleyerek NLP devrimini başlatmıştır; ancak RNN çıkarımda KV cache gerektirmemesiyle daha hafif bir bellek ayak izine sahiptir.",
        pytorch_snippet="""import torch.nn as nn

class LSTMModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers=1):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers, batch_first=True)
    def forward(self, x):
        out, (h_n, c_n) = self.lstm(x)
        return out, h_n""",
        reference_papers=["Long Short-Term Memory (Hochreiter & Schmidhuber, 1997)"],
        default_parameters={"input_dim": 64, "hidden_dim": 128, "seq_len": 16, "num_layers": 1}
    ),

    "vit": ArchitectureSpec(
        id="vit",
        name="Vision Transformer",
        acronym="ViT",
        category="Computer Vision",
        invention_year=2020,
        pioneers="Dosovitskiy et al. (Google Research)",
        problem_statement="Görüntüleri konvolüsyon kullanmadan doğrudan saf Transformer bloklarıyla işleyebilmek.",
        core_idea="Görüntüyü 16x16 yamalara (patch) bölmek, her yamayı düzleştirip 1D görsel belirteçlere (visual tokens) yansıtmak ve aralarındaki küresel ilişkileri standart Multi-Head Self-Attention ile modellemek.",
        math_formulation="z_0 = [x_{class}; x_p^1 E; x_p^2 E; \\dots; x_p^N E] + E_{pos}, \\quad z_l = \\text{MSA}(\\text{LN}(z_{l-1})) + z_{l-1}",
        complexity_time="O(N^2 \\cdot d) burada N = (H/P) \\times (W/P)",
        complexity_space="O(N \\cdot d + d^2) bellek ve parametre",
        inductive_bias="Zayıf (Weak): Görüntünün 2D ızgara yapısını peşinen varsaymaz; pikseller arasındaki uzamsal ilişkileri veri üzerinden tamamen kendisi öğrenir.",
        key_advantages=[
            "Büyük veri kümelerinde (JFT-300M / ImageNet-21k) CNN'lerin başarım tavanını aşar",
            "Küresel bağlamı (tüm görüntü pikselleri arası ilişki) en ilk katmandan itibaren doğrudan yakalar",
            "Multimodal VLM (LLaVA, CLIP) mimarilerinin standart görsel kodlayıcısıdır"
        ],
        limitations=[
            "Küçük veri setlerinde konvolüsyonel önyargı olmadığı için aşırı öğrenmeye (overfitting) yatkındır",
            "Yüksek çözünürlüklerde karesel yama maliyeti (N^2) oluşur"
        ],
        dominant_use_cases=[
            "CLIP ve Görsel-Dil Modelleri (VLM Vision Encoder)",
            "Büyük ölçekli görüntü sınıflandırma ve temsil öğrenimi",
            "DINOv2 özyönetimli görsel özellik çıkarımı"
        ],
        comparison_with_transformer="Transformer mimarisinin NLP dışına taşan en başarılı uygulamasıdır. Doğal dil belirteçleri yerine 2D görüntü yamalarını dizi elemanı olarak kullanır.",
        pytorch_snippet="""import torch.nn as nn

class ViTPatchEmbed(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
    def forward(self, x):
        # x: [B, C, H, W] -> [B, embed_dim, N_h, N_w] -> [B, N, embed_dim]
        return self.proj(x).flatten(2).transpose(1, 2)""",
        reference_papers=["An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale (Dosovitskiy et al., 2020)"],
        default_parameters={"img_size": 224, "patch_size": 16, "in_channels": 3, "embed_dim": 384, "num_heads": 6}
    ),

    "vae": ArchitectureSpec(
        id="vae",
        name="Variational Autoencoder",
        acronym="VAE",
        category="Generative",
        invention_year=2013,
        pioneers="Kingma & Welling, Rezende et al.",
        problem_statement="Karmaşık yüksek boyutlu verilerin olasılık dağılımını sürekli ve anlamlı bir gizli uzayda (latent space) modelleyip yeni örnekler üretmek.",
        core_idea="Girdiyi doğrudan sabit bir noktaya değil, bir Gauss dağılımının parametrelerine (ortalama \\mu ve varyans \\sigma^2) eşlemek. Yeniden parametreleme hilesi (Reparameterization Trick) ile gradyan akışını sağlamak.",
        math_formulation="z = \\mu + \\sigma \\odot \\epsilon, \\quad \\epsilon \\sim \\mathcal{N}(0, I), \\quad \\mathcal{L}_{VAE} = \\mathbb{E}[\\log p_\\theta(x|z)] - D_{KL}(q_\\phi(z|x) \\parallel p(z))",
        complexity_time="O(d_{enc} + d_{dec}) ileri/geri hesaplama",
        complexity_space="O(d_{latent}) gizli vektör boyutu",
        inductive_bias="Orta (Medium): Gizli uzayın standart normal dağılım N(0, I) oluşturduğu varsayılır.",
        key_advantages=[
            "Pürüzsüz ve düzenli gizli uzay enterpolasyonu (latent interpolation)",
            "Girdi yeniden yapılandırması ile yeni veri üretimini birleştirir",
            "Stable Diffusion gibi modern difüzyon modellerinde görüntü sıkıştırma omurgasıdır"
        ],
        limitations=[
            "Piksel tabanlı L2/L1 kayıpları nedeniyle üretilen görüntüler GAN'lara göre daha bulanık olabilir",
            "Posterior çöküşü (posterior collapse) riski"
        ],
        dominant_use_cases=[
            "Latent Diffusion Modelleri (Stable Diffusion VAE)",
            "Anomali tespiti ve boyut indirgeme",
            "Moleküler ve kimyasal yapı üretimi"
        ],
        comparison_with_transformer="Transformer ayrık belirteçler (discrete tokens) üzerinde olasılık dağılımı modellerken, VAE sürekli latent manifoldlar üzerinde olasılık yoğunluğu öğrenir.",
        pytorch_snippet="""import torch
import torch.nn as nn

class VAE(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super().__init__()
        self.fc_mu = nn.Linear(input_dim, latent_dim)
        self.fc_var = nn.Linear(input_dim, latent_dim)
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std""",
        reference_papers=["Auto-Encoding Variational Bayes (Kingma & Welling, 2013)"],
        default_parameters={"input_dim": 784, "hidden_dim": 256, "latent_dim": 32}
    ),

    "gan": ArchitectureSpec(
        id="gan",
        name="Generative Adversarial Network",
        acronym="GAN",
        category="Generative",
        invention_year=2014,
        pioneers="Ian Goodfellow et al.",
        problem_statement="Açık bir olasılık dağılımı tanımlamadan, son derece keskin ve gerçekçi sentetik veriler üretebilmek.",
        core_idea="İki ağın sıfır toplamlı bir oyun (minimax game) oynaması: Üretici (Generator) sahte örnekler üretir, Ayrımcı (Discriminator) gerçek ile sahteyi ayırt etmeye çalışır.",
        math_formulation="\\min_G \\max_D V(D, G) = \\mathbb{E}_{x}[\\log D(x)] + \\mathbb{E}_{z}[\\log(1 - D(G(z)))]",
        complexity_time="Her adımda iki ayrı ağın (G ve D) sırayla eğitilmesi",
        complexity_space="O(params_G + params_D)",
        inductive_bias="Oyun teorik denge (Nash Dengesi).",
        key_advantages=[
            "Tek bir ileri geçişle son derece keskin ve fotogerçekçi görüntüler üretir (StyleGAN)",
            "Açık bir yoğunluk fonksiyonu veya adım adım çözünüm döngüsü gerektirmez (hızlı üretim)"
        ],
        limitations=[
            "Eğitim dengesizliği: Mod çöküşü (mode collapse) ve gradyan patlamaları çok yaygındır",
            "Eğitim objektifi açık bir kayıp metriği ile takip edilemez"
        ],
        dominant_use_cases=[
            "Yüksek kaliteli yüz ve portre üretimi (StyleGAN)",
            "Görüntüden-görüntüye çeviri (Pix2Pix, CycleGAN)",
            "Süper çözünürlük (ESRGAN)"
        ],
        comparison_with_transformer="Transformer otoregresif olarak adım adım token tahmin ederken, GAN tek geçişte tüm çıktıyı üretir; ancak dil modellerinde ayrık tokenlar nedeniyle gradyan akışı zor olduğundan GAN metin üretiminde popüler olamamıştır.",
        pytorch_snippet="""import torch.nn as nn

class Generator(nn.Module):
    def __init__(self, z_dim, img_dim):
        super().__init__()
        self.gen = nn.Sequential(
            nn.Linear(z_dim, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, img_dim),
            nn.Tanh()
        )
    def forward(self, z):
        return self.gen(z)""",
        reference_papers=["Generative Adversarial Networks (Goodfellow et al., 2014)"],
        default_parameters={"z_dim": 64, "hidden_dim": 256, "img_dim": 784}
    ),

    "diffusion": ArchitectureSpec(
        id="diffusion",
        name="Diffusion Probabilistic Models (DDPM)",
        acronym="Diffusion",
        category="Generative",
        invention_year=2020,
        pioneers="Sohl-Dickstein (2015), Ho, Jain, Abbeel (2020)",
        problem_statement="GAN'ların mod çöküşü yaşamadan ve VAE'lerin bulanıklığına düşmeden kararlı biçimde yüksek kaliteli üretim yapabilmesi.",
        core_idea="İleri süreçte veriye kademeli olarak Gauss gürültüsü eklemek (forward process), ardından bir sinir ağı (U-Net veya DiT) ile bu gürültüyü adım adım tersine temizleyerek (denoising) saf veriyi yeniden oluşturmak.",
        math_formulation="q(x_t|x_{t-1}) = \\mathcal{N}(x_t; \\sqrt{1-\\beta_t}x_{t-1}, \\beta_t I), \\quad \\mathcal{L} = \\mathbb{E}_{t, x_0, \\epsilon}[\\|\\epsilon - \\epsilon_\\theta(x_t, t)\\|^2]",
        complexity_time="O(T) ardışık temizleme adımı (örn: 20-50 adım sampling)",
        complexity_space="O(params_{UNet})",
        inductive_bias="Markovyen tersine işletilebilir dinamik süreç.",
        key_advantages=[
            "Eğitimi son derece kararlıdır; GAN'lardaki gibi mod çöküşü yaşanmaz",
            "Metin koşullandırması (Cross-Attention ile Text-to-Image) mükemmel ölçeklenir",
            "Modern üretken görsel yapay zekanın (Midjourney, DALL-E 3, Stable Diffusion, Sora) fiili standardıdır"
        ],
        limitations=[
            "Örnekleme hızı yavaştır: Tek bir görüntü üretmek için onlarca ileri geçiş (denoising step) gerekir (Distillation çözümleri geliştirilmektedir)"
        ],
        dominant_use_cases=[
            "Metinden görsel üretimi (Text-to-Image)",
            "Video üretimi (Sora, Stable Video)",
            "Ses ve müzik sentezi"
        ],
        comparison_with_transformer="Modern difüzyon sistemleri omurga olarak U-Net yerine Diffusion Transformer (DiT) kullanmaktadır; Transformer mimarisi gürültü tahmin edici motor olarak difüzyonun kalbinde yer alır.",
        pytorch_snippet="""import torch
import torch.nn as nn

class DiffusionNoiseScheduler:
    def __init__(self, num_timesteps=1000, beta_start=0.0001, beta_end=0.02):
        self.betas = torch.linspace(beta_start, beta_end, num_timesteps)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
    def add_noise(self, x_0, t, noise):
        sqrt_alpha_bar = torch.sqrt(self.alphas_cumprod[t])
        sqrt_one_minus_alpha_bar = torch.sqrt(1.0 - self.alphas_cumprod[t])
        return sqrt_alpha_bar * x_0 + sqrt_one_minus_alpha_bar * noise""",
        reference_papers=["Denoising Diffusion Probabilistic Models (Ho et al., 2020)"],
        default_parameters={"timesteps": 1000, "sample_steps": 25, "beta_start": 0.0001, "beta_end": 0.02}
    ),

    "gnn": ArchitectureSpec(
        id="gnn",
        name="Graph Neural Network (GCN / GAT / MPNN)",
        acronym="GNN",
        category="Advanced Modern",
        invention_year=2017,
        pioneers="Kipf & Welling (GCN), Veličković et al. (GAT), Gilmer et al. (MPNN)",
        problem_statement="Öklid dışı (non-Euclidean), düzensiz ve karmaşık ilişkisel çizge (graph) yapılarında düğüm ve kenar temsillerini öğrenmek.",
        core_idea="Mesaj İletimi (Message Passing): Her düğümün komşularından gelen mesajları toplayıp (aggregate) kendi durum vektörünü güncellemesi (update).",
        math_formulation="m_v^{(k+1)} = \\sum_{u \\in \\mathcal{N}(v)} M_k(h_u^{(k)}, h_v^{(k)}, e_{uv}), \\quad h_v^{(k+1)} = U_k(h_v^{(k)}, m_v^{(k+1)})",
        complexity_time="O(|V| \\cdot d + |E| \\cdot d) kenar ve düğüm sayısı ile orantılı",
        complexity_space="O(|V| \\cdot d + |E|) çizge depolama",
        inductive_bias="Güçlü (Strong): Permütasyon değişmezliği (Permutation Invariance) ve çizge bağlantı topolojisi.",
        key_advantages=[
            "Düzensiz, keyfi büyüklükte çizgeleri doğal biçimde işler",
            "Düğüm sırasından bağımsızdır (düğümlerin ID sırası değişse bile sonuç değişmez)",
            "Moleküler yapılar ve sosyal ağlar için rakipsizdir"
        ],
        limitations=[
            "Aşırı pürüzsüzleşme (Oversmoothing): Çok fazla katman eklendiğinde tüm düğüm temsilleri birbirine benzer hale gelir",
            "Büyük çizgelerde komşuluk patlaması (Neighbor explosion)"
        ],
        dominant_use_cases=[
            "Moleküler kimya ve ilaç keşfi (AlphaFold, Drug Discovery)",
            "Sosyal ağ ve öneri sistemleri (Pinterest PinSage)",
            "Dolandırıcılık tespiti ve bilgi grafikleri (Knowledge Graphs)"
        ],
        comparison_with_transformer="Transformer aslında tam bağlı (fully connected) bir çizge üzerinde çalışan bir Graph Attention Network (GAT) olarak yorumlanabilir; GNN bu bağlantıları bilinen kenarlarla sınırlandırarak verimlilik sağlar.",
        pytorch_snippet="""import torch
import torch.nn as nn

class GCNLayer(nn.Module):
    def __init__(self, in_feat, out_feat):
        super().__init__()
        self.linear = nn.Linear(in_feat, out_feat)
    def forward(self, x, adj_norm):
        # x: [num_nodes, in_feat], adj_norm: [num_nodes, num_nodes]
        # Mesaj iletimi: A_norm @ X @ W
        return torch.relu(self.linear(torch.matmul(adj_norm, x)))""",
        reference_papers=["Semi-Supervised Classification with Graph Convolutional Networks (Kipf & Welling, 2017)"],
        default_parameters={"num_nodes": 6, "node_features": 16, "out_features": 32}
    ),

    "moe": ArchitectureSpec(
        id="moe",
        name="Mixture of Experts (Sparsely-Gated MoE)",
        acronym="MoE",
        category="Advanced Modern",
        invention_year=2021,
        pioneers="Shazeer et al. (2017), Fedus et al. (Switch Transformer 2021), Mistral AI (Mixtral 8x7B)",
        problem_statement="Hesaplama maliyetini (FLOPs) artırmadan modelin toplam parametre kapasitesini devasa boyutlara ulaştırmak.",
        core_idea="Her token için tüm parametreleri çalıştırmak yerine, yönlendirici (Router / Gating network) ile her tokenı mevcut E adet uzmandan (Expert) sadece en uygun K tanesine (örn: Top-2) yönlendirmek.",
        math_formulation="y = \\sum_{i=1}^E G(x)_i \\cdot E_i(x), \\quad G(x) = \\text{TopK}\\left(\\text{Softmax}(W_g x + \\epsilon)\\right)",
        complexity_time="O(K \\cdot d_{ff}) aktif FLOPs (K << E, örn: 8 uzmandan 2'si çalışır)",
        complexity_space="O(E \\cdot d_{ff}) toplam VRAM bellek gereksinimi",
        inductive_bias="Koşullu hesaplama (Conditional computation) ve uzmanlaşma.",
        key_advantages=[
            "Aynı eğitim ve çıkarım FLOP bütçesinde yoğun (dense) modellerden çok daha üstün performans",
            "Token başına maliyet düşük kalırken bilgi kapasitesi 4x-10x artar",
            "Mixtral 8x7B, DBRX, DeepSeek-V2/V3 ve GPT-4 gibi modern amiral gemisi LLM'lerin ana mimarisidir"
        ],
        limitations=[
            "Tüm uzmanlar bellekte tutulmalıdır; VRAM ihtiyacı yüksektir",
            "Yönlendirici dengesizliği (Router load imbalance): Bazı uzmanlar aşırı yüklenirken bazıları atıl kalabilir"
        ],
        dominant_use_cases=[
            "Büyük Dil Modelleri (Mixtral 8x7B, DeepSeek-V3, GPT-4)",
            "Çok dilli ve çok görevli büyük temel modeller"
        ],
        comparison_with_transformer="Standart Transformer'daki yoğun FFN katmanını seyrek uzman havuzuyla değiştirerek hesaplama verimini katlar.",
        pytorch_snippet="""import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleMoE(nn.Module):
    def __init__(self, hidden_dim, ffn_dim, num_experts=8, top_k=2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = nn.Linear(hidden_dim, num_experts)
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden_dim, ffn_dim), nn.GELU(), nn.Linear(ffn_dim, hidden_dim))
            for _ in range(num_experts)
        ])
    def forward(self, x):
        logits = self.gate(x)
        weights, indices = torch.topk(F.softmax(logits, dim=-1), self.top_k)
        # Top-k ağırlıklı uzman çıktısı toplanır
        return weights, indices""",
        reference_papers=["Outrageously Large Neural Networks: The Sparsely-Gated MoE (Shazeer et al., 2017)", "Switch Transformers (Fedus et al., 2021)"],
        default_parameters={"num_experts": 8, "top_k": 2, "hidden_dim": 512, "ffn_dim": 2048}
    ),

    "ssm_mamba": ArchitectureSpec(
        id="ssm_mamba",
        name="State Space Model & Mamba",
        acronym="SSM/Mamba",
        category="Advanced Modern",
        invention_year=2023,
        pioneers="Albert Gu & Tri Dao (S4, Mamba)",
        problem_statement="Transformer mimarisindeki dizilim uzunluğuna bağlı karesel O(L^2) bellek ve hesaplama darboğazını kırmak.",
        core_idea="Sürekli durum uzayı diferansiyel denklemlerini ayrıklaştırarak (ZOH), eğitimde paralel 1D konvolüsyon gibi, çıkarımda ise sabit O(1) bellekli RNN gibi çalıştırmak. Seçici Durum Uzayı (Selective SSM) ile girdiye duyarlı parametreler (B, C, \\Delta) kullanmak.",
        math_formulation="h_t = \\bar{A} h_{t-1} + \\bar{B} x_t, \\quad y_t = C h_t, \\quad \\bar{A} = \\exp(\\Delta A), \\quad \\bar{B} = (\\Delta A)^{-1}(\\bar{A} - I) \\cdot \\Delta B",
        complexity_time="O(L) doğrusal zaman karmaşıklığı!",
        complexity_space="O(1) çıkarım durumu; KV Cache boyutu yoktur!",
        inductive_bias="Sürekli dinamik sistem teorisi ve seçici bilgi süzgeci.",
        key_advantages=[
            "Milyonlarca token uzunluğundaki bağlamlarda bile doğrusal O(L) hız",
            "Çıkarımda KV Cache gerektirmez; uzun sohbetlerde VRAM tüketimi artmaz",
            "Hardware-aware kernel optimizasyonu (SRAM taraması) ile GPU üzerinde son derece hızlı"
        ],
        limitations=[
            "Kopya-yapıştır ve tam bellekten çağırma (in-context associative recall) görevlerinde saf Attention kadar keskin olmayabilir",
            "Mevcut ekosistem ve kütüphane desteği Transformer kadar olgunlaşma aşamasındadır"
        ],
        dominant_use_cases=[
            "Ultra uzun bağlamlı dil modelleme (Mamba-2, Jamba)",
            "Genomik dizi modelleme (DNA/RNA analizi)",
            "Ses ve zaman serisi temel modelleri"
        ],
        comparison_with_transformer="Transformer'ın en güçlü modern alternatifidir. Karesel O(L^2) maliyeti doğrusal O(L)'ye indirir ve çıkarımda KV cache darboğazını tamamen ortadan kaldırır.",
        pytorch_snippet="""import torch
import torch.nn as nn

class MinimalSSM(nn.Module):
    def __init__(self, d_model, d_state=16):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        # A, B, C parametreleri
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype=torch.float32).repeat(d_model, 1)))
        self.D = nn.Parameter(torch.ones(d_model))
    def forward(self, x):
        # Seçici durum uzayı güncellemesi
        return x * self.D""",
        reference_papers=["Mamba: Linear-Time Sequence Modeling with Selective State Spaces (Gu & Dao, 2023)"],
        default_parameters={"d_model": 256, "d_state": 16, "seq_len": 64}
    )
}
