"""
Post-Training Lab - Pipeline Specifications & Architectural Tradeoffs (Bölüm 101)
Pedagogical catalog defining the complete transition from Base Model to Aligned Domain Model.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Any


@dataclass
class PostTrainingStageSpec:
    id: str
    name: str
    stage_order: int
    what_changes: str
    weight_impact: str
    dataset_type: str
    compute_intensity: str  # % of initial pretraining FLOPs
    primary_goal: str
    key_formula: str
    challenges: List[str] = field(default_factory=list)
    best_practices: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "stage_order": self.stage_order,
            "what_changes": self.what_changes,
            "weight_impact": self.weight_impact,
            "dataset_type": self.dataset_type,
            "compute_intensity": self.compute_intensity,
            "primary_goal": self.primary_goal,
            "key_formula": self.key_formula,
            "challenges": self.challenges,
            "best_practices": self.best_practices,
        }


POST_TRAINING_STAGES: Dict[str, PostTrainingStageSpec] = {
    "continued_pretraining": PostTrainingStageSpec(
        id="continued_pretraining",
        name="Continued / Domain-Adaptive Pretraining (DAPT)",
        stage_order=1,
        what_changes="Modelin genel dil ve dünya bilgisi üzerine tıp, hukuk, kod veya finans gibi özel alan terminolojisi ve dökümanları eklenir.",
        weight_impact="Tüm temel ağırlıklar (full weights W) güncellenir veya dondurulmuş omurgaya domain adapter eklenir. Embedding katmanı yeni token'lar için genişletilebilir.",
        dataset_type="Büyük ölçekli yapılandırılmamış domain metinleri (Unstructured raw domain text chunks, 1B - 50B token).",
        compute_intensity="Orta-Yüksek (İlk ön eğitimin %2-%10'u kadar FLOPs).",
        primary_goal="Yeni alan terminolojisini, formüllerini ve dil kalıplarını modelin parametrik belleğine kazımak.",
        key_formula="\\mathcal{L}_{CPT}(\\theta) = - \\sum_{t=1}^T \\log P_\\theta(w_t \\mid w_{<t}) \\quad (\\text{Replay Mixture: } 0.85 \\mathcal{D}_{domain} + 0.15 \\mathcal{D}_{general})",
        challenges=[
            "Catastrophic Forgetting (genel mantık ve sağduyu yeteneklerinin silinmesi)",
            "Aşırı yüksek öğrenme oranıyla representational collapse",
            "Domain overfitting ve tekrarlayan metin halüsinasyonları",
        ],
        best_practices=[
            "Ön eğitim tepe LR'sinin %10-%20'si kadar düşük bir LR ile cosine decay kullanın",
            "Catastrophic forgetting'i önlemek için %10-%20 oranında genel ön-eğitim verisi (replay buffer) karıştırın",
            "Varsa domain için yeni subword token'lar ekleyip embedding matrisini akıllıca ilklendirin",
        ],
    ),
    "instruction_sft": PostTrainingStageSpec(
        id="instruction_sft",
        name="Supervised Fine-Tuning (SFT) & Instruction Tuning",
        stage_order=2,
        what_changes="Model sadece bir sonraki kelimeyi tahmin eden raw metin tamamlayıcıdan (base completion) soru-cevap yapabilen çok turlu bir diyaloğa (assistant) dönüştürülür.",
        weight_impact="Tüm model ağırlıkları veya LoRA/QLoRA gibi düşük rank adapter ağırlıkları (\\Delta W = \\frac{\\alpha}{r}BA). Prompt token'ları maskelenir, sadece assistant token'larında gradyan hesaplanır.",
        dataset_type="Yapılandırılmış Chat/Instruction-Response çiftleri (ChatML / Llama-3 formatında System, User, Assistant diyalogları). Tipik olarak 10K - 100K yüksek kaliteli örnek.",
        compute_intensity="Düşük (İlk ön eğitimin %0.1-%1'i).",
        primary_goal="Kullanıcı talimatlarına itaat etme, Chat formatını takip etme ve sistem rolünü benimseme.",
        key_formula="\\mathcal{L}_{SFT}(\\theta) = - \\sum_{t \\in \\text{Assistant}} \\log P_\\theta(y_t \\mid x, y_{<t}) \\quad (\\text{Loss Masking: } \\text{Prompt Labels} = -100)",
        challenges=[
            "Data Quality > Data Quantity: Düşük kaliteli veya yapay 'slop' verilerle eğitilirse model yüzeysel ezber yapar",
            "Format Spurious Correlation (model içeriğe değil sadece tag'lere odaklanabilir)",
            "System prompt sızıntısı ve guardrail ihlalleri",
        ],
        best_practices=[
            "Prompt/User token'larında kesinlikle Loss Masking (CrossEntropy ignore_index=-100) uygulayın",
            "Düşük öğrenme oranı (1e-5 - 5e-5) ve 1-3 epoch ile eğitin (overfitting çok hızlı gerçekleşir)",
            "Çok dilli ve çok turlu (multi-turn) yüksek kaliteli kürasyon yapın",
        ],
    ),
    "preference_dpo": PostTrainingStageSpec(
        id="preference_dpo",
        name="Direct Preference Optimization (DPO / RLHF)",
        stage_order=3,
        what_changes="Model insan veya AI geri bildirimine göre güvenli, doğru, özlü ve etik yanıtlara yönlendirilir; zararlı veya lafı uzatan yanıtlardan uzaklaştırılır.",
        weight_impact="Politika modelinin (\\pi_\\theta) ağırlıkları güncellenirken, dondurulmuş referans model (\\pi_{ref}) ile arasındaki KL ıraksaması ceza terimiyle kontrol altında tutulur.",
        dataset_type="Karşılaştırmalı tercih veri setleri: (Prompt x, Seçilen/Kazanan Cevap y_w, Reddedilen/Kaybeden Cevap y_l).",
        compute_intensity="Düşük-Orta (Ön eğitimin %0.1-%0.5'i, ayrı bir Reward Model veya PPO critic gerektirmez).",
        primary_goal="Helpfulness, Harmlessness ve Honesty (3H) hizalamasını sağlamak; halüsinasyon ve zararlı içerik üretimini cezalandırmak.",
        key_formula="\\mathcal{L}_{DPO}(\\theta; \\pi_{ref}) = - \\mathbb{E}_{(x, y_w, y_l)} \\left[ \\log \\sigma \\left( \\beta \\log \\frac{\\pi_\\theta(y_w \\mid x)}{\\pi_{ref}(y_w \\mid x)} - \\beta \\log \\frac{\\pi_\\theta(y_l \\mid x)}{\\pi_{ref}(y_l \\mid x)} \\right) \\right]",
        challenges=[
            "Reward Hacking ve Verbosity Bias (modelin sadece uzun yanıtları 'daha iyi' sanarak gevezelik etmesi)",
            "\\beta hiperparametresi çok yüksekse model donar, çok düşükse referanstan kopup saçmalar",
            "Chosen ve Rejected yanıtların aşırı benzer veya aşırı tutarsız olması",
        ],
        best_practices=[
            "\\beta değerini 0.05 ile 0.20 arasında dikkatle sweep edin",
            "Length normalization veya uzunluk dengelenmiş (length-controlled) DPO kayıp fonksiyonu kullanın",
            "Referans model olarak mutlaka SFT aşamasından çıkan dondurulmuş checkpoint'i kullanın",
        ],
    ),
    "model_compression": PostTrainingStageSpec(
        id="model_compression",
        name="Model Compression (Distillation, Pruning & Quantization)",
        stage_order=4,
        what_changes="Model ağırlıklarının bit hassasiyeti (FP16 -> INT8/INT4), gereksiz parametrelerin sıfırlanması (pruning) veya büyük öğretmenden küçük öğrenciye bilgi aktarımı (distillation).",
        weight_impact="Distillation'da öğrenci model eğitilir; Pruning'de ağırlık matrisleri seyreltilir (%30-%70 sparsity); Quantization'da float32/float16 ağırlıklar ölçek ve sıfır noktası faktörleriyle int8/int4'e dönüştürülür.",
        dataset_type="Küçük temsil edici kalibrasyon veri seti (Calibration set: 128-512 örnek) veya distillation için unlabeled transfer kümesi.",
        compute_intensity="Çok Düşük (PTQ için dakikalar, QAT veya Distillation için ön eğitimin %0.05-%1'i).",
        primary_goal="Çıkarım (inference) maliyetini, VRAM gereksinimini ve gecikmeyi 2x-4x azaltırken doğruluk kaybını <%1 seviyesinde tutmak.",
        key_formula="\\mathcal{L}_{KD} = (1-\\alpha)\\mathcal{L}_{CE} + \\alpha T^2 \\mathcal{L}_{KL}\\left(\\sigma\\left(\\frac{z_T}{T}\\right), \\sigma\\left(\\frac{z_S}{T}\\right)\\right); \\quad q = \\text{clamp}\\left(\\text{round}\\left(\\frac{x}{S}\\right) + Z, 0, 2^b - 1\\right)",
        challenges=[
            "Outlier feature activation'ları yüzünden INT4 kuantizasyonda perplexity patlaması",
            "Unstructured pruning'in özel sparse donanım hızlandırıcıları olmadan gerçek hızlanma sağlamaması",
            "Öğretmen-öğrenci kapasite uçurumu yüzünden distillation'ın başarısız olması",
        ],
        best_practices=[
            "Ağırlıklar için NF4 / AWQ / GPTQ gibi outlier-korumalı blok bazlı kuantizasyon tercih edin",
            "Pruning yerine önce 4-bit/8-bit kuantizasyon ve KV Cache kuantizasyonunu devreye alın",
            "Distillation'da sıcaklık parametresini T \\in [2.0, 5.0] aralığında ayarlayarak karanlık bilgiyi (dark knowledge) açığa çıkarın",
        ],
    ),
}


@dataclass
class ArchitectureDeploymentModel:
    type_name: str
    description: str
    memory_footprint: str
    inference_latency: str
    serving_flexibility: str
    training_cost: str
    tradeoffs: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type_name": self.type_name,
            "description": self.description,
            "memory_footprint": self.memory_footprint,
            "inference_latency": self.inference_latency,
            "serving_flexibility": self.serving_flexibility,
            "training_cost": self.training_cost,
            "tradeoffs": self.tradeoffs,
        }


DEPLOYMENT_MODELS: Dict[str, ArchitectureDeploymentModel] = {
    "base_model": ArchitectureDeploymentModel(
        type_name="Base (Foundational) Model",
        description="Ön eğitimden taze çıkmış ham parametrik model. Metin tamamlama yapar, talimat veya diyalog kurallarına doğrudan uymaz.",
        memory_footprint="Yüksek (Tam model parametreleri, örn. 7B model için 14 GB FP16).",
        inference_latency="Temel referans gecikme (1.0x).",
        serving_flexibility="Düşük: Her yeni alan için modelin tamamını yeniden saklamak ve sunmak gerekir.",
        training_cost="Muazzam (Trilyonlarca token, milyonlarca GPU-saat).",
        tradeoffs=[
            "Soru sorulduğunda soruyu cevaplamak yerine yeni sorular uydurabilir.",
            "Güvenlik filtreleri ve alignment içermez.",
            "Tüm sonraki adımların değişmez ham maddesidir.",
        ],
    ),
    "adapter_model": ArchitectureDeploymentModel(
        type_name="Adapter (LoRA / QLoRA) Model",
        description="Dondurulmuş Base model üzerine eklenen dinamik düşük-rank (low-rank) ek ağırlık katmanları.",
        memory_footprint="Çok Düşük ek alan (Orijinal modelin %0.1-%1'i kadar ek ağırlık, örn. 7B model için sadece 20-50 MB).",
        inference_latency="Ek matris çarpımı sebebiyle hafif ek gecikme (~1.02x - 1.05x), ancak multi-tenant dinamik adapter swapping sağlar.",
        serving_flexibility="En Yüksek: Tek bir GPU'da aynı Base model paylaşılarak 100 farklı müşteriye/alana anında dinamik adapter takılabilir.",
        training_cost="Çok Düşük: Yalnızca küçük rank matrisleri eğitildiği için tek tüketici GPU'sunda çalışır.",
        tradeoffs=[
            "Dinamik servis esnekliği mükemmeldir.",
            "Adapter boyutu küçük olduğundan muazzam yeni dünya bilgisi depolamakta sınırlıdır.",
            "Çıkarımda dinamik çağrıldığında batch birleştirme (multi-adapter batching) ek yazılım katmanı (S-LoRA/Punica) gerektirir.",
        ],
    ),
    "merged_model": ArchitectureDeploymentModel(
        type_name="Merged (Folded) Model",
        description="Adapter ağırlıklarının (\\Delta W = \\frac{\\alpha}{r}BA) kalıcı olarak Base model ağırlıklarına matematiksel olarak eklenip birleştirildiği tek parça model (W_{merged} = W_{base} + \\Delta W).",
        memory_footprint="Base model ile birebir aynı (Hiçbir ek bellek harcamaz).",
        inference_latency="En Hızlı (1.0x - Sıfır ek overhead, standart forward pass).",
        serving_flexibility="Orta-Düşük: Her birleştirilmiş model diskte tam 14 GB yer kaplar; farklı görevler için ayrı ayrı yüklenmelidir.",
        training_cost="Sıfır ek eğitim maliyeti (Sadece tek seferlik offline tensör toplama işlemi).",
        tradeoffs=[
            "Çıkarımda hiçbir latency cezası yoktur, doğrudan saf kernel çalışır.",
            "Geriye dönülemez: Orijinal base model ile adapter'ın ayrıştırılması kayıplı olabilir.",
            "Çok sayıda adaptasyon varsa disk ve VRAM şişmesine neden olur.",
        ],
    ),
}
