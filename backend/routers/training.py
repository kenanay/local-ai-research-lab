"""Training, Evaluation, Fine-Tuning (LoRA/QLoRA/SFT), and Post-Training endpoints."""

import logging
import os
from typing import Any, Dict, List, Optional

import torch
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.core.jobs import job_manager
from backend.core.state import app_state
from src.evaluation import (
    ModelComparator,
    ModelEvaluator,
    exact_match_score,
    f1_token_score,
    perplexity_score,
    semantic_similarity_overlap,
    top_k_accuracy,
)
from src.finetuning import (
    LoRAConfig,
    LoRALinear,
    QLoRASimulator,
    SFTDatasetBuilder,
    SFTTrainerSimulation,
    extract_lora_weights,
    inject_lora_into_model,
    merge_all_lora,
    unmerge_all_lora,
)
from src.model.mini_gpt import MiniGPT, MiniGPTConfig
from src.post_training import (
    CHAT_TEMPLATES,
    DEPLOYMENT_MODELS,
    DOMAIN_PRESETS,
    POST_TRAINING_STAGES,
    PREFERENCE_DATASET_SAMPLE,
    ChatTurn,
    ContinuedPretrainingEngine,
    DirectPreferenceOptimizationLab,
    DomainConfig,
    InstructionSFTLab,
    ModelCompressionLab,
    PreferenceExample,
)
from src.training import (
    SGD,
    Adam,
    AdamW,
    CheckpointManager,
    ConstantLR,
    CosineAnnealingLR,
    LinearLR,
    StepLR,
    Trainer,
    TrainingConfig,
    WarmupCosineAnnealingLR,
    clip_grad_norm_,
    simulate_all_schedules,
    simulate_optimizer_2d,
)

logger = logging.getLogger(__name__)
router = APIRouter(tags=["training"])

# ============================================================================
# FAZ 8: TRAINING LAB & OPTIMIZER ENGINE ENDPOINTS
# ============================================================================



class TrainingSimulationRequest(BaseModel):
    run_name: str = Field(default="RUN-0042", min_length=2)
    total_steps: int = Field(default=50, ge=5, le=500)
    batch_size: int = Field(default=8, ge=1, le=128)
    learning_rate: float = Field(default=0.0005, ge=1e-6, le=1.0)
    optimizer_type: str = Field(default="adamw")  # 'adamw', 'adam', 'sgd', 'momentum'
    weight_decay: float = Field(default=0.01, ge=0.0, le=1.0)
    clip_grad_norm: float = Field(default=1.0, ge=0.0, le=100.0)
    scheduler_type: str = Field(default="warmup_cosine")  # 'constant', 'linear', 'cosine', 'warmup_cosine', 'step'
    warmup_steps: int = Field(default=15, ge=1, le=200)
    checkpoint_every: int = Field(default=20, ge=5, le=500)
    seed: int = Field(default=42)


@router.post("/api/v1/training/run-simulation")
def run_training_simulation(req: TrainingSimulationRequest) -> Dict[str, Any]:
    """
    Mini-GPT ve dil modelleri için tam teşekküllü eğitim döngüsü simülasyonu.
    Kayıp eğrileri, gradyan normları ve gerçekçi donanım telemetrisi (GPU, VRAM, CPU, RAM) üretir.
    """
    config = TrainingConfig(
        run_name=req.run_name,
        total_steps=req.total_steps,
        batch_size=req.batch_size,
        learning_rate=req.learning_rate,
        optimizer_type=req.optimizer_type,
        weight_decay=req.weight_decay,
        clip_grad_norm=req.clip_grad_norm,
        scheduler_type=req.scheduler_type,
        warmup_steps=req.warmup_steps,
        checkpoint_every=req.checkpoint_every,
        seed=req.seed
    )
    trainer = Trainer(config=config, checkpoint_manager=app_state.checkpoint_manager)
    return trainer.simulate_training_run()


class OptimizerCompareRequest(BaseModel):
    surface_name: str = Field(default="quadratic")  # 'quadratic', 'rosenbrock', 'saddle'
    num_steps: int = Field(default=35, ge=5, le=100)
    start_x: float = Field(default=2.0)
    start_y: float = Field(default=2.0)
    learning_rate: float = Field(default=0.05, ge=0.001, le=1.0)


@router.post("/api/v1/training/optimizer-compare")
def compare_optimizers(req: OptimizerCompareRequest) -> Dict[str, Any]:
    """
    2D kayıp yüzeyinde (Loss Surface) SGD, Momentum, Adam ve AdamW algoritmalarını
    aynı başlangıç noktasından itibaren adım adım yarıştırır ve yakınsama yollarını döndürür.
    """
    return simulate_optimizer_2d(
        surface_name=req.surface_name,
        num_steps=req.num_steps,
        start_pos=(req.start_x, req.start_y),
        learning_rate=req.learning_rate
    )


class SchedulerCurvesRequest(BaseModel):
    total_steps: int = Field(default=100, ge=10, le=1000)
    base_lr: float = Field(default=0.001, ge=1e-6, le=1.0)
    min_lr: float = Field(default=1e-5, ge=0.0, le=1.0)
    warmup_steps: int = Field(default=20, ge=1, le=500)
    step_size: int = Field(default=25, ge=1, le=500)
    gamma: float = Field(default=0.5, ge=0.01, le=0.99)


@router.post("/api/v1/training/scheduler-curves")
def get_scheduler_curves(req: SchedulerCurvesRequest) -> Dict[str, Any]:
    """
    Farklı öğrenme oranı çizelgeleyicileri (Constant, Linear, Cosine, Warmup-Cosine, Step)
    için adım bazlı öğrenme oranı eğrilerini karşılaştırmalı olarak hesaplar.
    """
    return simulate_all_schedules(
        total_steps=req.total_steps,
        base_lr=req.base_lr,
        min_lr=req.min_lr,
        warmup_steps=req.warmup_steps,
        step_size=req.step_size,
        gamma=req.gamma
    )


class BackpropStepRequest(BaseModel):
    weight_val: float = Field(default=0.23541)
    gradient_val: float = Field(default=-0.00831)
    learning_rate: float = Field(default=0.001, ge=1e-6, le=1.0)


@router.post("/api/v1/training/backprop-step")
def compute_backprop_microstep(req: BackpropStepRequest) -> Dict[str, Any]:
    """
    Bölüm 26: Tek bir ağırlık için analitik ve sayısal türev (finite difference)
    doğrulaması ile new_weight = weight - lr * grad adımını hesaplar.
    """
    trainer = Trainer()
    return trainer.compute_backprop_step(
        weight_val=req.weight_val,
        gradient_val=req.gradient_val,
        learning_rate=req.learning_rate
    )


@router.get("/api/v1/training/checkpoints")
def list_training_checkpoints(run_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """Kayıtlı tüm checkpoint'leri veya belirli bir run_id'ye ait olanları döndürür."""
    return app_state.checkpoint_manager.list_checkpoints(run_id=run_id)


class ResumeCheckpointRequest(BaseModel):
    checkpoint_dir: str


@router.post("/api/v1/training/checkpoints/resume")
def resume_checkpoint(req: ResumeCheckpointRequest) -> Dict[str, Any]:
    """Seçilen checkpoint'i diskten yükler ve devam etmeye hazır durumu döndürür."""
    try:
        data = app_state.checkpoint_manager.load_checkpoint(req.checkpoint_dir)
        weight_summary = {k: list(v.shape) for k, v in data["weights"].items()}
        return {
            "status": "success",
            "checkpoint_dir": req.checkpoint_dir,
            "metadata": data["metadata"],
            "restored_weights": weight_summary,
            "message": f"Checkpoint {data['metadata'].get('step', 0)}. adımdan başarıyla yüklendi."
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# ============================================================================
# FAZ 9: EVALUATION LAB & MODEL COMPARISON ENDPOINTS (BÖLÜM 31 & 32)
# ============================================================================



@router.get("/api/v1/evaluation/datasets")
def list_evaluation_datasets() -> List[Dict[str, Any]]:
    """Kayıtlı tüm değerlendirme benchmark veri setlerini ve örnek sayılarını listeler."""
    return app_state.evaluator.list_datasets()


class RunEvaluationRequest(BaseModel):
    dataset_name: str = Field(default="qa")
    use_real_model: bool = Field(default=False)
    model_name: str = Field(default="MiniGPT-20M")


@router.post("/api/v1/evaluation/run")
def run_dataset_evaluation(req: RunEvaluationRequest) -> Dict[str, Any]:
    """
    Seçilen benchmark veri setinde (QA, LM, Document, Table, Domain)
    Exact Match, F1-Score, ROUGE-1/2, Jaccard ve Perplexity metriklerini hesaplar.
    """
    model_instance = app_state.default_mini_gpt if req.use_real_model else None
    return app_state.evaluator.evaluate_dataset(
        dataset_name=req.dataset_name,
        model=model_instance,
        model_name=req.model_name
    )


class CustomEvalRequest(BaseModel):
    prediction: str = Field(default="Transformer modelleri self-attention kullanır.", min_length=1)
    target: str = Field(default="Transformer modelleri self-attention mekanizması kullanır.", min_length=1)


@router.post("/api/v1/evaluation/custom")
def evaluate_custom_text(req: CustomEvalRequest) -> Dict[str, Any]:
    """
    Kullanıcının girdiği tahmin ve referans hedef metin için anlık Exact Match,
    Precision, Recall, F1, ROUGE-1, ROUGE-2, Jaccard ve token-diff analizini döndürür.
    """
    return app_state.evaluator.evaluate_custom_text(
        prediction=req.prediction,
        target=req.target
    )


class ModelCompareRequest(BaseModel):
    custom_tiers: Optional[List[Dict[str, Any]]] = None


@router.post("/api/v1/evaluation/model-compare")
def compare_models_benchmark(req: ModelCompareRequest) -> Dict[str, Any]:
    """
    Bölüm 32: Farklı büyüklükteki modelleri (MiniGPT-20M, 50M, 100M) aynı benchmark üzerinde
    karşılaştırır. Val Loss, Hız, VRAM ve Pareto verimlilik analizini üretir.
    """
    return app_state.comparator.compare_models(custom_tiers=req.custom_tiers)



# ============================================================================
# Faz 11: Fine-Tuning Lab & Model Adaptation (LoRA, QLoRA, SFT)
# ============================================================================

class LoRAApplyRequest(BaseModel):
    rank: int = Field(default=8, ge=1, le=64)
    alpha: float = Field(default=16.0, ge=1.0, le=128.0)
    dropout: float = Field(default=0.05, ge=0.0, le=0.5)
    target_modules: List[str] = Field(default=["q_proj", "v_proj"])
    in_features: int = Field(default=768, ge=64, le=4096)
    out_features: int = Field(default=768, ge=64, le=4096)


class SFTTrainRequest(BaseModel):
    epochs: int = Field(default=3, ge=1, le=10)
    steps_per_epoch: int = Field(default=15, ge=5, le=50)
    learning_rate: float = Field(default=2e-4, ge=1e-6, le=1e-2)
    lora_rank: int = Field(default=8, ge=1, le=64)


class LoRAMergeRequest(BaseModel):
    action: str = Field(default="merge")  # "merge" or "unmerge"
    rank: int = Field(default=8, ge=1, le=64)
    alpha: float = Field(default=16.0, ge=1.0, le=128.0)


class QLoRACompareRequest(BaseModel):
    model_name: Optional[str] = None
    params_count: Optional[int] = None
    lora_rank: int = Field(default=16, ge=1, le=64)


# Aktif LoRA Linear katmanı app_state üzerinde tutulur.


@router.get("/api/v1/finetuning/configs")
def get_finetuning_configs() -> Dict[str, Any]:
    """
    Bölüm 37 & 38: Fine-Tuning & Model Adaptasyonu Temel Parametreleri ve Konfigürasyonları
    """
    return {
        "lora_presets": [
            {"name": "Lightweight (r=4, alpha=8)", "rank": 4, "alpha": 8.0, "use_case": "Küçük veri setleri, hızlı stil/ton aktarımı"},
            {"name": "Standard (r=8, alpha=16)", "rank": 8, "alpha": 16.0, "use_case": "Genel talimat takip (instruction following) ve SFT standardı"},
            {"name": "Deep Domain (r=16, alpha=32)", "rank": 16, "alpha": 32.0, "use_case": "Tıp/Hukuk/Kodlama gibi yoğun alan bilgisi adaptasyonu"},
            {"name": "Complex Reasoning (r=32, alpha=64)", "rank": 32, "alpha": 64.0, "use_case": "Matematiksel akıl yürütme ve çok adımlı problem çözme"}
        ],
        "default_target_modules": [
            {"module": "q_proj", "name": "Query Projection", "description": "Dikkat sorgu matrisi - sorgu odağını adapte eder"},
            {"module": "v_proj", "name": "Value Projection", "description": "Dikkat değer matrisi - içerik semantiğini adapte eder"},
            {"module": "k_proj", "name": "Key Projection", "description": "Anahtar matrisi"},
            {"module": "o_proj", "name": "Output Projection", "description": "Dikkat çıktısı projeksiyonu"}
        ],
        "formulas": {
            "forward": "W' = W_0 + (alpha / r) * (B @ A)",
            "initialization": "A ~ N(0, 1/r), B = 0 -> Delta W_0 = 0",
            "merge_zero_latency": "W_merged = W_0 + (alpha / r) * (B @ A)",
            "prompt_loss_masking": "Loss = CrossEntropy(pred_tokens[assistant], target_tokens[assistant]) with labels[system|user] = -100"
        },
        "qlora_nf4_summary": {
            "nf4_quantiles": QLoRASimulator.NF4_QUANTILES,
            "bits_per_weight": 4,
            "double_quantization": "Blok ölçekleme katsayılarını (FP32 -> FP8) sıkıştırarak parametre başına 0.37 bit ek tasarruf sağlar."
        }
    }


@router.post("/api/v1/finetuning/apply-lora")
def apply_lora_configuration(req: LoRAApplyRequest) -> Dict[str, Any]:
    """
    Bölüm 37: LoRA parametre adaptasyonunu ve dondurulmuş ağırlık matrisi üzerinde Delta W hesabını simüle eder.
    """
    import torch
    import torch.nn as nn

    base_layer = nn.Linear(req.in_features, req.out_features, bias=True)
    lora_linear = LoRALinear(base_layer, r=req.rank, lora_alpha=req.alpha, lora_dropout=req.dropout)
    app_state.set_lora_linear(lora_linear)

    base_params = req.in_features * req.out_features + req.out_features
    lora_params = (req.in_features * req.rank) + (req.rank * req.out_features)
    param_reduction = round((1.0 - (lora_params / base_params)) * 100, 2)

    return {
        "config": {
            "rank": req.rank,
            "alpha": req.alpha,
            "scaling": round(req.alpha / req.rank, 4),
            "dropout": req.dropout,
            "target_modules": req.target_modules,
            "in_features": req.in_features,
            "out_features": req.out_features,
        },
        "parameter_analysis": {
            "base_frozen_parameters": base_params,
            "lora_trainable_parameters": lora_params,
            "total_parameters": base_params + lora_params,
            "trainable_percentage": round((lora_params / (base_params + lora_params)) * 100, 3),
            "parameter_reduction_percentage": param_reduction,
        },
        "adapter_tensors": {
            "matrix_A_shape": [req.rank, req.in_features],
            "matrix_B_shape": [req.out_features, req.rank],
            "delta_w_initial_norm": 0.0,
            "is_merged": lora_linear.merged
        },
        "pedagogy": {
            "what_done": f"Orijinal {req.in_features}x{req.out_features} matrisi donduruldu, r={req.rank} düşük dereceli A ve B matrisleri eklendi.",
            "why_done": (
                f"Full Fine-Tuning yerine LoRA kullanarak eğitilebilir parametre sayısı %{param_reduction} oranında düşürüldü. "
                "AdamW optimizer durumlarının (first & second moments) oluşturduğu devasa VRAM yükü engellendi."
            ),
            "hardware_gain": f"Parametre başına 16 baytlık optimizer belleği yalnızca LoRA parametreleri ({lora_params:,} adet) için ayrılır."
        }
    }


@router.post("/api/v1/finetuning/train-step")
def simulate_sft_train_run(req: SFTTrainRequest) -> Dict[str, Any]:
    """
    Bölüm 38: SFT & LoRA eğitim yakınsama eğrisini, iteratif kayıp düşüşünü ve çıktı adaptasyonunu simüle eder.
    """
    training_data = SFTTrainerSimulation.simulate_training_run(
        epochs=req.epochs,
        steps_per_epoch=req.steps_per_epoch,
        learning_rate=req.learning_rate,
        lora_rank=req.lora_rank
    )
    return {
        "status": "completed",
        "training_data": training_data,
        "pedagogy": {
            "what_done": f"LoRA rank={req.lora_rank} ile {req.epochs} epoch ({training_data['total_steps']} adım) SFT simülasyonu yapıldı.",
            "loss_reduction": f"Eğitim kaybı {training_data['initial_loss']} -> {training_data['final_loss']} seviyesine geriledi (%{training_data['loss_reduction_pct']} düşüş).",
            "why_done": "Prompt loss maskelemesi sayesinde model kullanıcının sorusunu ezberlemeye çalışmadan yalnızca asistan yanıtının semantiğine odaklandı."
        }
    }


@router.post("/api/v1/finetuning/merge")
def toggle_lora_merge(req: LoRAMergeRequest) -> Dict[str, Any]:
    """
    Bölüm 37: Zero-Latency Inference için LoRA ağırlıklarının ana ağırlık matrisi ile kalıcı birleştirilmesi (Merge / Unmerge).
    """
    import torch
    import torch.nn as nn

    lora_layer = app_state.get_lora_linear()
    if lora_layer is None:
        base_layer = nn.Linear(512, 512, bias=True)
        lora_layer = LoRALinear(base_layer, r=req.rank, lora_alpha=req.alpha)
        app_state.set_lora_linear(lora_layer)

    # Simüle edilmiş adaptasyon ağırlığı ekle (sıfırdan farklı olsun)
    if not lora_layer.merged and req.action == "merge":
        lora_layer.lora_B.data.normal_(0, 0.02)
        lora_layer.merge()
        is_merged = True
        msg = "LoRA adaptör ağırlıkları ana ağırlık matrisi (W_0) içine katlandı (W_merged = W_0 + (alpha/r)*BA). Çıkarım sırasında sıfır ek gecikme!"
    elif lora_layer.merged and req.action == "unmerge":
        lora_layer.unmerge()
        is_merged = False
        msg = "LoRA adaptör ağırlıkları ana matristen çıkarıldı (W_0 = W_merged - (alpha/r)*BA). Orijinal dondurulmuş baz model restore edildi."
    else:
        is_merged = lora_layer.merged
        msg = f"Mevcut durum zaten {('birleştirilmiş' if is_merged else 'ayrık')} haldedir."

    return {
        "status": "success",
        "action": req.action,
        "is_merged": is_merged,
        "zero_latency_guarantee": True,
        "details": msg,
        "sample_weight_slice": [round(float(x), 4) for x in lora_layer.base_layer.weight[0][:5].tolist()],
        "pedagogy": {
            "what_done": "Matematiksel olarak W' = W_0 + Delta W matris toplamı gerçekleştirildi.",
            "why_done": (
                "Üretim ortamında ayrı adapter matris çarpımı (A ve B) inference gecikmesini artırır. "
                "Ağırlıklar bir kez ana matrise katlandığında (merged) model standart bir saf model gibi çalışır; "
                "ekstra latency maliyeti kesinlikle 0 ms olur!"
            )
        }
    }


@router.post("/api/v1/finetuning/qlora-compare")
def compare_qlora_vram(req: QLoRACompareRequest) -> Dict[str, Any]:
    """
    Bölüm 37: 4-bit NormalFloat (NF4) ve Double Quantization ile VRAM gereksinimlerini karşılaştırır.
    """
    benchmark_table = QLoRASimulator.get_scaling_benchmark_table()

    custom_calc = None
    if req.params_count:
        param_m = float(req.params_count) / 1e6 if req.params_count > 10000 else float(req.params_count)
        custom_calc = QLoRASimulator.calculate_vram_footprint(
            param_count_m=param_m,
            lora_rank=req.lora_rank
        )
        if req.model_name:
            custom_calc["custom_model_name"] = req.model_name

    return {
        "benchmark_table": benchmark_table,
        "custom_calc": custom_calc,
        "mac_unified_memory_note": (
            "Apple Silicon Mac (M1/M2/M3/M4) cihazlarda 16 GB Birleşik Bellek (Unified Memory) "
            "QLoRA 4-bit ile 8B parametreli modellerin doğrudan eğitilmesini uygulanabilir kılar."
        )
    }


@router.get("/api/v1/finetuning/sft-samples")
def get_sft_samples() -> Dict[str, Any]:
    """
    Bölüm 38: ChatML formatlı SFT veri seti örneklerini ve prompt token loss maskeleme istatistiklerini getirir.
    """
    filepath = os.path.join(os.path.dirname(__file__), "..", "..", "datasets", "sft", "messages.jsonl")
    filepath = os.path.normpath(filepath)

    if not os.path.exists(filepath):
        filepath = "datasets/sft/messages.jsonl"

    items = SFTDatasetBuilder.load_dataset(filepath)
    return {
        "count": len(items),
        "samples": [
            {
                "id": it.id,
                "formatted_prompt": it.formatted_prompt,
                "assistant_target": it.assistant_target,
                "prompt_tokens_count": it.prompt_tokens_count,
                "target_tokens_count": it.target_tokens_count,
                "total_tokens": it.prompt_tokens_count + it.target_tokens_count,
                "mask_ratio_pct": it.mask_stats.get("mask_ratio_pct", 0),
                "masked_prompt_loss_label": -100,
                "loss_mask_description": it.mask_stats.get("loss_mask_description", "")
            }
            for it in items
        ],
        "pedagogy": {
            "format": "ChatML (<|im_start|>system\\n...<|im_end|>)",
            "masking_rule": "System ve User token'ları için loss label = -100 atanır. PyTorch CrossEntropyLoss default ignore_index=-100 olduğundan geri yayılım (backprop) sadece asistan çıktısından akar.",
            "benefit": "Model kullanıcı girdisini ezberlemek için parametre harcamaz, yalnızca doğru üslupta yanıt üretmeyi öğrenir."
        }
    }



# -------------------------------------------------------------
# 19. POST-TRAINING LAB ENDPOINTS (Faz 15 / Bölüm 101)
# -------------------------------------------------------------

@router.get("/api/v1/post-training/stages")
def get_post_training_stages() -> Dict[str, Any]:
    """Dört temel post-training aşamasının ve deployment modellerinin pedagojik dökümünü döner."""
    return {
        "stages": [stage.to_dict() for stage in POST_TRAINING_STAGES.values()],
        "deployment_models": [model.to_dict() for model in DEPLOYMENT_MODELS.values()],
        "flow": [
            "Base (Foundational) Model",
            "Continued Pretraining (Domain Adaptation)",
            "Instruction Tuning / SFT (Loss Masking)",
            "Preference Optimization (DPO / Bradley-Terry)",
            "Model Compression (Distillation, Pruning, Quantization)",
            "Deployment & Serving",
        ],
    }


@router.get("/api/v1/post-training/domain-presets")
def get_domain_presets() -> Dict[str, Any]:
    """Domain-Adaptive Pretraining için hazır alan konfigürasyonlarını döner."""
    return {
        "presets": {k: v.to_dict() for k, v in DOMAIN_PRESETS.items()}
    }


class ContinuedPretrainSimRequest(BaseModel):
    domain_key: Optional[str] = Field(default="biomedical")
    domain_name: Optional[str] = Field(default=None)
    target_tokens_billion: float = Field(default=10.0)
    base_domain_loss: float = Field(default=4.85)
    base_general_loss: float = Field(default=2.20)
    peak_lr: float = Field(default=3.0e-5)
    min_lr: float = Field(default=3.0e-6)
    replay_ratio: float = Field(default=0.15)
    total_steps: int = Field(default=1000)
    base_vocab_size: int = Field(default=32000)
    added_domain_tokens: int = Field(default=4000)
    hidden_dim: int = Field(default=4096)


@router.post("/api/v1/post-training/continued-pretrain/simulate")
def simulate_continued_pretraining(req: ContinuedPretrainSimRequest) -> Dict[str, Any]:
    """Domain adaptasyonu dinamiklerini, replay buffer etkisini ve vocab genişletme maliyetini simüle eder."""
    if req.domain_key and req.domain_key in DOMAIN_PRESETS and not req.domain_name:
        cfg = DOMAIN_PRESETS[req.domain_key]
        if req.replay_ratio != 0.15:
            cfg.replay_ratio = req.replay_ratio
    else:
        cfg = DomainConfig(
            domain_name=req.domain_name or "Custom Domain",
            target_tokens_billion=req.target_tokens_billion,
            base_domain_loss=req.base_domain_loss,
            base_general_loss=req.base_general_loss,
            peak_lr=req.peak_lr,
            min_lr=req.min_lr,
            replay_ratio=req.replay_ratio,
            total_steps=req.total_steps,
        )

    sim_result = ContinuedPretrainingEngine.simulate_training_run(cfg, num_points=20)
    vocab_result = ContinuedPretrainingEngine.analyze_vocab_expansion(
        base_vocab_size=req.base_vocab_size,
        added_domain_tokens=req.added_domain_tokens,
        hidden_dim=req.hidden_dim,
    )
    return {
        "simulation": sim_result,
        "vocab_expansion": vocab_result,
    }


class ChatTurnPayload(BaseModel):
    role: str
    content: str


class SFTFormatMaskRequest(BaseModel):
    template_name: str = Field(default="chatml")
    turns: List[ChatTurnPayload] = Field(default_factory=lambda: [
        ChatTurnPayload(role="system", content="Sen yardımsever bir tıp ve biyoloji yapay zeka asistanısın."),
        ChatTurnPayload(role="user", content="Miyokard enfarktüsü patofizyolojisini kısaca özetle."),
        ChatTurnPayload(role="assistant", content="Miyokard enfarktüsü, koroner arterdeki aterosklerotik plağın yırtılması ve trombüs oluşumu ile kan akışının kesilmesi sonucu kalp kasında gelişen iskemik nekrozdur."),
    ])


@router.post("/api/v1/post-training/sft/format-mask")
def sft_format_and_mask(req: SFTFormatMaskRequest) -> Dict[str, Any]:
    """Çok turlu diyaloğu ChatML/Llama-3 şablonuna sarar ve Assistant-only loss masking (labels=-100) simüle eder."""
    chat_turns = [ChatTurn(role=t.role, content=t.content) for t in req.turns]
    mask_result = InstructionSFTLab.simulate_tokenization_and_masking(
        chat_turns, template_name=req.template_name
    )
    step_simulation = InstructionSFTLab.simulate_sft_step(
        batch_size=4,
        seq_len=max(64, mask_result["statistics"]["total_tokens"] * 2),
        supervised_ratio=mask_result["statistics"]["loss_computation_efficiency_pct"] / 100.0,
        step=120,
    )
    return {
        "masking_analysis": mask_result,
        "step_simulation": step_simulation,
    }


@router.get("/api/v1/post-training/dpo/examples")
def get_dpo_preference_examples() -> Dict[str, Any]:
    """Hizalama için örnek Chosen ve Rejected tercih veri setini döner."""
    return {
        "examples": [e.to_dict() for e in PREFERENCE_DATASET_SAMPLE]
    }


class DPOSimRequest(BaseModel):
    policy_chosen_logp: float = Field(default=-11.4)
    policy_rejected_logp: float = Field(default=-16.8)
    ref_chosen_logp: float = Field(default=-14.2)
    ref_rejected_logp: float = Field(default=-14.5)
    beta: float = Field(default=0.1)


@router.post("/api/v1/post-training/dpo/simulate")
def simulate_dpo(req: DPOSimRequest) -> Dict[str, Any]:
    """PyTorch autograd ile DPO kaybını, örtük ödülleri (implicit reward) ve beta parametre taramasını hesaplar."""
    step_res = DirectPreferenceOptimizationLab.simulate_dpo_step(
        policy_chosen_logp=req.policy_chosen_logp,
        policy_rejected_logp=req.policy_rejected_logp,
        ref_chosen_logp=req.ref_chosen_logp,
        ref_rejected_logp=req.ref_rejected_logp,
        beta=req.beta,
    )
    sweep_res = DirectPreferenceOptimizationLab.sweep_beta_parameter(
        policy_chosen_logp=req.policy_chosen_logp,
        policy_rejected_logp=req.policy_rejected_logp,
        ref_chosen_logp=req.ref_chosen_logp,
        ref_rejected_logp=req.ref_rejected_logp,
    )
    return {
        "step": step_res,
        "beta_sweep": sweep_res,
    }


class CompressionSimRequest(BaseModel):
    distillation_temp: float = Field(default=3.0)
    distillation_alpha: float = Field(default=0.7)
    sparsity_target_pct: float = Field(default=50.0)
    quant_bits: int = Field(default=8)
    symmetric_quant: bool = Field(default=True)
    structured_head_pruning_ratio: float = Field(default=0.25)
    structured_mlp_pruning_ratio: float = Field(default=0.20)


@router.post("/api/v1/post-training/compression/simulate")
def simulate_compression(req: CompressionSimRequest) -> Dict[str, Any]:
    """Knowledge Distillation, Magnitude/Structured Pruning ve INT8/INT4 Uniform PTQ analizini çalıştırır."""
    import torch
    # 1. Distillation simulation
    t_logits = torch.tensor([[4.5, 1.2, -0.5, 0.1], [0.8, 3.9, 0.2, -1.0]], dtype=torch.float32)
    s_logits = torch.tensor([[3.8, 1.5, -0.1, 0.3], [1.2, 3.1, 0.5, -0.6]], dtype=torch.float32)
    labels = torch.tensor([0, 1], dtype=torch.long)
    kd_res = ModelCompressionLab.compute_distillation_step(
        teacher_logits=t_logits,
        student_logits=s_logits,
        ground_truth_labels=labels,
        temperature=req.distillation_temp,
        alpha=req.distillation_alpha,
    )

    # 2. Magnitude Pruning simulation
    torch.manual_seed(42)
    sample_weights = torch.randn(64, 64)
    mag_pruning_res = ModelCompressionLab.simulate_magnitude_pruning(
        sample_weights, sparsity_target_pct=req.sparsity_target_pct
    )

    # 3. Structured Pruning simulation
    struct_pruning_res = ModelCompressionLab.simulate_structured_pruning(
        total_layers=32,
        total_heads_per_layer=32,
        hidden_dim=4096,
        intermediate_dim=14336,
        pruned_heads_ratio=req.structured_head_pruning_ratio,
        pruned_mlp_ratio=req.structured_mlp_pruning_ratio,
    )

    # 4. Quantization simulation
    quant_tensor = torch.randn(128, 128) * 2.0
    quant_res = ModelCompressionLab.quantize_tensor_uniform(
        quant_tensor, bits=req.quant_bits, symmetric=req.symmetric_quant
    )
    formats_comparison = ModelCompressionLab.compare_quantization_formats()

    return {
        "distillation": kd_res,
        "magnitude_pruning": mag_pruning_res,
        "structured_pruning": struct_pruning_res,
        "quantization": quant_res,
        "formats_catalog": formats_comparison,
    }




@router.post("/api/v1/training/run-async")
def run_training_async(req: TrainingSimulationRequest) -> Dict[str, Any]:
    """Eğitim döngüsünü arka plan görev kuyruğunda (non-blocking) başlatır."""
    record = job_manager.submit("mini_gpt_training", run_training_simulation, req)
    return {"job_id": record.job_id, "status": record.status, "name": record.name}
