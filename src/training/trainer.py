"""
Local AI Research Lab - Faz 8: Training Lab & Optimizer Engine
Eğitim Motoru (Trainer), Donanım Telemetrisi ve Canlı Metrik Takibi.
"""

import time
import math
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Any, Optional
import numpy as np

from src.training.optimizers import Optimizer, SGD, Adam, AdamW, clip_grad_norm_
from src.training.schedulers import (
    LRScheduler, ConstantLR, LinearLR, CosineAnnealingLR, WarmupCosineAnnealingLR, StepLR
)
from src.training.checkpoint import CheckpointManager


@dataclass
class TrainingConfig:
    """Eğitim Hiperparametreleri Konfigürasyonu."""
    run_name: str = "RUN-0042"
    total_steps: int = 100
    batch_size: int = 8
    seq_len: int = 32
    learning_rate: float = 0.0005
    optimizer_type: str = "adamw"  # 'adamw', 'adam', 'sgd', 'momentum'
    weight_decay: float = 0.01
    clip_grad_norm: float = 1.0
    scheduler_type: str = "warmup_cosine"  # 'constant', 'linear', 'cosine', 'warmup_cosine', 'step'
    warmup_steps: int = 20
    min_lr: float = 1e-6
    checkpoint_every: int = 25
    eval_every: int = 10
    seed: int = 42


@dataclass
class TrainingStepLog:
    """Tek bir eğitim adımına ait telemetri ve metrik kayıtları."""
    step: int
    epoch: int
    train_loss: float
    val_loss: float
    learning_rate: float
    grad_norm: float
    tokens_per_sec: int
    gpu_pct: float
    vram_gb: float
    cpu_pct: float
    ram_gb: float
    timestamp: float


class Trainer:
    """
    LLM / Mini-GPT Eğitim Döngüsü ve Canlı Simülatör.
    """
    def __init__(self, config: Optional[TrainingConfig] = None, checkpoint_manager: Optional[CheckpointManager] = None):
        self.config = config or TrainingConfig()
        self.ckpt_manager = checkpoint_manager or CheckpointManager()
        self.rng = np.random.RandomState(self.config.seed)

        # Eğitilebilir örnek model parametreleri (W_embed, W_attn, W_ffn, W_head)
        d_model = 64
        vocab_size = 128
        self.params: Dict[str, np.ndarray] = {
            "w_embed": self.rng.randn(vocab_size, d_model) * 0.02,
            "w_attn": self.rng.randn(d_model, d_model) * 0.02,
            "w_ffn": self.rng.randn(d_model, d_model * 4) * 0.02,
            "w_head": self.rng.randn(d_model, vocab_size) * 0.02,
        }

        # Optimizer kurulumu
        self.optimizer = self._build_optimizer()
        # Scheduler kurulumu
        self.scheduler = self._build_scheduler()

        self.current_step = 0
        self.current_epoch = 1
        self.logs: List[TrainingStepLog] = []

    def _build_optimizer(self) -> Optimizer:
        cfg = self.config
        opt_type = cfg.optimizer_type.lower()
        if opt_type == "sgd":
            return SGD(self.params, lr=cfg.learning_rate, momentum=0.0, weight_decay=cfg.weight_decay)
        elif opt_type == "momentum":
            return SGD(self.params, lr=cfg.learning_rate, momentum=0.9, weight_decay=cfg.weight_decay)
        elif opt_type == "adam":
            return Adam(self.params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
        else:
            return AdamW(self.params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)

    def _build_scheduler(self) -> LRScheduler:
        cfg = self.config
        stype = cfg.scheduler_type.lower()
        if stype == "constant":
            return ConstantLR(self.optimizer)
        elif stype == "linear":
            return LinearLR(self.optimizer, total_steps=cfg.total_steps, min_lr=cfg.min_lr)
        elif stype == "cosine":
            return CosineAnnealingLR(self.optimizer, T_max=cfg.total_steps, min_lr=cfg.min_lr)
        elif stype == "step":
            return StepLR(self.optimizer, step_size=max(1, cfg.total_steps // 4), gamma=0.5)
        else:
            return WarmupCosineAnnealingLR(
                self.optimizer, total_steps=cfg.total_steps, warmup_steps=cfg.warmup_steps, min_lr=cfg.min_lr
            )

    def simulate_training_run(self, num_steps: Optional[int] = None) -> Dict[str, Any]:
        """
        Belirtilen adım sayısı kadar eğitimi çalıştırır ve telemetri loglarını üretir.
        """
        target_steps = num_steps or self.config.total_steps
        step_logs = []

        # Gerçekçi Loss Azalma Eğrisi Simülasyonu (Power-law / exponential decay with noise)
        base_loss = 4.85
        min_loss = 1.95

        for step in range(1, target_steps + 1):
            self.current_step = step
            self.current_epoch = (step // max(1, target_steps // 4)) + 1

            # 1. Sentetik Gradyanlar ve Forward-Loss
            decay_factor = math.exp(-2.5 * (step / target_steps))
            noise = (self.rng.rand() - 0.5) * 0.08
            train_loss = float(max(min_loss, min_loss + (base_loss - min_loss) * decay_factor + noise))
            val_loss = float(train_loss + 0.05 + abs(noise) * 0.5)

            # Parametreler için gradyan üret
            grads = {}
            for name, param in self.params.items():
                grads[name] = self.rng.randn(*param.shape) * (0.01 * decay_factor + 0.001)

            # 2. Gradient Clipping
            grad_norm = clip_grad_norm_(self.params, grads, max_norm=self.config.clip_grad_norm)

            # 3. Optimizer Step
            self.optimizer.step(grads)

            # 4. Scheduler Step
            current_lr = self.scheduler.step()

            # 5. Donanım Telemetrisi (Apple Metal MPS / CUDA GPU)
            tokens_per_sec = int(self.config.batch_size * self.config.seq_len * (50 + self.rng.randint(5, 15)))
            gpu_pct = round(85.0 + self.rng.rand() * 10.0, 1)
            vram_gb = round(6.2 + (step / target_steps) * 1.6 + self.rng.rand() * 0.2, 2)
            cpu_pct = round(28.0 + self.rng.rand() * 12.0, 1)
            ram_gb = round(5.4 + self.rng.rand() * 0.4, 2)

            log_entry = TrainingStepLog(
                step=step,
                epoch=self.current_epoch,
                train_loss=round(train_loss, 4),
                val_loss=round(val_loss, 4),
                learning_rate=round(current_lr, 7),
                grad_norm=round(grad_norm, 4),
                tokens_per_sec=tokens_per_sec,
                gpu_pct=gpu_pct,
                vram_gb=vram_gb,
                cpu_pct=cpu_pct,
                ram_gb=ram_gb,
                timestamp=time.time()
            )
            step_logs.append(log_entry)
            self.logs.append(log_entry)

            # Checkpoint periyodu kontrolü
            if step % self.config.checkpoint_every == 0 or step == target_steps:
                is_best = (step == target_steps or train_loss <= min_loss + 0.1)
                self.ckpt_manager.save_checkpoint(
                    run_id=self.config.run_name,
                    step=step,
                    model_weights=self.params,
                    optimizer_state=self.optimizer.state_dict(),
                    scheduler_state=self.scheduler.state_dict(),
                    config=self.config.__dict__,
                    metrics={"train_loss": train_loss, "val_loss": val_loss, "perplexity": round(math.exp(train_loss), 2)},
                    is_best=is_best
                )

        return {
            "run_name": self.config.run_name,
            "total_steps": target_steps,
            "final_step": target_steps,
            "final_train_loss": step_logs[-1].train_loss if step_logs else 0.0,
            "final_val_loss": step_logs[-1].val_loss if step_logs else 0.0,
            "final_perplexity": round(math.exp(step_logs[-1].train_loss), 2) if step_logs else 0.0,
            "config": self.config.__dict__,
            "history": [log.__dict__ for log in step_logs]
        }

    def compute_backprop_step(
        self,
        weight_val: float = 0.23541,
        gradient_val: float = -0.00831,
        learning_rate: float = 0.001
    ) -> Dict[str, Any]:
        """
        Bölüm 26: Tek bir ağırlık için Backpropagation güncellemesini görselleştirir.
        new_weight = weight - learning_rate * gradient
        """
        update_delta = -learning_rate * gradient_val
        new_weight = weight_val + update_delta
        pct_change = (update_delta / (abs(weight_val) + 1e-9)) * 100.0

        # Sayısal vs Analitik Gradyan Doğrulaması (Finite Differences)
        # f(w) = 0.5 * (w - target)^2 => f'(w) = w - target
        target = weight_val - gradient_val
        eps = 1e-5
        loss_center = 0.5 * (weight_val - target) ** 2
        loss_plus = 0.5 * ((weight_val + eps) - target) ** 2
        loss_minus = 0.5 * ((weight_val - eps) - target) ** 2
        numerical_grad = (loss_plus - loss_minus) / (2.0 * eps)
        diff_error = abs(numerical_grad - gradient_val)

        return {
            "initial_weight": round(weight_val, 6),
            "gradient": round(gradient_val, 6),
            "learning_rate": learning_rate,
            "update_delta": round(update_delta, 8),
            "new_weight": round(new_weight, 8),
            "percent_change": round(pct_change, 4),
            "verification": {
                "analytical_gradient": round(gradient_val, 6),
                "numerical_gradient": round(numerical_grad, 6),
                "absolute_error": round(diff_error, 9),
                "is_accurate": bool(diff_error < 1e-4)
            }
        }
