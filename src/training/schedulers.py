"""
Local AI Research Lab - Faz 8: Training Lab & Optimizer Engine
Öğrenme Oranı Çizelgeleyicileri (Learning Rate Schedulers)
Constant, Linear, Cosine Annealing, Warmup+Cosine ve Step Decay.
"""

from typing import Dict, List, Any
import numpy as np


class LRScheduler:
    """Temel Öğrenme Oranı Çizelgeleyicisi Arayüzü."""
    def __init__(self, optimizer: Any, last_epoch: int = -1):
        self.optimizer = optimizer
        self.base_lr = optimizer.lr
        self.last_epoch = last_epoch
        self.current_lr = self.base_lr
        self.step()

    def get_lr(self) -> float:
        raise NotImplementedError

    def step(self) -> float:
        self.last_epoch += 1
        lr = self.get_lr()
        self.current_lr = lr
        self.optimizer.lr = lr
        return lr

    def state_dict(self) -> Dict[str, Any]:
        return {
            "base_lr": self.base_lr,
            "last_epoch": self.last_epoch,
            "current_lr": self.current_lr
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        self.base_lr = state_dict.get("base_lr", self.base_lr)
        self.last_epoch = state_dict.get("last_epoch", self.last_epoch)
        self.current_lr = state_dict.get("current_lr", self.current_lr)
        self.optimizer.lr = self.current_lr


class ConstantLR(LRScheduler):
    """Sabit Öğrenme Oranı: lr_t = base_lr"""
    def get_lr(self) -> float:
        return float(self.base_lr)


class LinearLR(LRScheduler):
    """
    Doğrusal Azalan Öğrenme Oranı.
    lr_t = base_lr - (base_lr - min_lr) * (t / total_steps)
    """
    def __init__(self, optimizer: Any, total_steps: int, min_lr: float = 0.0, last_epoch: int = -1):
        self.total_steps = max(1, total_steps)
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> float:
        progress = min(1.0, max(0.0, self.last_epoch / self.total_steps))
        return float(self.base_lr - (self.base_lr - self.min_lr) * progress)


class CosineAnnealingLR(LRScheduler):
    """
    Kosinüs Azalma (Cosine Annealing) Çizelgeleyicisi.
    Formül (Loshchilov & Hutter, 2016):
        lr_t = min_lr + 0.5 * (base_lr - min_lr) * (1 + cos(pi * t / T_max))
    """
    def __init__(self, optimizer: Any, T_max: int, min_lr: float = 0.0, last_epoch: int = -1):
        self.T_max = max(1, T_max)
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> float:
        if self.last_epoch >= self.T_max:
            return float(self.min_lr)
        cos_val = np.cos(np.pi * (self.last_epoch / self.T_max))
        return float(self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1.0 + cos_val))


class WarmupCosineAnnealingLR(LRScheduler):
    """
    Isınma (Warmup) + Kosinüs Azalma Çizelgeleyicisi.
    Modern LLM eğitiminde (LLaMA, GPT-3) standart olarak kullanılır:
        1. t < warmup_steps: Doğrusal artış (0 -> base_lr)
        2. t >= warmup_steps: Kosinüs azalma (base_lr -> min_lr)
    """
    def __init__(
        self,
        optimizer: Any,
        total_steps: int,
        warmup_steps: int = 50,
        min_lr: float = 1e-6,
        last_epoch: int = -1
    ):
        self.total_steps = max(1, total_steps)
        self.warmup_steps = max(1, warmup_steps)
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> float:
        t = self.last_epoch
        if t < self.warmup_steps:
            # Doğrusal Isınma
            return float(self.base_lr * (t / self.warmup_steps))
        elif t >= self.total_steps:
            return float(self.min_lr)
        else:
            # Kosinüs Azalma
            decay_ratio = (t - self.warmup_steps) / (self.total_steps - self.warmup_steps)
            cos_val = np.cos(np.pi * decay_ratio)
            return float(self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1.0 + cos_val))


class StepLR(LRScheduler):
    """
    Adım Bazlı Azalma (Step Decay).
    lr_t = base_lr * (gamma ^ (t // step_size))
    """
    def __init__(self, optimizer: Any, step_size: int = 30, gamma: float = 0.5, last_epoch: int = -1):
        self.step_size = max(1, step_size)
        self.gamma = gamma
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> float:
        factor = self.gamma ** (self.last_epoch // self.step_size)
        return float(self.base_lr * factor)


def simulate_all_schedules(
    total_steps: int = 100,
    base_lr: float = 0.001,
    min_lr: float = 1e-5,
    warmup_steps: int = 20,
    step_size: int = 25,
    gamma: float = 0.5
) -> Dict[str, Any]:
    """
    Tüm scheduler türleri için öğrenme oranı eğrilerini simüle eder.
    Frontend grafik çizimleri için JSON formatında dizi döner.
    """
    class DummyOptimizer:
        def __init__(self, lr: float):
            self.lr = lr

    schedulers = [
        {"name": "Constant", "cls": ConstantLR, "args": ()},
        {"name": "Linear Decay", "cls": LinearLR, "args": (total_steps, min_lr)},
        {"name": "Cosine Annealing", "cls": CosineAnnealingLR, "args": (total_steps, min_lr)},
        {"name": "Warmup + Cosine", "cls": WarmupCosineAnnealingLR, "args": (total_steps, warmup_steps, min_lr)},
        {"name": "Step Decay", "cls": StepLR, "args": (step_size, gamma)}
    ]

    results = {}
    steps = list(range(total_steps + 1))

    for item in schedulers:
        opt = DummyOptimizer(base_lr)
        sched = item["cls"](opt, *item["args"])
        curve = []
        for s in steps:
            sched.last_epoch = s
            lr = sched.get_lr()
            curve.append(round(float(lr), 7))
        results[item["name"]] = curve

    return {
        "steps": steps,
        "total_steps": total_steps,
        "base_lr": base_lr,
        "min_lr": min_lr,
        "warmup_steps": warmup_steps,
        "schedules": results
    }
