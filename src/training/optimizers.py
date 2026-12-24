"""
Local AI Research Lab - Faz 8: Training Lab & Optimizer Engine
Optimizasyon algoritmaları: SGD, Momentum, Adam, AdamW ve Gradient Clipping.
"""

from typing import Dict, List, Tuple, Any, Optional
import numpy as np


def clip_grad_norm_(
    params: Dict[str, np.ndarray],
    grads: Dict[str, np.ndarray],
    max_norm: float,
    norm_type: float = 2.0
) -> float:
    """
    Tüm gradyan tensörlerinin L2 normunu hesaplar ve max_norm değerinden büyükse
    tüm gradyanları orantılı olarak ölçekler (Gradient Clipping).
    
    Matematik:
        total_norm = (sum_{p} ||g_p||_2^2)^(1/2)
        clip_coef = max_norm / (total_norm + 1e-6)
        if clip_coef < 1: g_p = g_p * clip_coef
    """
    total_norm_sq = 0.0
    for name, grad in grads.items():
        if grad is not None:
            total_norm_sq += float(np.sum(np.square(grad)))
    
    total_norm = float(np.sqrt(total_norm_sq))
    
    if max_norm > 0 and total_norm > max_norm:
        clip_coef = max_norm / (total_norm + 1e-6)
        for name in grads:
            if grads[name] is not None:
                grads[name] = grads[name] * clip_coef
                
    return total_norm


class Optimizer:
    """Temel Optimizer arayüzü."""
    def __init__(self, params: Dict[str, np.ndarray], lr: float = 1e-3, weight_decay: float = 0.0):
        self.params = params
        self.lr = lr
        self.weight_decay = weight_decay
        self.step_count = 0
        self.state: Dict[str, Dict[str, np.ndarray]] = {}

    def zero_grad(self) -> Dict[str, np.ndarray]:
        """Tüm parametreler için sıfır gradyan sözlüğü döndürür."""
        return {name: np.zeros_like(param) for name, param in self.params.items()}

    def step(self, grads: Dict[str, np.ndarray]) -> None:
        raise NotImplementedError

    def state_dict(self) -> Dict[str, Any]:
        """Serileştirilebilir durum sözlüğü döndürür."""
        state_arrays = {}
        for p_name, s_dict in self.state.items():
            state_arrays[p_name] = {k: v.copy() for k, v in s_dict.items()}
        return {
            "step_count": self.step_count,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "state": state_arrays,
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Kayıtlı optimizer durumunu geri yükler."""
        self.step_count = state_dict.get("step_count", 0)
        self.lr = state_dict.get("lr", self.lr)
        self.weight_decay = state_dict.get("weight_decay", self.weight_decay)
        loaded_state = state_dict.get("state", {})
        self.state = {}
        for p_name, s_dict in loaded_state.items():
            self.state[p_name] = {k: np.array(v) for k, v in s_dict.items()}


class SGD(Optimizer):
    """
    Stochastic Gradient Descent (SGD) ve Momentum.
    
    Formül:
        v_{t+1} = beta * v_t + g_t
        w_{t+1} = w_t - lr * (v_{t+1} + weight_decay * w_t)
    """
    def __init__(
        self,
        params: Dict[str, np.ndarray],
        lr: float = 1e-3,
        momentum: float = 0.0,
        weight_decay: float = 0.0
    ):
        super().__init__(params, lr, weight_decay)
        self.momentum = momentum
        for name, param in self.params.items():
            self.state[name] = {"velocity": np.zeros_like(param)}

    def step(self, grads: Dict[str, np.ndarray]) -> None:
        self.step_count += 1
        for name, param in self.params.items():
            grad = grads.get(name)
            if grad is None:
                continue

            # Weight decay (L2 düzenlileştirme)
            g = grad.copy()
            if self.weight_decay > 0.0:
                g = g + self.weight_decay * param

            # Momentum
            if self.momentum > 0.0:
                v = self.state[name]["velocity"]
                v = self.momentum * v + g
                self.state[name]["velocity"] = v
                update = v
            else:
                update = g

            param -= self.lr * update


class Adam(Optimizer):
    """
    Adaptive Moment Estimation (Adam).
    
    Formül:
        g = grad + weight_decay * w  (standart L2 regularization)
        m_t = beta1 * m_{t-1} + (1 - beta1) * g
        v_t = beta2 * v_{t-1} + (1 - beta2) * g^2
        m_hat = m_t / (1 - beta1^t)
        v_hat = v_t / (1 - beta2^t)
        w_{t+1} = w_t - lr * m_hat / (sqrt(v_hat) + eps)
    """
    def __init__(
        self,
        params: Dict[str, np.ndarray],
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0
    ):
        super().__init__(params, lr, weight_decay)
        self.beta1, self.beta2 = betas
        self.eps = eps
        for name, param in self.params.items():
            self.state[name] = {
                "m": np.zeros_like(param),
                "v": np.zeros_like(param)
            }

    def step(self, grads: Dict[str, np.ndarray]) -> None:
        self.step_count += 1
        b1, b2 = self.beta1, self.beta2
        eps = self.eps
        t = self.step_count

        bias_correction1 = 1.0 - (b1 ** t)
        bias_correction2 = 1.0 - (b2 ** t)

        for name, param in self.params.items():
            grad = grads.get(name)
            if grad is None:
                continue

            g = grad.copy()
            if self.weight_decay > 0.0:
                g = g + self.weight_decay * param

            st = self.state[name]
            st["m"] = b1 * st["m"] + (1.0 - b1) * g
            st["v"] = b2 * st["v"] + (1.0 - b2) * np.square(g)

            m_hat = st["m"] / bias_correction1
            v_hat = st["v"] / bias_correction2

            param -= self.lr * (m_hat / (np.sqrt(v_hat) + eps))


class AdamW(Optimizer):
    """
    Adam with Decoupled Weight Decay (Loshchilov & Hutter, 2017).
    
    Matematiksel Fark:
        Standart Adam'da weight decay gradyana eklenirken (L2 regularization),
        AdamW'da gradyandan tamamen bağımsız olarak doğrudan ağırlığa uygulanır:
        
        m_t = beta1 * m_{t-1} + (1 - beta1) * g
        v_t = beta2 * v_{t-1} + (1 - beta2) * g^2
        m_hat = m_t / (1 - beta1^t)
        v_hat = v_t / (1 - beta2^t)
        w_{t+1} = w_t * (1 - lr * weight_decay) - lr * m_hat / (sqrt(v_hat) + eps)
    """
    def __init__(
        self,
        params: Dict[str, np.ndarray],
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01
    ):
        super().__init__(params, lr, weight_decay)
        self.beta1, self.beta2 = betas
        self.eps = eps
        for name, param in self.params.items():
            self.state[name] = {
                "m": np.zeros_like(param),
                "v": np.zeros_like(param)
            }

    def step(self, grads: Dict[str, np.ndarray]) -> None:
        self.step_count += 1
        b1, b2 = self.beta1, self.beta2
        eps = self.eps
        t = self.step_count

        bias_correction1 = 1.0 - (b1 ** t)
        bias_correction2 = 1.0 - (b2 ** t)

        for name, param in self.params.items():
            grad = grads.get(name)
            if grad is None:
                continue

            # Decoupled weight decay (Ağırlık azalımı doğrudan ağırlığa)
            if self.weight_decay > 0.0:
                param -= self.lr * self.weight_decay * param

            st = self.state[name]
            st["m"] = b1 * st["m"] + (1.0 - b1) * grad
            st["v"] = b2 * st["v"] + (1.0 - b2) * np.square(grad)

            m_hat = st["m"] / bias_correction1
            v_hat = st["v"] / bias_correction2

            param -= self.lr * (m_hat / (np.sqrt(v_hat) + eps))


def simulate_optimizer_2d(
    surface_name: str = "beale",
    num_steps: int = 40,
    start_pos: Tuple[float, float] = (2.0, 2.0),
    learning_rate: float = 0.05
) -> Dict[str, Any]:
    """
    2 Boyutlu kayıp yüzeyinde (Loss Surface) optimizasyon karşılaştırma simülatörü.
    SGD, Momentum, Adam ve AdamW yörüngelerini (trajectories) hesaplar.
    """
    def loss_and_grad(x: float, y: float) -> Tuple[float, float, float]:
        if surface_name == "rosenbrock":
            # Rosenbrock banana function: f(x,y) = (1-x)^2 + 100*(y-x^2)^2
            loss = (1.0 - x) ** 2 + 100.0 * (y - x ** 2) ** 2
            gx = -2.0 * (1.0 - x) - 400.0 * x * (y - x ** 2)
            gy = 200.0 * (y - x ** 2)
        elif surface_name == "saddle":
            # Saddle point: f(x,y) = x^2 - y^2
            loss = x ** 2 - y ** 2
            gx = 2.0 * x
            gy = -2.0 * y
        else:
            # Beale function or Quadratic Bowl
            loss = 0.5 * (x ** 2 + 10.0 * y ** 2)
            gx = x
            gy = 10.0 * y
        return float(loss), float(gx), float(gy)

    opt_configs = [
        {"name": "SGD", "cls": SGD, "kwargs": {"lr": learning_rate, "momentum": 0.0}},
        {"name": "SGD + Momentum", "cls": SGD, "kwargs": {"lr": learning_rate, "momentum": 0.9}},
        {"name": "Adam", "cls": Adam, "kwargs": {"lr": learning_rate, "eps": 1e-8}},
        {"name": "AdamW", "cls": AdamW, "kwargs": {"lr": learning_rate, "weight_decay": 0.01}}
    ]

    results = []

    for cfg in opt_configs:
        params = {"w": np.array(list(start_pos), dtype=np.float64)}
        opt = cfg["cls"](params, **cfg["kwargs"])
        trajectory = []
        losses = []

        curr_x, curr_y = float(params["w"][0]), float(params["w"][1])
        init_loss, _, _ = loss_and_grad(curr_x, curr_y)
        trajectory.append({"x": round(curr_x, 4), "y": round(curr_y, 4), "step": 0})
        losses.append(round(init_loss, 4))

        for step_idx in range(1, num_steps + 1):
            curr_x, curr_y = float(params["w"][0]), float(params["w"][1])
            loss_val, gx, gy = loss_and_grad(curr_x, curr_y)
            grads = {"w": np.array([gx, gy], dtype=np.float64)}
            opt.step(grads)

            new_x, new_y = float(params["w"][0]), float(params["w"][1])
            new_loss, _, _ = loss_and_grad(new_x, new_y)
            trajectory.append({"x": round(new_x, 4), "y": round(new_y, 4), "step": step_idx})
            losses.append(round(new_loss, 4))

        results.append({
            "optimizer": cfg["name"],
            "trajectory": trajectory,
            "losses": losses,
            "final_loss": round(losses[-1], 5),
            "final_pos": [round(trajectory[-1]["x"], 4), round(trajectory[-1]["y"], 4)]
        })

    return {
        "surface": surface_name,
        "start_pos": list(start_pos),
        "num_steps": num_steps,
        "learning_rate": learning_rate,
        "optimizers": results
    }
