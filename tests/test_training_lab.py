"""
Unit Tests - Faz 8: Training Lab & Optimizer Engine
"""

import os
import shutil
import numpy as np
import pytest

from src.training import (
    SGD,
    Adam,
    AdamW,
    clip_grad_norm_,
    simulate_optimizer_2d,
    ConstantLR,
    LinearLR,
    CosineAnnealingLR,
    WarmupCosineAnnealingLR,
    StepLR,
    simulate_all_schedules,
    CheckpointManager,
    TrainingConfig,
    Trainer
)


def test_optimizers_step_and_convergence():
    """Tüm optimizer'ların kuadratik fonksiyonda (f(w) = 0.5 * w^2) minimuma yaklaştığını test eder."""
    for OptClass, kwargs in [
        (SGD, {"lr": 0.05, "momentum": 0.0}),
        (SGD, {"lr": 0.05, "momentum": 0.8}),
        (Adam, {"lr": 0.1}),
        (AdamW, {"lr": 0.1, "weight_decay": 0.01})
    ]:
        init_norm = np.linalg.norm(np.array([5.0, -4.0]))
        params = {"w": np.array([5.0, -4.0], dtype=np.float64)}
        opt = OptClass(params, **kwargs)
        # 40 adım gradyan inişi yap
        for _ in range(40):
            # f(w) = 0.5 * ||w||^2 => grad = w
            grads = {"w": params["w"].copy()}
            opt.step(grads)
            
        final_norm = np.linalg.norm(params["w"])
        # Parametre normunun başlangıca göre belirgin şekilde azaldığını doğrula (>%65 azalma)
        assert final_norm < init_norm * 0.35
        
        # state_dict ve load_state_dict çalışmalı
        state = opt.state_dict()
        assert "step_count" in state
        assert state["step_count"] == 40
        
        opt.load_state_dict(state)
        assert opt.step_count == 40


def test_adamw_weight_decay_decoupled():
    """AdamW'nun decoupled weight decay uyguladığını ve L2 regularization'dan farkını test eder."""
    params_adam = {"w": np.array([10.0, 1.0], dtype=np.float64)}
    params_adamw = {"w": np.array([10.0, 1.0], dtype=np.float64)}
    
    lr = 0.01
    wd = 0.1
    opt_adam = Adam(params_adam, lr=lr, weight_decay=wd)
    opt_adamw = AdamW(params_adamw, lr=lr, weight_decay=wd)
    
    # Sıfır gradyan durumunda:
    zero_grads = {"w": np.zeros(2, dtype=np.float64)}
    opt_adam.step(zero_grads)
    opt_adamw.step(zero_grads)
    
    # AdamW'da azalma kesin olarak doğrudan orantılıdır: w * (1 - lr * wd)
    # 10.0 * (1 - 0.001) = 9.99, 1.0 * (1 - 0.001) = 0.999
    expected_adamw = np.array([10.0, 1.0]) * (1.0 - lr * wd)
    assert np.allclose(params_adamw["w"], expected_adamw, atol=1e-5)
    
    # Standart Adam'da L2 reg momentleri etkilediği için farklı bir değer üretir
    assert not np.allclose(params_adam["w"], expected_adamw)


def test_gradient_clipping():
    """Gradient clipping L2 norm sınırlamasını ve orantılı küçültmeyi test eder."""
    params = {"w1": np.zeros(5), "w2": np.zeros(5)}
    # Toplam L2 norm = sqrt(3^2 + 4^2) = 5.0
    grads = {
        "w1": np.array([3.0, 0.0, 0.0, 0.0, 0.0]),
        "w2": np.array([4.0, 0.0, 0.0, 0.0, 0.0])
    }
    
    # max_norm = 2.5 verilirse yarı yarıya küçülmeli
    orig_norm = clip_grad_norm_(params, grads, max_norm=2.5)
    assert np.isclose(orig_norm, 5.0)
    
    # Yeni norm kontrolü
    new_norm = np.sqrt(np.sum(np.square(grads["w1"])) + np.sum(np.square(grads["w2"])))
    assert np.isclose(new_norm, 2.5, atol=1e-4)
    assert np.isclose(grads["w1"][0], 1.5, atol=1e-4)
    assert np.isclose(grads["w2"][0], 2.0, atol=1e-4)


def test_lr_schedulers():
    """Çizelgeleyicilerin doğru eğriyi ürettiğini test eder."""
    class MockOpt:
        def __init__(self, lr=0.01):
            self.lr = lr

    # 1. Constant
    opt = MockOpt(0.01)
    sched = ConstantLR(opt)
    assert np.isclose(sched.step(), 0.01)

    # 2. Linear
    opt = MockOpt(0.01)
    sched = LinearLR(opt, total_steps=10, min_lr=0.0)
    for _ in range(10):
        sched.step()
    assert np.isclose(opt.lr, 0.0, atol=1e-5)

    # 3. Cosine
    opt = MockOpt(0.01)
    sched = CosineAnnealingLR(opt, T_max=10, min_lr=0.0)
    for _ in range(10):
        sched.step()
    assert np.isclose(opt.lr, 0.0, atol=1e-5)

    # 4. Warmup + Cosine
    opt = MockOpt(0.01)
    sched = WarmupCosineAnnealingLR(opt, total_steps=20, warmup_steps=5, min_lr=0.0)
    # Isınma başlangıcı
    assert sched.get_lr() < 0.005
    # Isınma zirvesi (adım 5)
    sched.last_epoch = 5
    assert np.isclose(sched.get_lr(), 0.01, atol=1e-5)
    # Bitiş (adım 20)
    sched.last_epoch = 20
    assert np.isclose(sched.get_lr(), 0.0, atol=1e-5)

    # 5. Step decay
    opt = MockOpt(0.01)
    sched = StepLR(opt, step_size=5, gamma=0.5)
    sched.last_epoch = 5
    assert np.isclose(sched.get_lr(), 0.005)


def test_checkpoint_save_and_resume():
    """CheckpointManager'ın model ağırlıklarını ve meta-veriyi kaydedip eksiksiz okuduğunu test eder."""
    test_ckpt_dir = "checkpoints/test_run_pytest"
    if os.path.exists(test_ckpt_dir):
        shutil.rmtree(test_ckpt_dir)

    manager = CheckpointManager(base_dir="checkpoints")
    weights = {
        "w1": np.array([[1.0, 2.0], [3.0, 4.0]]),
        "b1": np.array([0.5, -0.5])
    }
    
    saved_path = manager.save_checkpoint(
        run_id="test_run_pytest",
        step=100,
        model_weights=weights,
        optimizer_state={"step_count": 100},
        scheduler_state={"current_lr": 0.0005},
        config={"lr": 0.0005},
        metrics={"train_loss": 2.45, "perplexity": 11.59},
        is_best=True
    )
    
    assert os.path.exists(saved_path)
    assert os.path.exists(os.path.join(saved_path, "model_weights.npz"))
    assert os.path.exists(os.path.join(saved_path, "metadata.json"))

    # Yükleme kontrolü
    loaded = manager.load_checkpoint(saved_path)
    assert np.allclose(loaded["weights"]["w1"], weights["w1"])
    assert np.allclose(loaded["weights"]["b1"], weights["b1"])
    assert loaded["metadata"]["step"] == 100
    assert loaded["metadata"]["metrics"]["train_loss"] == 2.45

    # Listeleme kontrolü
    all_ckpts = manager.list_checkpoints(run_id="test_run_pytest")
    assert len(all_ckpts) >= 1

    # Temizlik
    shutil.rmtree(test_ckpt_dir)


def test_trainer_simulation_and_backprop_step():
    """Trainer motorunun simülasyon adımlarını ve Bölüm 26 backprop adımını doğrular."""
    cfg = TrainingConfig(run_name="TEST-RUN", total_steps=10, checkpoint_every=5, seed=123)
    trainer = Trainer(config=cfg)

    # 1. Simülasyon çalıştırma
    res = trainer.simulate_training_run(num_steps=10)
    assert res["total_steps"] == 10
    assert len(res["history"]) == 10
    assert res["final_train_loss"] < res["history"][0]["train_loss"]
    assert res["history"][-1]["tokens_per_sec"] > 0
    assert res["history"][-1]["gpu_pct"] > 0

    # 2. Bölüm 26 Backpropagation adımı kontrolü
    bp = trainer.compute_backprop_step(weight_val=0.23541, gradient_val=-0.00831, learning_rate=0.001)
    # new_weight = 0.23541 - (0.001 * -0.00831) = 0.23541 + 0.00000831 = 0.23541831
    assert np.isclose(bp["new_weight"], 0.23541831, atol=1e-8)
    assert bp["verification"]["is_accurate"] is True

    # Checkpoint temizliği
    test_dir = os.path.join("checkpoints", "TEST-RUN")
    if os.path.exists(test_dir):
        shutil.rmtree(test_dir)


def test_simulate_optimizer_2d_and_schedules():
    """2D optimizasyon yörüngeleri ve schedule simülasyonlarını doğrular."""
    # 2D Yörünge
    sim_2d = simulate_optimizer_2d(surface_name="quadratic", num_steps=20, start_pos=(2.0, 2.0))
    assert len(sim_2d["optimizers"]) == 4
    for opt_res in sim_2d["optimizers"]:
        assert len(opt_res["trajectory"]) == 21
        assert opt_res["final_loss"] < opt_res["losses"][0]

    # Scheduler eğrileri
    sched_data = simulate_all_schedules(total_steps=50, warmup_steps=10)
    assert "Constant" in sched_data["schedules"]
    assert "Warmup + Cosine" in sched_data["schedules"]
    assert len(sched_data["schedules"]["Warmup + Cosine"]) == 51
