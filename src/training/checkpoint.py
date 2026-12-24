"""
Local AI Research Lab - Faz 8: Training Lab & Optimizer Engine
Checkpoint Yönetim Sistemi (CheckpointManager)
Model ağırlıkları (.npz), optimizer/scheduler durumları ve meta-verilerin kaydedilmesi ve yüklenmesi.
"""

import os
import json
import time
from typing import Dict, List, Any, Optional
import numpy as np


class CheckpointManager:
    """
    Checkpoint kaydetme, yükleme, listeleme ve kaldığı yerden devam etme (Resume) yöneticisi.
    """
    def __init__(self, base_dir: str = "checkpoints"):
        self.base_dir = base_dir
        os.makedirs(self.base_dir, exist_ok=True)

    def save_checkpoint(
        self,
        run_id: str,
        step: int,
        model_weights: Dict[str, np.ndarray],
        optimizer_state: Optional[Dict[str, Any]] = None,
        scheduler_state: Optional[Dict[str, Any]] = None,
        config: Optional[Dict[str, Any]] = None,
        metrics: Optional[Dict[str, float]] = None,
        is_best: bool = False
    ) -> str:
        """
        Model ağırlıklarını ve durumunu güvenli .npz ve .json formatında diske kaydeder.
        """
        run_dir = os.path.join(self.base_dir, run_id)
        os.makedirs(run_dir, exist_ok=True)

        step_tag = f"step-{step:06d}"
        ckpt_dir = os.path.join(run_dir, step_tag)
        os.makedirs(ckpt_dir, exist_ok=True)

        # 1. Model ağırlıklarını .npz formatında kaydet (Hızlı ve güvenli)
        weights_path = os.path.join(ckpt_dir, "model_weights.npz")
        np.savez(weights_path, **model_weights)

        # 2. Meta-veri JSON dosyasını oluştur
        meta = {
            "run_id": run_id,
            "step": step,
            "timestamp": time.time(),
            "formatted_time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "config": config or {},
            "metrics": metrics or {},
            "optimizer_state_keys": list(optimizer_state.keys()) if optimizer_state else [],
            "scheduler_state": scheduler_state or {},
            "is_best": is_best,
            "file_size_bytes": os.path.getsize(weights_path) if os.path.exists(weights_path) else 0
        }

        meta_path = os.path.join(ckpt_dir, "metadata.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        # Eğer is_best ise veya best klasörü oluşturulmak isteniyorsa 'best' sembolik/kopya dizini oluştur
        if is_best:
            best_dir = os.path.join(run_dir, "best")
            os.makedirs(best_dir, exist_ok=True)
            np.savez(os.path.join(best_dir, "model_weights.npz"), **model_weights)
            meta["step_alias"] = "best"
            with open(os.path.join(best_dir, "metadata.json"), "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)

        return ckpt_dir

    def load_checkpoint(self, ckpt_dir: str) -> Dict[str, Any]:
        """
        Belirtilen dizindeki checkpoint ağırlıklarını ve metadata'yı okur.
        """
        weights_path = os.path.join(ckpt_dir, "model_weights.npz")
        meta_path = os.path.join(ckpt_dir, "metadata.json")

        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"Model ağırlıkları bulunamadı: {weights_path}")

        loaded_npz = np.load(weights_path)
        weights = {k: loaded_npz[k] for k in loaded_npz.files}

        metadata = {}
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)

        return {
            "weights": weights,
            "metadata": metadata
        }

    def list_checkpoints(self, run_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Kayıtlı tüm checkpoint'leri veya belirli bir run_id'ye ait olanları listeler.
        """
        results = []
        if not os.path.exists(self.base_dir):
            return results

        search_dirs = [os.path.join(self.base_dir, run_id)] if run_id else [
            os.path.join(self.base_dir, d) for d in os.listdir(self.base_dir)
            if os.path.isdir(os.path.join(self.base_dir, d))
        ]

        for r_dir in search_dirs:
            if not os.path.isdir(r_dir):
                continue
            r_name = os.path.basename(r_dir)
            for sub in os.listdir(r_dir):
                sub_path = os.path.join(r_dir, sub)
                if not os.path.isdir(sub_path):
                    continue
                meta_file = os.path.join(sub_path, "metadata.json")
                if os.path.exists(meta_file):
                    try:
                        with open(meta_file, "r", encoding="utf-8") as f:
                            meta = json.load(f)
                            meta["path"] = sub_path
                            meta["folder"] = sub
                            results.append(meta)
                    except Exception:
                        pass

        # Tarihe ve adıma göre sırala
        results.sort(key=lambda x: (x.get("run_id", ""), x.get("step", 0)), reverse=True)
        return results

    def delete_checkpoint(self, ckpt_dir: str) -> bool:
        """Checkpoint dizinini ve dosyalarını siler."""
        if not os.path.exists(ckpt_dir):
            return False
        import shutil
        shutil.rmtree(ckpt_dir)
        return True
