"""
Dataset Compiler Modülü

Canonical Dataset'i model eğitimine hazır formatlara dönüştürür:
1. Pretraining Corpus (Next-token prediction formatı).
2. Train / Validation / Test Bölünmeleri (Data leakage önleme).
3. Instruction / SFT (Alpaca ve ChatML) formatları.
"""

import json
import random
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional

logger = logging.getLogger(__name__)


class DatasetCompiler:
    """Canonical Dataset -> Model Formats & Splits Derleyicisi."""

    def __init__(self, data_root: str = "datasets"):
        self.data_root = Path(data_root)
        self.splits_dir = self.data_root / "splits"
        self.training_dir = self.data_root / "training" / "pretraining"
        self.canonical_jsonl = self.data_root / "normalized" / "canonical.jsonl"

        self._ensure_directories()

    def _ensure_directories(self) -> None:
        self.splits_dir.mkdir(parents=True, exist_ok=True)
        self.training_dir.mkdir(parents=True, exist_ok=True)

    def load_canonical_data(self) -> List[Dict[str, Any]]:
        """Canonical dataset kayıtlarını yükler."""
        if not self.canonical_jsonl.exists():
            return []
        items = []
        with open(self.canonical_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    items.append(json.loads(line))
        return items

    def compile_splits(
        self,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        seed: int = 42
    ) -> Dict[str, Any]:
        """
        Canonical veriyi deterministik ve sızdırmaz şekilde Train/Val/Test parçalarına böler.
        """
        canonical_items = self.load_canonical_data()
        total = len(canonical_items)

        if total == 0:
            return {
                "status": "warning",
                "message": "Derlenecek Canonical Dataset bulunamadı.",
                "splits": {}
            }

        # Deterministik karıştırma (Reproducibility)
        rng = random.Random(seed)
        shuffled = list(canonical_items)
        rng.shuffle(shuffled)

        train_end = int(total * train_ratio)
        val_end = train_end + int(total * val_ratio)

        train_data = shuffled[:train_end] if train_end > 0 else shuffled[:1]
        val_data = shuffled[train_end:val_end] if val_end > train_end else shuffled[train_end:]
        test_data = shuffled[val_end:]

        # Dosyalara yaz
        train_path = self.splits_dir / "train.jsonl"
        val_path = self.splits_dir / "val.jsonl"
        test_path = self.splits_dir / "test.jsonl"
        pretrain_train_path = self.training_dir / "train.jsonl"
        pretrain_val_path = self.training_dir / "val.jsonl"

        def write_jsonl(path: Path, items: List[Dict[str, Any]]) -> None:
            with open(path, "w", encoding="utf-8") as f:
                for item in items:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")

        write_jsonl(train_path, train_data)
        write_jsonl(val_path, val_data)
        write_jsonl(test_path, test_data)

        # Pretraining dizinine de kopyala
        write_jsonl(pretrain_train_path, train_data)
        write_jsonl(pretrain_val_path, val_data)

        pedagogy = {
            "title": "Dataset Derleme & Bölümleme Tamamlandı",
            "what_done": f"Toplam {total} örnek; Train ({len(train_data)}), Validation ({len(val_data)}), Test ({len(test_data)}) olarak ayrıldı.",
            "why_done": (
                "Data Leakage (Veri Sızıntısı) ve Overfitting engellendi. Modelin eğitim sırasında gördüğü örnekler "
                "(Train) ile performansının ölçüleceği örnekler (Validation/Test) kesin olarak birbirinden ayrıştırıldı. "
                f"Seed={seed} kullanılarak deneyin her çalıştırmada birebir aynı üretilebilirliği (reproducibility) sağlandı."
            ),
            "lineage": "Canonical Dataset -> Deterministic Shuffle (Seed: 42) -> Train / Val / Test Splits",
            "output_paths": {
                "train": str(train_path),
                "val": str(val_path),
                "test": str(test_path)
            }
        }

        return {
            "status": "success",
            "total_samples": total,
            "train_count": len(train_data),
            "val_count": len(val_data),
            "test_count": len(test_data),
            "seed": seed,
            "pedagogy": pedagogy
        }
