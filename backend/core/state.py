"""Thread-safe container for shared backend services and lab state."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Optional

from src.ingestion.pipeline import IngestionPipeline
from src.dataset.engine import DatasetEngine
from src.dataset.compiler import DatasetCompiler
from src.cleaning.cleaner import TextCleaner
from src.pii.redactor import PIIRedactor
from src.tokenizer.bpe import BPETokenizer
from src.model.mini_gpt import MiniGPT, MiniGPTConfig
from src.training import CheckpointManager
from src.evaluation import ModelEvaluator, ModelComparator
from src.rag import LocalDenseEmbedder, LocalVectorStore, RAGEngine
from src.multimodal import VLMPipeline
from backend.core.config import settings


class AppState:
    """Centralized, lock-guarded state container replacing module-level globals."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.tokenizers_dir = Path(settings.tokenizers_dir)

        self.ingestion_pipeline = IngestionPipeline(data_root=settings.data_root)
        self.dataset_engine = DatasetEngine(data_root=settings.data_root)
        self.dataset_compiler = DatasetCompiler(data_root=settings.data_root)
        self.text_cleaner = TextCleaner()
        self.pii_redactor = PIIRedactor()

        self.active_bpe = BPETokenizer()
        self.default_mini_gpt = MiniGPT(
            MiniGPTConfig(
                vocab_size=128,
                max_seq_len=128,
                d_model=64,
                num_heads=4,
                num_layers=3,
                d_ff=256,
            )
        )
        self.checkpoint_manager = CheckpointManager(base_dir=settings.checkpoints_dir)
        self.evaluator = ModelEvaluator(data_dir=settings.evaluations_dir)
        self.comparator = ModelComparator()

        self.rag_embedder = LocalDenseEmbedder(dim=128, seed=42)
        self.vector_store = LocalVectorStore(embedder=self.rag_embedder, dim=128)
        self.rag_engine = RAGEngine(vector_store=self.vector_store)

        self.active_demo_lora_linear: Optional[Any] = None
        self.active_vlm_pipeline = VLMPipeline(vision_dim=384, text_dim=768)

    def get_bpe(self) -> BPETokenizer:
        with self.lock:
            return self.active_bpe

    def set_bpe(self, tokenizer: BPETokenizer) -> None:
        with self.lock:
            self.active_bpe = tokenizer

    def get_lora_linear(self) -> Optional[Any]:
        with self.lock:
            return self.active_demo_lora_linear

    def set_lora_linear(self, layer: Any) -> None:
        with self.lock:
            self.active_demo_lora_linear = layer


app_state = AppState()
