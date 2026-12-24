"""Local AI Research Lab - Simulation Lab Engine
Bölüm 103 (Simulation Lab): Interactive hardware & architectural simulators.
103.1 VRAM Memory Simulator (Weights, Gradients, Optimizer, Activations, KV Cache).
103.2 Attention Complexity Simulator (Standard O(N^2), FlashAttention O(N), Linear Attention).
103.3 Quantization Simulator (FP32, BF16, FP16, FP8, INT8, INT4, NF4).
103.4 RAG Tradeoff Simulator (Chunking, Overlap, Top-K, Index Footprint, Context Budget).
103.5 Training Scale & Chinchilla Laws Simulator (C=6ND, MFU, Training Duration, Economics).
"""

from src.simulators.vram_simulator import VRAMMemorySimulator
from src.simulators.attention_complexity import AttentionComplexitySimulator
from src.simulators.quantization_sim import (
    NUMERIC_FORMATS,
    NumericFormatSpec,
    QuantizationSimulator,
)
from src.simulators.training_scale_sim import (
    GPU_CLUSTER_PROFILES,
    GPUClusterSpec,
    TrainingScaleSimulator,
)
from src.simulators.rag_simulator import (
    EMBEDDING_PROFILES,
    EmbeddingModelProfile,
    RAGTradeoffSimulator,
)

__all__ = [
    "VRAMMemorySimulator",
    "AttentionComplexitySimulator",
    "NUMERIC_FORMATS",
    "NumericFormatSpec",
    "QuantizationSimulator",
    "GPU_CLUSTER_PROFILES",
    "GPUClusterSpec",
    "TrainingScaleSimulator",
    "EMBEDDING_PROFILES",
    "EmbeddingModelProfile",
    "RAGTradeoffSimulator",
]
