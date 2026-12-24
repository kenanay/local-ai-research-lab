"""
Local AI Research Lab - Faz 12: Multimodal & Vision-Language Models (VLM)
Bölüm 40 & 41: VLM Veri Seti Yöneticisi ve Görsel Metadata Kataloğu
"""

import json
import os
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional
from .image_ops import ImageMetadata


@dataclass
class VLMMessageContent:
    type: str  # "image" veya "text"
    text: Optional[str] = None


@dataclass
class VLMMessage:
    role: str  # "user" veya "assistant"
    content: List[Dict[str, Any]]


@dataclass
class VLMItem:
    id: str
    images: List[str]
    messages: List[VLMMessage]
    metadata: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "images": self.images,
            "messages": [
                {"role": m.role, "content": m.content}
                for m in self.messages
            ],
            "metadata": self.metadata or {}
        }


class VLMDatasetManager:
    """
    Bölüm 40: Vision-Language Model Veri Seti Standartları ve Yönetimi.
    Görsel ve çok turlu metin içeriğini birleştirir.
    """

    DEFAULT_DATASET_PATH = "datasets/multimodal/vlm_samples.jsonl"

    SAMPLE_DATASET: List[Dict[str, Any]] = [
        {
            "id": "VLM-001",
            "images": ["images/transformer_architecture.png"],
            "metadata": {
                "id": "IMG-001",
                "caption": "Transformer Blok Mimarisi: Multi-Head Self-Attention ve FFN Katmanları",
                "width": 224,
                "height": 224,
                "mime_type": "image/png",
                "sha256": "a3f1c8b9d0e2",
                "ocr_text": "Multi-Head Attention | LayerNorm | FFN | Residual",
                "license": "CC-BY-4.0"
            },
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": "Bu diyagramdaki ana bileşenleri ve artık bağlantının (residual connection) görevini açıkla."}
                    ]
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "Görsel, standart bir Pre-LN Transformer bloğunu göstermektedir. İlk bileşen Multi-Head Self-Attention (MHSA), ikincisi ise FeedForward Network (FFN) katmanıdır. Katmanlar arasındaki artık bağlantılar (residual connections), x + Sublayer(Norm(x)) formülüyle gradyanların geriye doğru doğrudan akmasını sağlayarak kaybolan gradyan (vanishing gradient) problemini ortadan kaldırır."}
                    ]
                }
            ]
        },
        {
            "id": "VLM-002",
            "images": ["images/loss_curve.png"],
            "metadata": {
                "id": "IMG-002",
                "caption": "SFT Eğitim Yakınsama Eğrisi (3.42 -> 1.18)",
                "width": 224,
                "height": 224,
                "mime_type": "image/png",
                "sha256": "b4e2f9a1c8d3",
                "ocr_text": "Loss Curve | Epoch 1-3 | 65.5% Drop | Stable",
                "license": "CC-BY-4.0"
            },
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": "Grafikteki kayıp eğrisi modelin aşırı öğrenmeye (overfitting) girip girmediğini nasıl gösteriyor?"}
                    ]
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "Eğitim kaybı 3.42'den 1.18'e stabil ve pürüzsüz bir üstel sönümlemeyle gerilemiştir. Doğrulama kaybında (validation loss) yukarı yönlü bir kırılma veya ani osilasyon görülmediği için model genelleme yeteneğini korumuş ve aşırı öğrenmeye (overfitting) düşmemiştir."}
                    ]
                }
            ]
        },
        {
            "id": "VLM-003",
            "images": ["images/flash_attention_tiling.png"],
            "metadata": {
                "id": "IMG-003",
                "caption": "FlashAttention SRAM Karolama (Tiling) Diyagramı",
                "width": 224,
                "height": 224,
                "mime_type": "image/png",
                "sha256": "c5d3a1b8e2f4",
                "ocr_text": "HBM to SRAM | Tiling Blocks | O(N) IO Complexity",
                "license": "CC-BY-4.0"
            },
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": "FlashAttention bellek transfer trafiğini nasıl O(N) karmaşıklığına indirir?"}
                    ]
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "FlashAttention, N x N boyutlu devasa dikkat matrisini HBM'e yazmak yerine, Query, Key ve Value matrislerini blok blok (tiling) hızlı SRAM üzerine yükler. Softmax normalizasyonunu çevrimiçi (online softmax) hesaplayarak ara matris HBM trafiğini yok eder."}
                    ]
                }
            ]
        },
        {
            "id": "VLM-004",
            "images": ["images/gpu_memory_hierarchy.png"],
            "metadata": {
                "id": "IMG-004",
                "caption": "GPU Bellek Hiyerarşisi: Register, SRAM ve HBM Bant Genişlikleri",
                "width": 224,
                "height": 224,
                "mime_type": "image/png",
                "sha256": "d6e4b2c9f1a5",
                "ocr_text": "Register 20TB/s | SRAM 19TB/s | HBM 2-3TB/s",
                "license": "CC-BY-4.0"
            },
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": "Derin öğrenme modellerinde neden Compute Bound yerine Memory Bound kısıtına takılırız?"}
                    ]
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "Hiyerarşide görüldüğü üzere Tensor Core hesaplama gücü terabaytlarca işlem yapabilirken, HBM bellek bant genişliği 2-3 TB/s ile sınırlıdır. Model ağırlıklarını HBM'den çekme süresi matris çarpım süresinden uzun sürdüğünde işlem birimleri boş kalır (Memory Wall)." }
                    ]
                }
            ]
        },
        {
            "id": "VLM-005",
            "images": ["images/lora_weight_merging.png"],
            "metadata": {
                "id": "IMG-005",
                "caption": "LoRA Ağırlık Katlama (Zero-Latency Inference Folding)",
                "width": 224,
                "height": 224,
                "mime_type": "image/png",
                "sha256": "e7f5c3d1a2b6",
                "ocr_text": "W_merged = W_0 + (alpha/r)*B*A | 0ms Extra Latency",
                "license": "CC-BY-4.0"
            },
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": "LoRA adaptörünü temel modele katlamak (merge) çıkarım hızını nasıl etkiler?"}
                    ]
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "W_merged = W_0 + (alpha / r) * B * A matematiksel matris toplamı bir kez yapıldığında model tek bir standart matrise dönüşür. Çıkarım sırasında ek A ve B matris çarpımları yapılmadığı için ekstra gecikme kesinlikle 0 ms olur."}
                    ]
                }
            ]
        }
    ]

    @classmethod
    def ensure_default_dataset(cls, filepath: Optional[str] = None) -> str:
        """
        Multimodal veri setinin diskte var olmasını sağlar, yoksa örnek veri setini oluşturur.
        """
        path = filepath or cls.DEFAULT_DATASET_PATH
        os.makedirs(os.path.dirname(path), exist_ok=True)

        if not os.path.exists(path):
            with open(path, "w", encoding="utf-8") as f:
                for item in cls.SAMPLE_DATASET:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")

        return path

    @classmethod
    def load_dataset(cls, filepath: Optional[str] = None) -> List[VLMItem]:
        """
        JSONL dosyasından VLM veri setini yükler.
        """
        path = cls.ensure_default_dataset(filepath)
        items: List[VLMItem] = []

        if not os.path.exists(path):
            return items

        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    msgs = [
                        VLMMessage(role=m["role"], content=m["content"])
                        for m in data.get("messages", [])
                    ]
                    items.append(
                        VLMItem(
                            id=data.get("id", "VLM-UNK"),
                            images=data.get("images", []),
                            messages=msgs,
                            metadata=data.get("metadata")
                        )
                    )
                except Exception:
                    continue

        return items
