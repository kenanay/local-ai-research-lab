"""
Local AI Research Lab - Faz 11: Fine-Tuning Lab & Model Adaptasyonu
Bölüm 38: Fine-Tuning Dataset Builder & SFT (Supervised Fine-Tuning) Motoru
"""

import json
import math
import os
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple


@dataclass
class SFTMessage:
    role: str  # 'system', 'user', 'assistant'
    content: str


@dataclass
class SFTItem:
    id: int
    messages: List[SFTMessage]
    formatted_prompt: str
    assistant_target: str
    prompt_tokens_count: int
    target_tokens_count: int
    mask_stats: Dict[str, Any]


class SFTDatasetBuilder:
    """
    Bölüm 38: SFT Veri Seti Oluşturucu ve Chat Template Formatlayıcı:
    messages.jsonl formatındaki çok turlu konuşmaları ChatML standardına dönüştürür
    ve loss maskelemesi (label = -100) uygular.
    """

    @classmethod
    def format_chatml(cls, messages: List[Dict[str, str]]) -> Tuple[str, str, Dict[str, Any]]:
        """
        ChatML Şablonu:
            <|im_start|>system\\n...<|im_end|>\\n
            <|im_start|>user\\n...<|im_end|>\\n
            <|im_start|>assistant\\n...<|im_end|>
        Yalnızca assistant bölümü loss hesaplamasına dahil edilir (loss masking).
        """
        prompt_parts: List[str] = []
        assistant_content = ""

        prompt_char_len = 0
        target_char_len = 0

        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "").strip()

            if role in ["system", "user"]:
                block = f"<|im_start|>{role}\n{content}<|im_end|>\n"
                prompt_parts.append(block)
                prompt_char_len += len(block)
            elif role == "assistant":
                block = f"<|im_start|>assistant\n{content}<|im_end|>"
                assistant_content = content
                target_char_len += len(block)

        # Modele verilen giriş (context)
        formatted_prompt = "".join(prompt_parts) + "<|im_start|>assistant\n"

        # Yaklaşık token sayıları (1 kelime ~ 1.3 token)
        prompt_words = len(formatted_prompt.split())
        target_words = len(assistant_content.split())
        p_tokens = max(1, int(prompt_words * 1.3))
        t_tokens = max(1, int(target_words * 1.3))

        mask_stats = {
            "masked_prompt_tokens": p_tokens,  # label = -100 (loss hesaplanmaz)
            "active_target_tokens": t_tokens,  # aktif loss hesaplanan tokenlar
            "mask_ratio_pct": round((p_tokens / (p_tokens + t_tokens)) * 100, 1),
            "loss_mask_description": "System ve User tokenları (-100) maskelenir; model sadece Assistant yanıtını tahmin etmeye zorlanır.",
        }

        return formatted_prompt, assistant_content, mask_stats

    @classmethod
    def load_dataset(cls, filepath: str = "datasets/sft/messages.jsonl") -> List[SFTItem]:
        """
        JSONL dosyasını okuyup SFTItem nesnelerine dönüştürür.
        """
        if not os.path.exists(filepath):
            return []

        items: List[SFTItem] = []
        with open(filepath, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    raw_msgs = data.get("messages", [])
                    prompt, target, stats = cls.format_chatml(raw_msgs)
                    msgs = [SFTMessage(role=m["role"], content=m["content"]) for m in raw_msgs]
                    items.append(
                        SFTItem(
                            id=idx + 1,
                            messages=msgs,
                            formatted_prompt=prompt,
                            assistant_target=target,
                            prompt_tokens_count=stats["masked_prompt_tokens"],
                            target_tokens_count=stats["active_target_tokens"],
                            mask_stats=stats,
                        )
                    )
                except Exception:
                    continue
        return items


class SFTTrainerSimulation:
    """
    SFT & LoRA Eğitim Simülatörü:
    Eğitim adımları boyunca loss düşüşünü, gradyan normunu ve adaptasyon başarısını simüle eder.
    """

    @classmethod
    def simulate_training_run(
        cls,
        epochs: int = 3,
        steps_per_epoch: int = 15,
        learning_rate: float = 2e-4,
        lora_rank: int = 8,
    ) -> Dict[str, Any]:
        """
        LoRA ile SFT eğitim sürecinin iteratif kaybını ve yakınsamasını simüle eder.
        """
        total_steps = epochs * steps_per_epoch
        initial_loss = 3.42
        final_loss = 1.18

        history: List[Dict[str, Any]] = []
        current_loss = initial_loss

        for step in range(1, total_steps + 1):
            progress = step / total_steps
            # Üstel çürüme + gürültü simülasyonu
            decay = math.exp(-3.5 * progress)
            noise = (math.sin(step * 0.7) * 0.04) * (1.0 - progress)
            current_loss = final_loss + (initial_loss - final_loss) * decay + noise
            current_loss = max(final_loss * 0.95, current_loss)

            grad_norm = max(0.12, 1.8 * decay + 0.15 + (math.cos(step) * 0.05))

            history.append({
                "step": step,
                "epoch": round(step / steps_per_epoch, 2),
                "train_loss": round(current_loss, 4),
                "val_loss": round(current_loss * 1.06 + 0.05, 4),
                "grad_norm": round(grad_norm, 3),
                "learning_rate": round(learning_rate * (1.0 - 0.7 * progress), 6),
            })

        # Öncesi / Sonrası Yanıt Karşılaştırması
        eval_comparison = {
            "test_prompt": "FlashAttention algoritması neden standart attention'a göre daha az bellek kullanır?",
            "before_lora_output": "Dikkat mekanizmaları matris çarpımı yapar. Transformer modellerinde kullanılır. Bellek gereksinimleri vardır.",
            "after_lora_output": "FlashAttention, N x N boyutlu dikkat matrisini HBM belleğe yazmak yerine, SRAM üzerinde blok blok hesaplayarak (tiling) bellek trafiğini O(N)'ye indirir ve eğitim hızını 2-4 kat artırır.",
            "adaptation_gain": "Model genel ezber yanıt yerine, tam beklenen teknik üslup ve detaylı açıklama kabiliyetine kavuştu.",
        }

        return {
            "total_epochs": epochs,
            "total_steps": total_steps,
            "lora_rank": lora_rank,
            "initial_loss": initial_loss,
            "final_loss": round(history[-1]["train_loss"], 4),
            "loss_reduction_pct": round(((initial_loss - history[-1]["train_loss"]) / initial_loss) * 100, 1),
            "training_history": history,
            "eval_comparison": eval_comparison,
        }
