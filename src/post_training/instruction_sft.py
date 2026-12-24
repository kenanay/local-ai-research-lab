"""
Instruction Tuning & Supervised Fine-Tuning (SFT) Lab (Bölüm 101)
Implements Chat formatting (ChatML, Llama-3, Alpaca), Tokenization Loss Masking (labels=-100),
and SFT Training Dynamics with token efficiency metrics.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Tuple


@dataclass
class ChatTurn:
    role: str  # "system", "user", "assistant"
    content: str


CHAT_TEMPLATES: Dict[str, Dict[str, str]] = {
    "chatml": {
        "name": "ChatML (OpenAI / Qwen / Mistral format)",
        "bos": "",
        "eos": "<|im_end|>",
        "prefix": "<|im_start|>{role}\n{content}<|im_end|>\n",
        "assistant_prompt": "<|im_start|>assistant\n",
    },
    "llama3": {
        "name": "Llama 3 Instruct Format",
        "bos": "<|begin_of_text|>",
        "eos": "<|eot_id|>",
        "prefix": "<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>",
        "assistant_prompt": "<|start_header_id|>assistant<|end_header_id|>\n\n",
    },
    "alpaca": {
        "name": "Alpaca Classic Format",
        "bos": "",
        "eos": "</s>",
        "prefix": "### {role}:\n{content}\n\n",
        "assistant_prompt": "### Response:\n",
    },
}


class InstructionSFTLab:
    """
    Simulates Chat formatting, token segmentation, and loss masking for SFT.
    In modern LLM instruction tuning, backpropagation is ONLY applied to the
    assistant's response tokens (labels = -100 for system & user tokens).
    """

    @staticmethod
    def format_conversation(
        turns: List[ChatTurn],
        template_name: str = "chatml",
    ) -> str:
        """
        Formats a multi-turn conversation into a single raw prompt string.
        """
        tmpl = CHAT_TEMPLATES.get(template_name, CHAT_TEMPLATES["chatml"])
        formatted_text = tmpl.get("bos", "")

        for turn in turns:
            role_str = turn.role
            if template_name == "alpaca":
                role_str = "Instruction" if turn.role in ["user", "system"] else "Response"
            formatted_text += tmpl["prefix"].format(role=role_str, content=turn.content)

        return formatted_text

    @staticmethod
    def simulate_tokenization_and_masking(
        turns: List[ChatTurn],
        template_name: str = "chatml",
    ) -> Dict[str, Any]:
        """
        Simulates subword tokenization and generates input_ids along with labels.
        Labels for system and user tokens are set to -100 (PyTorch CrossEntropyLoss ignore_index).
        Labels for assistant tokens match the token_id so they receive gradients.
        """
        tmpl = CHAT_TEMPLATES.get(template_name, CHAT_TEMPLATES["chatml"])

        token_stream = []
        token_counter = 1000  # simulated base token id

        for turn in turns:
            role_header = f"<|{turn.role}|>"
            role_tokens = [token_counter + i for i in range(len(role_header.split()))]
            token_counter += len(role_tokens)

            # Subword simulation: roughly 1.3 tokens per word
            words = turn.content.split()
            content_tokens = []
            for w in words:
                subwords = max(1, int(len(w) / 4) + 1)
                for _ in range(subwords):
                    content_tokens.append(token_counter)
                    token_counter += 1

            eos_token = [token_counter]
            token_counter += 1

            all_turn_tokens = role_tokens + content_tokens + eos_token

            # Determine masking
            is_assistant = (turn.role == "assistant")
            labels = all_turn_tokens if is_assistant else [-100] * len(all_turn_tokens)

            token_stream.append({
                "role": turn.role,
                "token_count": len(all_turn_tokens),
                "is_supervised": is_assistant,
                "tokens_preview": all_turn_tokens[:8] + (["..."] if len(all_turn_tokens) > 8 else []),
                "labels_preview": labels[:8] + (["..."] if len(labels) > 8 else []),
                "text_snippet": turn.content[:60] + ("..." if len(turn.content) > 60 else ""),
            })

        total_tokens = sum(t["token_count"] for t in token_stream)
        supervised_tokens = sum(t["token_count"] for t in token_stream if t["is_supervised"])
        masked_tokens = total_tokens - supervised_tokens
        efficiency_pct = (supervised_tokens / max(1, total_tokens)) * 100.0

        full_raw_text = InstructionSFTLab.format_conversation(turns, template_name)

        return {
            "template_used": template_name,
            "template_info": tmpl["name"],
            "formatted_raw_text": full_raw_text,
            "token_stream": token_stream,
            "statistics": {
                "total_tokens": total_tokens,
                "masked_prompt_tokens": masked_tokens,
                "supervised_assistant_tokens": supervised_tokens,
                "loss_computation_efficiency_pct": round(efficiency_pct, 2),
                "ignore_index_used": -100,
            },
            "pedagogical_note": (
                "Loss Masking (labels=-100) ensures the model does not waste capacity learning to predict the user's prompt. "
                "The loss is only computed on the assistant tokens, including the EOS token which teaches the model "
                "when to cease generation and avoid infinite looping."
            ),
        }

    @staticmethod
    def simulate_sft_step(
        batch_size: int = 4,
        seq_len: int = 512,
        supervised_ratio: float = 0.45,
        step: int = 100,
        initial_loss: float = 3.20,
    ) -> Dict[str, Any]:
        """
        Simulates an individual SFT gradient update step.
        """
        import math
        total_tokens = batch_size * seq_len
        active_tokens = int(total_tokens * supervised_ratio)

        # Smooth exponential loss decay
        current_loss = 0.85 + (initial_loss - 0.85) * math.exp(-0.015 * step)
        grad_norm = max(0.2, 2.5 * math.exp(-0.012 * step))

        return {
            "step": step,
            "batch_size": batch_size,
            "seq_len": seq_len,
            "total_tokens_in_batch": total_tokens,
            "active_loss_tokens": active_tokens,
            "masked_tokens": total_tokens - active_tokens,
            "loss": round(current_loss, 4),
            "perplexity": round(math.exp(current_loss), 2),
            "gradient_norm": round(grad_norm, 3),
            "effective_throughput_tok_per_sec": active_tokens * 18,
        }
