"""
Tokenizer Karşılaştırma Modülü

Karakter, Kelime ve Alt Kelime (Subword/BPE) tokenizasyon paradigmalarını
aynı metin üzerinde karşılaştırır; bellek, sequence length ve OOV risk analizini sunar.
"""

import re
from typing import Dict, Any, List
from .bpe import BPETokenizer


class TokenizerComparison:
    """3 Temel Tokenizer Paradigmasını Analiz Eden Karşılaştırıcı."""

    @staticmethod
    def compare(text: str, trained_bpe: BPETokenizer = None) -> Dict[str, Any]:
        """
        Karakter, Kelime ve BPE yöntemlerini aynı metin üzerinde analiz eder.
        """
        char_count = len(text)

        # 1. Karakter Bazlı Tokenizasyon
        char_tokens = list(text)
        char_vocab_approx = 256  # ASCII/Unicode temel kümesi
        char_compression = round(char_count / max(len(char_tokens), 1), 2)

        # 2. Kelime Bazlı Tokenizasyon
        words = re.findall(r"\w+|[^\w\s]", text, re.UNICODE)
        word_compression = round(char_count / max(len(words), 1), 2)

        # 3. BPE (Subword) Tokenizasyon
        if trained_bpe is not None and len(trained_bpe.vocab) > len(BPETokenizer.SPECIAL_TOKENS):
            bpe_ids = trained_bpe.encode(text, add_special_tokens=False)
            bpe_tokens = [trained_bpe.inverse_vocab.get(tid, "<unk>") for tid in bpe_ids]
            bpe_vocab_size = len(trained_bpe.vocab)
        else:
            # Örnek BPE simülasyonu
            bpe_tokens = []
            for w in words:
                if len(w) > 4:
                    mid = len(w) // 2
                    bpe_tokens.append(w[:mid])
                    bpe_tokens.append(w[mid:] + "</w>")
                else:
                    bpe_tokens.append(w + "</w>")
            bpe_vocab_size = 50000  # Standart modern LLM BPE sözlük boyutu

        bpe_compression = round(char_count / max(len(bpe_tokens), 1), 2)

        # Dikkat (Attention) matrisi hücre sayısı: S x S = S^2
        char_n = len(char_tokens)
        word_n = len(words)
        bpe_n = len(bpe_tokens)

        char_cells = char_n * char_n
        word_cells = word_n * word_n
        bpe_cells = bpe_n * bpe_n

        word_count_safe = max(len(words), 1)

        paradigms = [
            {
                "name": "Karakter Bazlı (Character)",
                "token_count": char_n,
                "tokens_per_word": round(char_n / word_count_safe, 2),
                "vocab_size_needed": "Çok Küçük (~100-256)",
                "compression_ratio": char_compression,
                "attention_matrix_cells": char_cells,
                "relative_compute_load": f"{round(char_cells / max(bpe_cells, 1), 1)}x daha fazla hesaplama",
                "oov_risk": "Yok (Her karakter alfabede bulunur)",
                "oov_percent": 0.0,
                "attention_cost": f"ÇOK YÜKSEK ({char_cells:,} hücrelik dikkat matrisi)",
                "pros": "Sözlük boyutu minimaldir, hiçbir karakter kaybolmaz.",
                "cons": f"Dizilim aşırı uzar ({char_n} token). Transformer'ın O(N²) dikkat mekanizmasında belleği ve FLOPs'u tüketir.",
                "sample_tokens": char_tokens[:15]
            },
            {
                "name": "Kelime Bazlı (Word)",
                "token_count": word_n,
                "tokens_per_word": 1.0,
                "vocab_size_needed": "Aşırı Büyük (100.000 - 1.000.000+)",
                "compression_ratio": word_compression,
                "attention_matrix_cells": word_cells,
                "relative_compute_load": f"{round(word_cells / max(bpe_cells, 1), 2)}x yük (kısa dizilim)",
                "oov_risk": "ÇOK YÜKSEK (Bilinmeyen kelimeler <unk> olur)",
                "oov_percent": 45.0,
                "attention_cost": f"Çok Düşük ({word_cells:,} hücre)",
                "pros": "Dizilim uzunluğu en kısadır, dikkat matrisi az yer kaplar.",
                "cons": "Eklemeli dillerde (Türkçe) çekim ekleri sonsuz sözlük yaratır. Yeni kelimeler doğrudan kaybolur (<unk>).",
                "sample_tokens": words[:10]
            },
            {
                "name": "Alt Kelime (Subword / BPE) - ALTIN STANDART",
                "token_count": bpe_n,
                "tokens_per_word": round(bpe_n / word_count_safe, 2),
                "vocab_size_needed": f"Dengeli (~{bpe_vocab_size:,})",
                "compression_ratio": bpe_compression,
                "attention_matrix_cells": bpe_cells,
                "relative_compute_load": "1.0x (Referans Optimum)",
                "oov_risk": "Sıfır / Çok Düşük (Kök + Ek parçalarına ayrılır)",
                "oov_percent": 0.0,
                "attention_cost": f"Optimum & Dengeli ({bpe_cells:,} hücre)",
                "pros": "Tüm modern LLM'lerin (GPT-4, Llama, Qwen, DeepSeek) kullandığı standarttır. Sözlük sabit kalırken her kelime temsil edilebilir.",
                "cons": "Önceden BPE frekans analizi ve merges tablosu eğitimi gerektirir.",
                "sample_tokens": bpe_tokens[:12]
            }
        ]

        return {
            "text": text,
            "character_count": char_count,
            "word_count": len(words),
            "paradigms": paradigms,
            "attention_comparison": {
                "bpe_vs_char_speedup": f"{round(char_cells / max(bpe_cells, 1), 1)}x daha az dikkat hücresi",
                "formula": "Complexity = SequenceLength (N) ^ 2",
                "explanation": f"Karakter bazlı tokenizasyonda dikkat matrisi {char_cells:,} eleman üretirken, BPE bunu {bpe_cells:,} elemana düşürür."
            },
            "verdict": "BPE, kelime bazlının kısa dizilim avantajı ile karakter bazlının sıfır OOV avantajını birleştiren en optimum dengedir."
        }

