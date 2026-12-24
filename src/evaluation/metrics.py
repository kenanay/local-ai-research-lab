"""
Local AI Research Lab - Faz 9: Evaluation Lab & Model Karşılaştırma
Değerlendirme Metrikleri: Exact Match, Token F1, ROUGE-1/2, Jaccard, Perplexity, Top-K Accuracy.
"""

import re
import string
import math
from typing import Dict, List, Set, Tuple, Any, Optional
import numpy as np


def normalize_text(text: str) -> str:
    """
    Metin normalizasyonu: Küçük harfe çevirme, noktalama işaretlerini kaldırma ve fazla boşlukları temizleme.
    """
    text = text.lower()
    # Noktalama işaretlerini kaldır
    text = "".join(ch for ch in text if ch not in string.punctuation)
    # Birden fazla boşluğu teke indir
    text = re.sub(r"\s+", " ", text).strip()
    return text


def exact_match_score(prediction: str, target: str) -> float:
    """
    Exact Match (Tam Eşleşme) Skoru:
    Normalizasyon sonrası tahmin ve hedef metin birebir aynıysa 1.0, aksi halde 0.0 döner.
    """
    norm_pred = normalize_text(prediction)
    norm_tgt = normalize_text(target)
    return 1.0 if norm_pred == norm_tgt else 0.0


def f1_token_score(prediction: str, target: str) -> Dict[str, float]:
    """
    Token Düzeyinde Precision, Recall ve F1-Score:
        Precision = |Pred_Tokens intersect Tgt_Tokens| / |Pred_Tokens|
        Recall = |Pred_Tokens intersect Tgt_Tokens| / |Tgt_Tokens|
        F1 = 2 * (Precision * Recall) / (Precision + Recall)
    """
    pred_tokens = normalize_text(prediction).split()
    tgt_tokens = normalize_text(target).split()

    if not pred_tokens and not tgt_tokens:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if not pred_tokens or not tgt_tokens:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    # Token frekans sayımları
    from collections import Counter
    common = Counter(pred_tokens) & Counter(tgt_tokens)
    num_same = sum(common.values())

    if num_same == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    precision = float(num_same / len(pred_tokens))
    recall = float(num_same / len(tgt_tokens))
    f1 = float(2.0 * precision * recall / (precision + recall))

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4)
    }


def _get_ngrams(tokens: List[str], n: int) -> List[Tuple[str, ...]]:
    """Belirtilen n boyutu için ardışık n-gram demetlerini çıkarır."""
    return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def semantic_similarity_overlap(prediction: str, target: str) -> Dict[str, float]:
    """
    Semantik Çakışma ve ROUGE-1, ROUGE-2, Jaccard Benzerlik Skorları.
    """
    pred_tokens = normalize_text(prediction).split()
    tgt_tokens = normalize_text(target).split()

    if not pred_tokens or not tgt_tokens:
        return {"rouge_1": 0.0, "rouge_2": 0.0, "jaccard": 0.0}

    # 1. ROUGE-1 (Unigram Overlap)
    set_pred_1 = set(pred_tokens)
    set_tgt_1 = set(tgt_tokens)
    overlap_1 = len(set_pred_1 & set_tgt_1)
    rouge_1 = float(overlap_1 / len(set_tgt_1)) if set_tgt_1 else 0.0

    # 2. ROUGE-2 (Bigram Overlap)
    pred_bigrams = set(_get_ngrams(pred_tokens, 2))
    tgt_bigrams = set(_get_ngrams(tgt_tokens, 2))
    overlap_2 = len(pred_bigrams & tgt_bigrams)
    rouge_2 = float(overlap_2 / len(tgt_bigrams)) if tgt_bigrams else 0.0

    # 3. Jaccard Similarity (Intersection over Union)
    union_1 = len(set_pred_1 | set_tgt_1)
    jaccard = float(overlap_1 / union_1) if union_1 > 0 else 0.0

    return {
        "rouge_1": round(rouge_1, 4),
        "rouge_2": round(rouge_2, 4),
        "jaccard": round(jaccard, 4)
    }


def perplexity_score(loss: float) -> float:
    """
    Cross-Entropy kaybından Perplexity hesaplar: PPL = exp(Loss)
    """
    try:
        return float(round(math.exp(min(loss, 20.0)), 2))
    except OverflowError:
        return 999999.0


def top_k_accuracy(logits: np.ndarray, targets: np.ndarray, k: int = 5) -> Dict[str, float]:
    """
    Kelime dağarcığı logit matrisi üzerinden Top-1 ve Top-K doğruluk oranlarını hesaplar.
    
    Argümanlar:
        logits: (batch_size, vocab_size) veya (seq_len, vocab_size)
        targets: (batch_size,) veya (seq_len,)
    """
    if logits.ndim != 2:
        raise ValueError(f"Logits boyutu 2D olmalı, gelen: {logits.ndim}D")
    
    top1_preds = np.argmax(logits, axis=-1)
    top1_acc = float(np.mean(top1_preds == targets))

    topk_preds = np.argpartition(logits, -k, axis=-1)[:, -k:]
    # Target her satırdaki top-k içinde var mı?
    in_topk = [targets[i] in topk_preds[i] for i in range(len(targets))]
    topk_acc = float(np.mean(in_topk))

    return {
        "accuracy_top1": round(top1_acc, 4),
        "accuracy_topk": round(topk_acc, 4)
    }
