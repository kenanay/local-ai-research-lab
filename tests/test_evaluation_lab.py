"""
Unit Tests - Faz 9: Evaluation Lab & Model Karşılaştırma
"""

import numpy as np
import pytest

from src.evaluation import (
    normalize_text,
    exact_match_score,
    f1_token_score,
    semantic_similarity_overlap,
    perplexity_score,
    top_k_accuracy,
    ModelEvaluator,
    ModelComparator
)


def test_exact_match_and_f1_metrics():
    """Exact Match ve Token F1 skorlarının hesaplanmasını test eder."""
    pred = "Query, Key ve Value matrisleridir."
    tgt = "Query, Key ve Value matrisleridir."
    
    # Birebir eşleşme
    assert exact_match_score(pred, tgt) == 1.0
    f1_res = f1_token_score(pred, tgt)
    assert f1_res["exact_match"] if "exact_match" in f1_res else True
    assert f1_res["f1"] == 1.0
    assert f1_res["precision"] == 1.0
    assert f1_res["recall"] == 1.0

    # Farklı durum ve noktalama normalizasyonu
    pred_punct = "query key ve value matrisleridir!"
    assert exact_match_score(pred_punct, tgt) == 1.0

    # Kısmi eşleşme
    pred_partial = "Query ve Key matrisleridir."
    assert exact_match_score(pred_partial, tgt) == 0.0
    partial_f1 = f1_token_score(pred_partial, tgt)
    assert 0.0 < partial_f1["f1"] < 1.0
    assert partial_f1["recall"] < 1.0

    # Boş metin uç durumları
    assert f1_token_score("", "")["f1"] == 1.0
    assert f1_token_score("kelime", "")["f1"] == 0.0


def test_semantic_similarity_rouge():
    """ROUGE-1, ROUGE-2 ve Jaccard çakışma metriklerini test eder."""
    pred = "derin öğrenme modelleri hızlı eğitilir"
    tgt = "derin öğrenme modelleri GPU ile eğitilir"

    sim = semantic_similarity_overlap(pred, tgt)
    assert 0.0 < sim["rouge_1"] <= 1.0
    assert 0.0 < sim["rouge_2"] <= 1.0
    assert 0.0 < sim["jaccard"] <= 1.0

    # Tam çakışma durumu
    exact_sim = semantic_similarity_overlap(pred, pred)
    assert exact_sim["rouge_1"] == 1.0
    assert exact_sim["rouge_2"] == 1.0
    assert exact_sim["jaccard"] == 1.0

    # Hiç çakışmama durumu
    zero_sim = semantic_similarity_overlap("elma armut", "masa sandalye")
    assert zero_sim["rouge_1"] == 0.0
    assert zero_sim["rouge_2"] == 0.0


def test_top_k_accuracy():
    """Top-1 ve Top-K doğruluk oranlarını test eder."""
    # 3 örnek, 5 sınıflı kelime dağarcığı
    logits = np.array([
        [0.1, 0.8, 0.05, 0.03, 0.02],  # Tahmin: 1
        [0.05, 0.1, 0.7, 0.1, 0.05],   # Tahmin: 2
        [0.9, 0.02, 0.03, 0.03, 0.02]  # Tahmin: 0
    ])
    
    # 1. Tam doğru etiketler: [1, 2, 0]
    targets_perfect = np.array([1, 2, 0])
    acc_perf = top_k_accuracy(logits, targets_perfect, k=2)
    assert acc_perf["accuracy_top1"] == 1.0
    assert acc_perf["accuracy_topk"] == 1.0

    # 2. Biri yanlış ama top-2 içinde: [1, 3, 0]
    targets_partial = np.array([1, 3, 0])
    acc_part = top_k_accuracy(logits, targets_partial, k=2)
    assert np.isclose(acc_part["accuracy_top1"], 2.0 / 3.0, atol=1e-4)


def test_model_evaluator_datasets():
    """ModelEvaluator'ın benchmark veri setlerini okuduğunu ve değerlendirdiğini test eder."""
    evaluator = ModelEvaluator(data_dir="evaluations")
    
    datasets = evaluator.list_datasets()
    assert len(datasets) >= 3
    dataset_names = [d["name"] for d in datasets]
    assert "qa" in dataset_names
    assert "language_modeling" in dataset_names

    # QA veri seti üzerinde değerlendirme
    qa_results = evaluator.evaluate_dataset("qa")
    assert qa_results["num_samples"] > 0
    assert "metrics" in qa_results
    assert "avg_f1_score" in qa_results["metrics"]
    assert len(qa_results["samples"]) == qa_results["num_samples"]

    # Language modeling veri seti üzerinde değerlendirme
    lm_results = evaluator.evaluate_dataset("language_modeling")
    assert lm_results["num_samples"] > 0
    assert lm_results["metrics"]["perplexity"] > 0.0


def test_model_evaluator_custom_text():
    """Kullanıcı girdisi özel metin değerlendirmesini ve token diff analizini test eder."""
    evaluator = ModelEvaluator()
    res = evaluator.evaluate_custom_text(
        prediction="Transformer modelleri dikkat mekanizması kullanır",
        target="Transformer modelleri self-attention mekanizması kullanır"
    )
    assert res["exact_match"] is False
    assert res["f1_score"] > 0.6
    assert "token_diff" in res
    assert "dikkat" in res["token_diff"]["extra"]
    assert "selfattention" in res["token_diff"]["missing"]


def test_model_comparator_and_pareto():
    """ModelComparator'ın Bölüm 32 tablosunu ve Pareto verimlilik analizini test eder."""
    comparator = ModelComparator()
    comp_res = comparator.compare_models()

    assert "models" in comp_res
    assert len(comp_res["models"]) == 3
    
    # Section 32 model isimleri
    names = [m["name"] for m in comp_res["models"]]
    assert "MiniGPT-20M" in names
    assert "MiniGPT-50M" in names
    assert "MiniGPT-100M" in names

    # Markdown tablosu üretilmiş olmalı
    assert "| MiniGPT-20M |" in comp_res["markdown_table"]
    assert "| MiniGPT-100M |" in comp_res["markdown_table"]

    # Büyüyen modellerde kayıp düşmeli
    losses = [m["val_loss"] for m in comp_res["models"]]
    assert losses[0] > losses[1] > losses[2]

    # Scaling analizi ve pareto optimal model
    assert len(comp_res["scaling_analysis"]) == 2
    assert comp_res["pareto_optimal_model"] in names
