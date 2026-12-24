"""
Faz 3 - BPE Tokenizer ve Tokenizer Karşılaştırması Birim Testleri
"""

import tempfile
import pytest
from pathlib import Path

from src.tokenizer.bpe import BPETokenizer
from src.tokenizer.comparison import TokenizerComparison


def test_bpe_training_and_encoding():
    corpus = [
        "küçük dil modelleri derin öğrenme ile eğitilir.",
        "dil modelleri transformer bloklarından oluşur.",
        "öğrenme süreci kayıp fonksiyonu optimizasyonudur."
    ]
    
    tokenizer = BPETokenizer()
    train_stats = tokenizer.train(corpus, target_vocab_size=100, min_freq=1)
    
    assert train_stats["merges_count"] > 0
    assert train_stats["final_vocab_size"] > len(BPETokenizer.SPECIAL_TOKENS)
    
    # Encode test
    text = "dil modelleri"
    token_ids = tokenizer.encode(text, add_special_tokens=True)
    assert len(token_ids) > 2
    assert token_ids[0] == tokenizer.bos_token_id
    assert token_ids[-1] == tokenizer.eos_token_id
    
    # Decode test
    decoded = tokenizer.decode(token_ids, skip_special_tokens=True)
    assert "dil modelleri" in decoded


def test_bpe_save_and_load():
    with tempfile.TemporaryDirectory() as tmpdir:
        corpus = ["yapay zeka sistemleri", "sistemleri derin öğrenme"]
        tok = BPETokenizer()
        tok.train(corpus, target_vocab_size=50, min_freq=1)
        
        save_paths = tok.save(tmpdir)
        assert Path(save_paths["vocab_path"]).exists()
        assert Path(save_paths["merges_path"]).exists()
        
        # Yeni instance ile yükle
        loaded_tok = BPETokenizer()
        loaded_tok.load(tmpdir)
        
        assert len(loaded_tok.vocab) == len(tok.vocab)
        assert loaded_tok.encode("yapay") == tok.encode("yapay")


def test_tokenizer_comparison():
    text = "Attention is all you need makalesi yapay zeka alanında devrimsel bir etki yarattı."
    result = TokenizerComparison.compare(text)
    
    assert result["character_count"] == len(text)
    assert len(result["paradigms"]) == 3
    assert result["paradigms"][0]["name"].startswith("Karakter")
    assert result["paradigms"][1]["name"].startswith("Kelime")
    assert result["paradigms"][2]["name"].startswith("Alt Kelime")
    assert "attention_comparison" in result
    assert result["paradigms"][0]["attention_matrix_cells"] > result["paradigms"][2]["attention_matrix_cells"]


def test_bpe_pipeline_and_trace():
    corpus = ["yapay zeka modelleri eğitilir"]
    tok = BPETokenizer()
    tok.train(corpus, target_vocab_size=60, min_freq=1)

    pipeline = tok.encode_with_pipeline("yapay zeka")
    assert pipeline["token_count"] > 0
    assert pipeline["char_count"] == len("yapay zeka")
    assert pipeline["tokens_per_word"] >= 1.0
    assert "decoded_verification" in pipeline

    stats = tok.get_vocab_stats()
    assert stats["total_vocab_size"] == len(tok.vocab)
    assert "longest_tokens" in stats

    history = tok.trace_merge_steps("yapay")
    assert len(history) >= 1
    assert history[0]["rule"].startswith("Karakter")

