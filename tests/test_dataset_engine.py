"""
Faz 2 - Dataset Engine, Cleaning, PII ve Deduplication Birim Testleri
"""

import tempfile
import pytest

from src.cleaning.cleaner import TextCleaner
from src.pii.redactor import PIIRedactor
from src.deduplication.dedup import Deduplicator
from src.dataset.engine import DatasetEngine
from src.dataset.compiler import DatasetCompiler


def test_text_cleaner():
    cleaner = TextCleaner()
    dirty = "<div><h1>Başlık</h1>   Çoklu    boşluklar \x00 ve satırlar.\n\n\n\nAlt satır.</div>"
    cleaned, stats = cleaner.clean(dirty)
    
    assert "<div>" not in cleaned
    assert "Başlık" in cleaned
    assert "\x00" not in cleaned
    assert stats["is_modified"] is True
    assert stats["removed_characters"] > 0


def test_pii_redactor():
    redactor = PIIRedactor()
    text = "İletişim: test@ornek.com, tel: 05321234567, TCKN: 12345678901, IP: 192.168.1.1"
    redacted, stats = redactor.redact(text)
    
    assert "[EMAIL_MASKED]" in redacted
    assert "test@ornek.com" not in redacted
    assert "[PHONE_MASKED]" in redacted
    assert "[TCKN_MASKED]" in redacted
    assert "[IP_MASKED]" in redacted
    assert stats["detected_count"] == 4


def test_deduplicator():
    dedup = Deduplicator(similarity_threshold=0.65)
    docs = [
        {"id": "1", "text": "Transformer modelleri self-attention mekanizması ile çalışır."},
        {"id": "2", "text": "Transformer modelleri self-attention mekanizması ile çalışır."},  # Exact
        {"id": "3", "text": "Transformer modelleri self attention mekanizması ile çalışmaktadır."},  # Near
        {"id": "4", "text": "Tamamen farklı bir veri kümesi ve konudur."}  # Unique
    ]
    unique, stats = dedup.deduplicate(docs, text_key="text")
    
    assert len(unique) == 2
    assert stats["removed_count"] == 2


def test_dataset_engine_and_compiler():
    with tempfile.TemporaryDirectory() as tmpdir:
        engine = DatasetEngine(data_root=tmpdir)
        compiler = DatasetCompiler(data_root=tmpdir)

        sample_raw = [
            {"id": "RAW-1", "filename": "doc1.txt", "text": "<p>E-posta test@mail.com ile iletişime geçin.</p>"},
            {"id": "RAW-2", "filename": "doc2.txt", "text": "E-posta test@mail.com ile iletişime geçin."},  # Yakın kopya
            {"id": "RAW-3", "filename": "doc3.txt", "text": "Büyük dil modelleri optimizasyon ile eğitilir."},
            {"id": "RAW-4", "filename": "doc4.txt", "text": "Attention is all you need makalesi devrim yarattı."}
        ]

        result = engine.build_canonical_dataset(raw_items=sample_raw, redact_pii=True, deduplicate=True)
        assert result["status"] == "success"
        assert result["canonical_samples"] >= 3
        assert result["pii_redacted_count"] >= 1

        # Splits test
        split_result = compiler.compile_splits(train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, seed=42)
        assert split_result["status"] == "success"
        assert split_result["train_count"] >= 1
        assert split_result["val_count"] >= 1
