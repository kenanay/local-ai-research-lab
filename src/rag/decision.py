"""
Local AI Research Lab - Faz 10: RAG (Retrieval-Augmented Generation)
Bölüm 74: RAG ve Fine-Tuning Karar Sistemi (Decision Engine)
"""

from typing import Dict, Any, List


class RAGDecisionAdvisor:
    """
    Bölüm 74 RAG vs Fine-Tuning vs Pretraining vs SQL Karar Motoru:
    Kullanıcının problem tanımına ve veri özelliklerine göre en optimize AI mimarisini önerir.
    """

    @classmethod
    def advise(
        cls,
        data_frequency: str = "daily",  # 'daily', 'static', 'streaming', 'monthly'
        primary_goal: str = "factual_qa",  # 'factual_qa', 'style_tone', 'tabular_math', 'new_language'
        data_type: str = "unstructured_text",  # 'unstructured_text', 'structured_table', 'code_repo'
        compute_budget: str = "low",  # 'low', 'medium', 'high'
    ) -> Dict[str, Any]:
        """
        Kural ve mantık tabanlı karar çıkarımı.
        """
        scores = {
            "RAG": 0,
            "Fine-Tuning (LoRA / SFT)": 0,
            "Pretraining": 0,
            "SQL / DuckDB Agent": 0,
        }
        reasons: List[str] = []

        # 1. Veri Tipi Analizi
        if data_type == "structured_table":
            scores["SQL / DuckDB Agent"] += 50
            reasons.append("Tablosal ve ilişkisel veriler RAG vektör uzayına zorlanmamalıdır; deterministik SQL / DuckDB ile hesaplanmalıdır.")
        else:
            scores["RAG"] += 20
            scores["Fine-Tuning (LoRA / SFT)"] += 10

        # 2. Veri Değişim Sıklığı Analizi
        if data_frequency in ["daily", "streaming"]:
            scores["RAG"] += 45
            reasons.append("Veri sık güncelleniyor (günlük/canlı). Sürekli model eğitmek maliyetli ve gereksizdir; RAG indeksi anında güncellenebilir.")
        elif data_frequency == "static":
            scores["Fine-Tuning (LoRA / SFT)"] += 25
            scores["RAG"] += 15
            reasons.append("Veri statik olduğundan hem RAG hem de hafif LoRA fine-tuning uygulanabilir.")

        # 3. Temel Amaç Analizi
        if primary_goal == "factual_qa":
            scores["RAG"] += 35
            reasons.append("Olgusal soru-cevap (Fact Retrieval) için kaynağa dayalı alıntı (citation) sunan RAG, halüsinasyonu en aza indirir.")
        elif primary_goal == "style_tone":
            scores["Fine-Tuning (LoRA / SFT)"] += 50
            reasons.append("Belirli bir üslup, persona veya katı JSON çıktı formatı öğretilecekse SFT / LoRA doğru tercihtir.")
        elif primary_goal == "new_language":
            scores["Pretraining"] += 60
            reasons.append("Sıfırdan bir dil yapısı veya alfabe kazandırılacaksa temel Pretraining kaçınılmazdır.")
        elif primary_goal == "tabular_math":
            scores["SQL / DuckDB Agent"] += 40
            reasons.append("Sayısal toplam, ortalama ve filtreleme hesaplamalarında LLM'ler hata yapabilir; analitik SQL motoru şarttır.")

        # 4. Donanım / Bütçe Kısıtı
        if compute_budget == "low":
            scores["RAG"] += 15
            scores["SQL / DuckDB Agent"] += 10
            scores["Pretraining"] -= 30
            reasons.append("Düşük bütçede tek bir Mac veya CPU yeterli olduğundan RAG ve SQL motorları en verimli çözümdür.")
        elif compute_budget == "high":
            scores["Fine-Tuning (LoRA / SFT)"] += 10
            scores["Pretraining"] += 15

        # Kazanan stratejiyi belirle
        recommended_strategy = max(scores, key=lambda k: scores[k])
        total_score = max(1, sum(max(0, v) for v in scores.values()))
        confidence_pct = round((scores[recommended_strategy] / total_score) * 100, 1)

        # Karşılaştırma matrisi
        comparison_matrix = [
            {
                "mimari": "RAG (Retrieval-Augmented)",
                "guclu_yan": "Anında güncellenebilirlik, sıfır eğitim maliyeti, kaynak referansı ve doğrulanabilirlik.",
                "zayif_yan": "Bağlam penceresi (context window) kısıtı ve chunking kalitesine bağımlılık.",
                "ideal_kullanim": "Şirket içi dokümanlar, dinamik veri, kılavuzlar ve müşteri desteği.",
            },
            {
                "mimari": "Fine-Tuning (LoRA / SFT)",
                "guclu_yan": "Kalıcı üslup, terminoloji uyumu, hızlı tek-adım inferans ve format tutarlılığı.",
                "zayif_yan": "Eğitim GPU maliyeti, katastrofik unutma riski ve yeni bilgiyi öğrenmek için yeniden eğitim.",
                "ideal_kullanim": "Tıbbi/Hukuki üslup, kod üretimi, özel JSON şemaları ve sınıflandırma.",
            },
            {
                "mimari": "SQL / DuckDB Agent",
                "guclu_yan": "Matematiksel ve analitik kesinlik (%100 doğru toplam/ortalama), sıfır halüsinasyon.",
                "zayif_yan": "Doğal dildeki serbest anlamsal ilişkileri ve metinsel nüansları kapsamaz.",
                "ideal_kullanim": "CSV, XLSX, veritabanı tabloları ve finansal raporlar.",
            },
            {
                "mimari": "Pretraining (Sıfırdan)",
                "guclu_yan": "Temel dilbilgisi, mantık ve genel dünya bilgisinin kökten inşası.",
                "zayif_yan": "Devasa compute bütçesi (Cluster GPU'lar) ve haftalarca süren eğitim.",
                "ideal_kullanim": "Yeni bir temel model ailesi üretimi.",
            },
        ]

        return {
            "recommended_strategy": recommended_strategy,
            "confidence_pct": confidence_pct,
            "scores": scores,
            "reasons": reasons,
            "comparison_matrix": comparison_matrix,
        }
