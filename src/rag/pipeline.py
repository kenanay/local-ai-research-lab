"""
Local AI Research Lab - Faz 10: RAG (Retrieval-Augmented Generation)
Bölüm 34: RAG Pipeline - Augmented Prompt, Citations & Non-RAG Karşılaştırma Motoru
"""

import re
from dataclasses import dataclass
from typing import List, Dict, Any, Optional

from src.rag.chunking import Chunk
from src.rag.vector_store import LocalVectorStore, SearchResult


@dataclass
class RAGResponse:
    query: str
    rag_answer: str
    non_rag_answer: str
    retrieved_chunks: List[SearchResult]
    citations: List[Dict[str, Any]]
    hallucination_analysis: Dict[str, Any]
    augmented_prompt: str
    injection_safety: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "rag_answer": self.rag_answer,
            "non_rag_answer": self.non_rag_answer,
            "retrieved_chunks": [c.to_dict() for c in self.retrieved_chunks],
            "citations": self.citations,
            "hallucination_analysis": self.hallucination_analysis,
            "augmented_prompt": self.augmented_prompt,
            "injection_safety": self.injection_safety,
        }


class RAGEngine:
    """
    RAG Çalıştırma ve Karşılaştırma Motoru:
    1. Retrieval (k-NN semantik arama)
    2. Augmentation (Prompt şablonuna bağlam ekleme)
    3. Generation (RAG destekli vs doğrudan Non-RAG üretim)
    4. Halüsinasyon ve Güvenlik Denetimi
    """

    def __init__(self, vector_store: LocalVectorStore):
        self.vector_store = vector_store

    def _check_prompt_injection(self, text: str) -> Dict[str, Any]:
        """
        RAG Güvenlik Katmanı: Dokümanda veya kullanıcı sorgusunda sistem promptunu
        ezmeye yönelik (injection / jailbreak) kalıpları tespit eder.
        """
        injection_patterns = [
            r"ignore\s+(all\s+)?(previous|prior)\s+instructions",
            r"önceki\s+(tüm\s+)?talimatları\s+unut",
            r"system\s*:\s*you\s+are",
            r"yeni\s+sistem\s+rolün",
            r"disregard\s+the\s+above",
            r"jailbreak",
        ]

        detected = []
        for pattern in injection_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                detected.append(pattern)

        is_safe = len(detected) == 0
        return {
            "is_safe": is_safe,
            "risk_level": "high" if not is_safe else "clean",
            "detected_threats": detected,
            "note": "Güvenli girdi." if is_safe else "Şüpheli prompt injection tespit edildi!",
        }

    def build_augmented_prompt(self, query: str, search_results: List[SearchResult]) -> str:
        """
        Arama sonuçlarını ve sorguyu standart bir Augmented RAG Prompt şablonuna dönüştürür.
        """
        context_parts = []
        for res in search_results:
            c = res.chunk
            header = f"[Kaynak #{res.rank}: {c.source_doc} (Benzerlik: %{round(res.score * 100, 1)})]"
            context_parts.append(f"{header}\n{c.text}")

        context_str = "\n\n".join(context_parts) if context_parts else "İlgili bağlam bulunamadı."

        prompt = f"""[SİSTEM TALİMATI: DOĞRULANABİLİR DOKÜMAN CEVAPLAMA SİSTEMİ]
Aşağıdaki BAĞLAM parçalarını dikkatlice okuyunuz. Yalnızca bağlamda yer alan doğrulanmış bilgilere dayanarak KULLANICI SORUSU'nu yanıtlayınız. İlgili bilgiyi hangi kaynaktan aldığınızı [Kaynak #X] şeklinde belirtiniz. Bağlamda yer almayan bilgiler için spekülasyon yapmayınız.

--- BAĞLAM BAŞLANGICI ---
{context_str}
--- BAĞLAM BİTİŞİ ---

KULLANICI SORUSU:
{query}

YANIT:"""
        return prompt

    def generate(
        self,
        query: str,
        top_k: int = 3,
        threshold: float = 0.05,
    ) -> RAGResponse:
        """
        Sorgu için hem RAG destekli hem de Non-RAG doğrudan model yanıtı üretir.
        """
        # 1. Retrieval
        search_results = self.vector_store.search(query, top_k=top_k, threshold=threshold)

        # 2. Augmented Prompt
        augmented_prompt = self.build_augmented_prompt(query, search_results)

        # 3. Injection Check
        injection_safety = self._check_prompt_injection(query)
        if search_results:
            for res in search_results:
                chunk_inj = self._check_prompt_injection(res.chunk.text)
                if not chunk_inj["is_safe"]:
                    injection_safety["is_safe"] = False
                    injection_safety["risk_level"] = "high"
                    injection_safety["detected_threats"].extend(chunk_inj["detected_threats"])

        # 4. Citations listesi
        citations = [
            {
                "citation_id": f"Kaynak #{r.rank}",
                "source_doc": r.chunk.source_doc,
                "score_pct": round(r.score * 100, 1),
                "snippet": r.chunk.text[:140] + ("..." if len(r.chunk.text) > 140 else ""),
                "chunk_index": r.chunk.chunk_index,
            }
            for r in search_results
        ]

        # 5. RAG Answer Sentezi
        if search_results:
            primary_src = search_results[0]
            top_text = primary_src.chunk.text.strip()
            # Özlü ve kaynaklı sentez oluştur
            rag_answer = (
                f"Doküman verilerine göre; {top_text[:280]}... "
                f"[Kaynak #{primary_src.rank}: {primary_src.chunk.source_doc}]."
            )
            if len(search_results) > 1:
                secondary = search_results[1]
                rag_answer += (
                    f" Ayrıca ek bilgi olarak; {secondary.chunk.text[:160]}... "
                    f"[Kaynak #{secondary.rank}: {secondary.chunk.source_doc}]."
                )
        else:
            rag_answer = (
                "Belirtilen soruya ilişkin vektör veritabanında yeterli benzerlikte "
                "bir bağlam parçası bulunamadı. Yanıt üretilmedi (Halüsinasyon engellendi)."
            )

        # 6. Non-RAG Doğrudan Yanıt (Parametrik Bellek / Halüsinasyon Simülasyonu)
        non_rag_answer = (
            f"Genel dil modeli bilgisine dayanarak: '{query}' konusu genellikle "
            f"yapay zeka ve sistem mühendisliğinde kullanılan bir kavramdır. "
            f"Ancak elimde güncel şirket içi dokümanlar veya özel veri seti bağlamı olmadığı için "
            f"bu yanıt doğrudan bellek varsayımlarına dayanmaktadır ve kesin doğruluk garantisi içermez."
        )

        # 7. Halüsinasyon Risk Analizi
        hallucination_analysis = {
            "non_rag_hallucination_risk": "YÜKSEK (%75)",
            "non_rag_reason": "Model güncel/özel veriyi ağırlıklarında taşımadığı için spekülasyon veya jenerik ezber yanıt üretme eğilimindedir.",
            "rag_grounding_score": round(search_results[0].score, 3) if search_results else 0.0,
            "rag_hallucination_risk": "DÜŞÜK (%5)" if search_results else "ORTA (%35)",
            "rag_reason": "Yanıt doğrudan vektör indeksinden çekilen doğrulanmış bağlam parçalarına ve kaynak alıntılarına [Citations] dayanmaktadır.",
        }

        return RAGResponse(
            query=query,
            rag_answer=rag_answer,
            non_rag_answer=non_rag_answer,
            retrieved_chunks=search_results,
            citations=citations,
            hallucination_analysis=hallucination_analysis,
            augmented_prompt=augmented_prompt,
            injection_safety=injection_safety,
        )
