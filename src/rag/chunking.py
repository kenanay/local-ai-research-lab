"""
Local AI Research Lab - Faz 10: RAG (Retrieval-Augmented Generation)
Bölüm 35: Chunking Lab - Belge Parçalama ve Strateji Motoru
"""

import re
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional


@dataclass
class Chunk:
    id: str
    text: str
    source_doc: str
    chunk_index: int
    start_char: int
    end_char: int
    token_count: int
    strategy: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "source_doc": self.source_doc,
            "chunk_index": self.chunk_index,
            "start_char": self.start_char,
            "end_char": self.end_char,
            "token_count": self.token_count,
            "strategy": self.strategy,
            "metadata": self.metadata,
        }


def count_tokens_approx(text: str) -> int:
    """
    Hızlı yaklaşık token sayımı (ortalama 1 kelime ~ 1.3 token veya boşluk ayırıcı).
    """
    words = text.split()
    return max(1, int(len(words) * 1.3)) if words else 0


class BaseChunker:
    """Temel Parçalayıcı Arayüzü"""

    def chunk(
        self,
        text: str,
        chunk_size: int = 256,
        chunk_overlap: int = 32,
        source_doc: str = "document.txt",
        **kwargs: Any,
    ) -> List[Chunk]:
        raise NotImplementedError


class FixedTokenChunker(BaseChunker):
    """
    Sabit Boyutlu Parçalama (Fixed Character/Word Chunking):
    Metni sabit aralıklarla (chunk_size) ve kayan pencere örtüşmesiyle (chunk_overlap) dilimler.
    """

    def chunk(
        self,
        text: str,
        chunk_size: int = 256,
        chunk_overlap: int = 32,
        source_doc: str = "document.txt",
        **kwargs: Any,
    ) -> List[Chunk]:
        clean_text = text.strip()
        if not clean_text:
            return []

        if chunk_size <= chunk_overlap:
            chunk_overlap = max(0, chunk_size // 4)

        step = max(1, chunk_size - chunk_overlap)
        chunks: List[Chunk] = []
        text_len = len(clean_text)
        idx = 0
        start = 0

        while start < text_len:
            end = min(text_len, start + chunk_size)
            chunk_content = clean_text[start:end]

            chunks.append(
                Chunk(
                    id=f"{source_doc}_chunk_{idx}",
                    text=chunk_content,
                    source_doc=source_doc,
                    chunk_index=idx,
                    start_char=start,
                    end_char=end,
                    token_count=count_tokens_approx(chunk_content),
                    strategy="fixed",
                    metadata={"overlap_applied": chunk_overlap if idx > 0 else 0},
                )
            )

            idx += 1
            start += step
            if end >= text_len:
                break

        return chunks


class SentenceChunker(BaseChunker):
    """
    Cümle Tabanlı Parçalama (Sentence-Based Chunking):
    Cümleleri (.!?\\n) ortadan bölmeden, belirlenen chunk_size'a kadar birleştirir.
    """

    def chunk(
        self,
        text: str,
        chunk_size: int = 256,
        chunk_overlap: int = 32,
        source_doc: str = "document.txt",
        **kwargs: Any,
    ) -> List[Chunk]:
        clean_text = text.strip()
        if not clean_text:
            return []

        # Cümleleri ve noktalama işaretlerini ayır
        sentence_patterns = re.split(r"(?<=[.!?])\s+|\n+", clean_text)
        sentences = [s.strip() for s in sentence_patterns if s.strip()]

        if not sentences:
            return [
                Chunk(
                    id=f"{source_doc}_chunk_0",
                    text=clean_text,
                    source_doc=source_doc,
                    chunk_index=0,
                    start_char=0,
                    end_char=len(clean_text),
                    token_count=count_tokens_approx(clean_text),
                    strategy="sentence",
                )
            ]

        chunks: List[Chunk] = []
        current_sentences: List[str] = []
        current_len = 0
        idx = 0
        char_cursor = 0

        for sent in sentences:
            sent_len = len(sent)
            # Eğer mevcut cümleyi eklediğimizde limit aşılıyorsa ve en az 1 cümle varsa yeni chunk aç
            if current_sentences and (current_len + sent_len + 1 > chunk_size):
                chunk_str = " ".join(current_sentences)
                start_c = clean_text.find(current_sentences[0], char_cursor)
                if start_c == -1:
                    start_c = char_cursor
                end_c = start_c + len(chunk_str)
                char_cursor = max(char_cursor, start_c)

                chunks.append(
                    Chunk(
                        id=f"{source_doc}_chunk_{idx}",
                        text=chunk_str,
                        source_doc=source_doc,
                        chunk_index=idx,
                        start_char=start_c,
                        end_char=end_c,
                        token_count=count_tokens_approx(chunk_str),
                        strategy="sentence",
                        metadata={"sentence_count": len(current_sentences)},
                    )
                )
                idx += 1

                # Overlap için son 1 cümleyi taşı
                if chunk_overlap > 0 and len(current_sentences) > 1:
                    overlap_sent = current_sentences[-1]
                    current_sentences = [overlap_sent, sent]
                    current_len = len(overlap_sent) + sent_len + 1
                else:
                    current_sentences = [sent]
                    current_len = sent_len
            else:
                current_sentences.append(sent)
                current_len += sent_len + 1

        if current_sentences:
            chunk_str = " ".join(current_sentences)
            start_c = clean_text.find(current_sentences[0], char_cursor)
            if start_c == -1:
                start_c = char_cursor
            end_c = start_c + len(chunk_str)

            chunks.append(
                Chunk(
                    id=f"{source_doc}_chunk_{idx}",
                    text=chunk_str,
                    source_doc=source_doc,
                    chunk_index=idx,
                    start_char=start_c,
                    end_char=end_c,
                    token_count=count_tokens_approx(chunk_str),
                    strategy="sentence",
                    metadata={"sentence_count": len(current_sentences)},
                )
            )

        return chunks


class ParagraphChunker(BaseChunker):
    """
    Paragraf Tabanlı Parçalama (Paragraph-Based Chunking):
    Çift satır sonu (\\n\\n) ile ayrılan paragrafları semantik bütünlüğü koruyarak dilimler.
    """

    def chunk(
        self,
        text: str,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        source_doc: str = "document.txt",
        **kwargs: Any,
    ) -> List[Chunk]:
        clean_text = text.strip()
        if not clean_text:
            return []

        raw_paras = [p.strip() for p in re.split(r"\n\s*\n", clean_text) if p.strip()]
        if not raw_paras:
            raw_paras = [clean_text]

        chunks: List[Chunk] = []
        current_paras: List[str] = []
        current_len = 0
        idx = 0
        char_cursor = 0

        for para in raw_paras:
            para_len = len(para)
            if current_paras and (current_len + para_len + 2 > chunk_size):
                chunk_str = "\n\n".join(current_paras)
                start_c = clean_text.find(current_paras[0], char_cursor)
                if start_c == -1:
                    start_c = char_cursor
                end_c = start_c + len(chunk_str)
                char_cursor = max(char_cursor, start_c)

                chunks.append(
                    Chunk(
                        id=f"{source_doc}_chunk_{idx}",
                        text=chunk_str,
                        source_doc=source_doc,
                        chunk_index=idx,
                        start_char=start_c,
                        end_char=end_c,
                        token_count=count_tokens_approx(chunk_str),
                        strategy="paragraph",
                        metadata={"paragraph_count": len(current_paras)},
                    )
                )
                idx += 1
                current_paras = [para]
                current_len = para_len
            else:
                current_paras.append(para)
                current_len += para_len + 2

        if current_paras:
            chunk_str = "\n\n".join(current_paras)
            start_c = clean_text.find(current_paras[0], char_cursor)
            if start_c == -1:
                start_c = char_cursor
            end_c = start_c + len(chunk_str)

            chunks.append(
                Chunk(
                    id=f"{source_doc}_chunk_{idx}",
                    text=chunk_str,
                    source_doc=source_doc,
                    chunk_index=idx,
                    start_char=start_c,
                    end_char=end_c,
                    token_count=count_tokens_approx(chunk_str),
                    strategy="paragraph",
                    metadata={"paragraph_count": len(current_paras)},
                )
            )

        return chunks


class MarkdownHeadingChunker(BaseChunker):
    """
    Başlık Tabanlı Parçalama (Markdown Heading-Based Chunking):
    Markdown başlıklarını (#, ##, ###) tespit ederek bölümleri başlık bağlamıyla saklar.
    """

    def chunk(
        self,
        text: str,
        chunk_size: int = 512,
        chunk_overlap: int = 32,
        source_doc: str = "document.md",
        **kwargs: Any,
    ) -> List[Chunk]:
        clean_text = text.strip()
        if not clean_text:
            return []

        lines = clean_text.splitlines()
        chunks: List[Chunk] = []
        current_heading = "Giriş / Genel"
        current_lines: List[str] = []
        idx = 0
        start_char = 0

        for line in lines:
            header_match = re.match(r"^(#{1,6})\s+(.+)$", line.strip())
            if header_match:
                # Yeni bir başlık geldiğinde önceki bölümü chunk yap
                if current_lines:
                    chunk_str = "\n".join(current_lines).strip()
                    if chunk_str:
                        end_char = start_char + len(chunk_str)
                        chunks.append(
                            Chunk(
                                id=f"{source_doc}_chunk_{idx}",
                                text=chunk_str,
                                source_doc=source_doc,
                                chunk_index=idx,
                                start_char=start_char,
                                end_char=end_char,
                                token_count=count_tokens_approx(chunk_str),
                                strategy="markdown",
                                metadata={"heading": current_heading},
                            )
                        )
                        idx += 1
                        start_char = end_char

                current_heading = header_match.group(2).strip()
                current_lines = [line]
            else:
                current_lines.append(line)

        if current_lines:
            chunk_str = "\n".join(current_lines).strip()
            if chunk_str:
                end_char = start_char + len(chunk_str)
                chunks.append(
                    Chunk(
                        id=f"{source_doc}_chunk_{idx}",
                        text=chunk_str,
                        source_doc=source_doc,
                        chunk_index=idx,
                        start_char=start_char,
                        end_char=end_char,
                        token_count=count_tokens_approx(chunk_str),
                        strategy="markdown",
                        metadata={"heading": current_heading},
                    )
                )

        return chunks


class SemanticChunker(BaseChunker):
    """
    Semantik Parçalama (Semantic-Based Chunking):
    Cümleler arası konu geçişlerini ve sözcük kümesi değişimini analiz ederek
    doğal anlamsal sınırlardan bölme yapar.
    """

    def chunk(
        self,
        text: str,
        chunk_size: int = 300,
        chunk_overlap: int = 32,
        source_doc: str = "document.txt",
        similarity_threshold: float = 0.25,
        **kwargs: Any,
    ) -> List[Chunk]:
        clean_text = text.strip()
        if not clean_text:
            return []

        sentence_patterns = re.split(r"(?<=[.!?])\s+|\n+", clean_text)
        sentences = [s.strip() for s in sentence_patterns if s.strip()]

        if len(sentences) <= 1:
            return [
                Chunk(
                    id=f"{source_doc}_chunk_0",
                    text=clean_text,
                    source_doc=source_doc,
                    chunk_index=0,
                    start_char=0,
                    end_char=len(clean_text),
                    token_count=count_tokens_approx(clean_text),
                    strategy="semantic",
                    metadata={"coherence_score": 1.0},
                )
            ]

        def get_words_set(s: str):
            return set(re.findall(r"\w+", s.lower()))

        chunks: List[Chunk] = []
        current_chunk_sentences = [sentences[0]]
        current_len = len(sentences[0])
        idx = 0
        char_cursor = 0

        for i in range(1, len(sentences)):
            sent = sentences[i]
            prev_words = get_words_set(" ".join(current_chunk_sentences))
            curr_words = get_words_set(sent)

            # Jaccard benzerliği ile semantik süreklilik tahmini
            union = prev_words.union(curr_words)
            jaccard = (
                len(prev_words.intersection(curr_words)) / len(union) if union else 1.0
            )

            # Boyut limiti veya semantik kopma kontrolü
            should_break = (current_len + len(sent) > chunk_size) or (
                jaccard < similarity_threshold and current_len > 120
            )

            if should_break and current_chunk_sentences:
                chunk_str = " ".join(current_chunk_sentences)
                start_c = clean_text.find(current_chunk_sentences[0], char_cursor)
                if start_c == -1:
                    start_c = char_cursor
                end_c = start_c + len(chunk_str)
                char_cursor = max(char_cursor, start_c)

                chunks.append(
                    Chunk(
                        id=f"{source_doc}_chunk_{idx}",
                        text=chunk_str,
                        source_doc=source_doc,
                        chunk_index=idx,
                        start_char=start_c,
                        end_char=end_c,
                        token_count=count_tokens_approx(chunk_str),
                        strategy="semantic",
                        metadata={
                            "coherence_jaccard": round(jaccard, 3),
                            "sentences_count": len(current_chunk_sentences),
                        },
                    )
                )
                idx += 1
                current_chunk_sentences = [sent]
                current_len = len(sent)
            else:
                current_chunk_sentences.append(sent)
                current_len += len(sent) + 1

        if current_chunk_sentences:
            chunk_str = " ".join(current_chunk_sentences)
            start_c = clean_text.find(current_chunk_sentences[0], char_cursor)
            if start_c == -1:
                start_c = char_cursor
            end_c = start_c + len(chunk_str)

            chunks.append(
                Chunk(
                    id=f"{source_doc}_chunk_{idx}",
                    text=chunk_str,
                    source_doc=source_doc,
                    chunk_index=idx,
                    start_char=start_c,
                    end_char=end_c,
                    token_count=count_tokens_approx(chunk_str),
                    strategy="semantic",
                    metadata={"sentences_count": len(current_chunk_sentences)},
                )
            )

        return chunks


class ChunkerRegistry:
    """Parçalama Stratejileri Kayıt ve Yönetim Merkezi"""

    _chunkers = {
        "fixed": FixedTokenChunker(),
        "sentence": SentenceChunker(),
        "paragraph": ParagraphChunker(),
        "markdown": MarkdownHeadingChunker(),
        "semantic": SemanticChunker(),
    }

    @classmethod
    def get_chunker(cls, strategy: str) -> BaseChunker:
        strategy_clean = strategy.lower().strip()
        if strategy_clean not in cls._chunkers:
            return cls._chunkers["fixed"]
        return cls._chunkers[strategy_clean]

    @classmethod
    def chunk(
        cls,
        text: str,
        strategy: str = "sentence",
        chunk_size: int = 256,
        chunk_overlap: int = 32,
        source_doc: str = "document.txt",
        **kwargs: Any,
    ) -> List[Chunk]:
        chunker = cls.get_chunker(strategy)
        return chunker.chunk(
            text=text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            source_doc=source_doc,
            **kwargs,
        )

    @classmethod
    def get_available_strategies(cls) -> List[str]:
        return list(cls._chunkers.keys())
