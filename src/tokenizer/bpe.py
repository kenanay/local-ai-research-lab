"""
Byte Pair Encoding (BPE) Tokenizer Modülü

Sıfırdan subword (alt kelime) tokenizer eğitimi, merges tablosu,
özel tokenlar (<pad>, <unk>, <bos>, <eos>), kodlama (encode) ve çözme (decode).
"""

import json
import re
from collections import defaultdict, Counter
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional, Set


class BPETokenizer:
    """Byte Pair Encoding (BPE) Tokenizer sınıfı."""

    SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>"]

    def __init__(self):
        # Özel tokenlar en başta yer alır
        self.pad_token_id = 0
        self.unk_token_id = 1
        self.bos_token_id = 2
        self.eos_token_id = 3

        self.vocab: Dict[str, int] = {}
        self.inverse_vocab: Dict[int, str] = {}
        self.merges: List[Tuple[str, str]] = []
        self._init_special_tokens()

    def _init_special_tokens(self) -> None:
        """Özel tokenları sözlüğe yerleştirir."""
        self.vocab = {tok: idx for idx, tok in enumerate(self.SPECIAL_TOKENS)}
        self.inverse_vocab = {idx: tok for tok, idx in self.vocab.items()}
        self.merges = []

    def get_stats(self, vocab_words: Dict[Tuple[str, ...], int]) -> Counter:
        """Kelimelerdeki bitişik token ikililerinin frekansını hesaplar."""
        pairs = Counter()
        for word_tuple, freq in vocab_words.items():
            for i in range(len(word_tuple) - 1):
                pairs[(word_tuple[i], word_tuple[i + 1])] += freq
        return pairs

    def merge_vocab(self, pair: Tuple[str, str], vocab_words: Dict[Tuple[str, ...], int]) -> Dict[Tuple[str, ...], int]:
        """En sık geçen ikiliyi birleştirerek yeni kelime temsilleri oluşturur."""
        new_vocab = {}
        first, second = pair
        merged_token = first + second

        for word_tuple, freq in vocab_words.items():
            new_tuple = []
            i = 0
            while i < len(word_tuple):
                if i < len(word_tuple) - 1 and word_tuple[i] == first and word_tuple[i + 1] == second:
                    new_tuple.append(merged_token)
                    i += 2
                else:
                    new_tuple.append(word_tuple[i])
                    i += 1
            new_vocab[tuple(new_tuple)] = freq

        return new_vocab

    def train(self, texts: List[str], target_vocab_size: int = 500, min_freq: int = 2) -> Dict[str, Any]:
        """
        Metin korpusu üzerinde BPE algoritmasını çalıştırarak sözlüğü eğitir.
        """
        self._init_special_tokens()

        # 1. Metinleri kelimelere ve karakter dizilerine ayır (kelime sonu işareti </w> ile)
        word_freqs = Counter()
        for text in texts:
            words = re.findall(r"\w+|[^\w\s]", text, re.UNICODE)
            for w in words:
                word_freqs[w] += 1

        # Karakter tabanlı başlangıç temsili: ('y', 'a', 'p', 'a', 'y', '</w>')
        vocab_words: Dict[Tuple[str, ...], int] = {}
        initial_chars: Set[str] = set()

        for word, freq in word_freqs.items():
            char_tuple = tuple(list(word) + ["</w>"])
            vocab_words[char_tuple] = freq
            for ch in char_tuple:
                initial_chars.add(ch)

        # Başlangıç karakterlerini sözlüğe ekle
        for ch in sorted(initial_chars):
            if ch not in self.vocab:
                new_id = len(self.vocab)
                self.vocab[ch] = new_id
                self.inverse_vocab[new_id] = ch

        num_merges = target_vocab_size - len(self.vocab)
        merges_done = 0
        merge_log: List[Dict[str, Any]] = []

        # 2. İteratif birleştirme döngüsü
        for step in range(max(0, num_merges)):
            pairs = self.get_stats(vocab_words)
            if not pairs:
                break

            best_pair, best_freq = pairs.most_common(1)[0]
            if best_freq < min_freq:
                break

            vocab_words = self.merge_vocab(best_pair, vocab_words)
            merged_token = best_pair[0] + best_pair[1]
            
            self.merges.append(best_pair)
            new_id = len(self.vocab)
            self.vocab[merged_token] = new_id
            self.inverse_vocab[new_id] = merged_token
            merges_done += 1

            if merges_done <= 10:
                merge_log.append({
                    "step": merges_done,
                    "pair": list(best_pair),
                    "merged_token": merged_token,
                    "frequency": best_freq
                })

        return {
            "initial_characters": len(initial_chars),
            "merges_count": merges_done,
            "final_vocab_size": len(self.vocab),
            "top_merges": merge_log
        }

    def tokenize_word(self, word: str) -> List[str]:
        """Tek bir kelimeyi eğitilmiş merges kurallarına göre alt kelimelere ayırır."""
        chars = list(word) + ["</w>"]
        
        while len(chars) > 1:
            # Mevcut ikililer arasında merges listesinde en erken olanı bul
            pairs = [(chars[i], chars[i + 1]) for i in range(len(chars) - 1)]
            merge_indices = {}
            for p in pairs:
                if p in self.merges:
                    merge_indices[p] = self.merges.index(p)
            
            if not merge_indices:
                break
                
            best_pair = min(merge_indices, key=merge_indices.get)
            
            # Bu ikiliyi birleştir
            new_chars = []
            i = 0
            while i < len(chars):
                if i < len(chars) - 1 and (chars[i], chars[i + 1]) == best_pair:
                    new_chars.append(best_pair[0] + best_pair[1])
                    i += 2
                else:
                    new_chars.append(chars[i])
                    i += 1
            chars = new_chars

        return chars

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        """
        Metni tamsayı Token ID dizisine dönüştürür.
        """
        words = re.findall(r"\w+|[^\w\s]", text, re.UNICODE)
        token_ids: List[int] = []

        if add_special_tokens:
            token_ids.append(self.bos_token_id)

        for w in words:
            subwords = self.tokenize_word(w)
            for sw in subwords:
                token_ids.append(self.vocab.get(sw, self.unk_token_id))

        if add_special_tokens:
            token_ids.append(self.eos_token_id)

        return token_ids

    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        """
        Token ID dizisini tekrar insan tarafından okunabilir metne dönüştürür.
        """
        subwords = []
        for tid in token_ids:
            if skip_special_tokens and tid in [self.pad_token_id, self.unk_token_id, self.bos_token_id, self.eos_token_id]:
                continue
            token_str = self.inverse_vocab.get(tid, "<unk>")
            subwords.append(token_str)

        raw_text = "".join(subwords)
        # Kelime sonu işaretini boşluğa çevir
        decoded = raw_text.replace("</w>", " ").strip()
        # Noktalama öncesi boşlukları toparla
        decoded = re.sub(r"\s+([.,!?;:])", r"\1", decoded)
        return decoded

    def save(self, target_dir: str) -> Dict[str, str]:
        """Sözlüğü ve merges kurallarını diske kaydeder."""
        path = Path(target_dir)
        path.mkdir(parents=True, exist_ok=True)

        vocab_file = path / "vocab.json"
        merges_file = path / "merges.txt"
        config_file = path / "tokenizer_config.json"

        with open(vocab_file, "w", encoding="utf-8") as f:
            json.dump(self.vocab, f, ensure_ascii=False, indent=2)

        with open(merges_file, "w", encoding="utf-8") as f:
            for p in self.merges:
                f.write(f"{p[0]} {p[1]}\n")

        config = {
            "type": "bpe",
            "vocab_size": len(self.vocab),
            "merges_count": len(self.merges),
            "special_tokens": {
                "<pad>": self.pad_token_id,
                "<unk>": self.unk_token_id,
                "<bos>": self.bos_token_id,
                "<eos>": self.eos_token_id
            }
        }
        with open(config_file, "w", encoding="utf-8") as f:
            json.dump(config, f, ensure_ascii=False, indent=2)

        return {
            "vocab_path": str(vocab_file),
            "merges_path": str(merges_file),
            "config_path": str(config_file)
        }

    def load(self, source_dir: str) -> None:
        """Kaydedilmiş tokenizer dosyalarını yükler."""
        path = Path(source_dir)
        vocab_file = path / "vocab.json"
        merges_file = path / "merges.txt"

        if not vocab_file.exists() or not merges_file.exists():
            raise FileNotFoundError(f"Tokenizer dosyaları bulunamadı: {source_dir}")

        with open(vocab_file, "r", encoding="utf-8") as f:
            self.vocab = json.load(f)
            self.inverse_vocab = {v: k for k, v in self.vocab.items()}

        self.merges = []
        with open(merges_file, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 2:
                    self.merges.append((parts[0], parts[1]))

    def get_vocab_stats(self) -> Dict[str, Any]:
        """Sözlük istatistiklerini hesaplar: en uzun tokenlar, boyutlar, özel tokenlar."""
        non_special = [k for k in self.vocab.keys() if k not in self.SPECIAL_TOKENS and k != "</w>"]
        longest = sorted(non_special, key=lambda x: len(x.replace("</w>", "")), reverse=True)[:10]

        return {
            "total_vocab_size": len(self.vocab),
            "merges_count": len(self.merges),
            "special_tokens": self.SPECIAL_TOKENS,
            "longest_tokens": longest,
            "single_char_tokens_count": len([k for k in non_special if len(k) == 1]),
            "subword_pieces_count": len([k for k in non_special if "</w>" not in k and len(k) > 1]),
            "full_words_count": len([k for k in non_special if "</w>" in k])
        }

    def trace_merge_steps(self, word: str) -> List[Dict[str, Any]]:
        """Bir kelimenin BPE kuralları uygulandıkça nasıl birleştiğinin adım adım izini sürer."""
        chars = list(word) + ["</w>"]
        history = [{
            "step": 0,
            "rule": "Karakter Ayrıştırma (Initial)",
            "tokens": list(chars)
        }]

        step = 1
        while len(chars) > 1:
            pairs = [(chars[i], chars[i + 1]) for i in range(len(chars) - 1)]
            matching_pairs = [p for p in pairs if p in self.merges]
            if not matching_pairs:
                break

            best_pair = min(matching_pairs, key=lambda p: self.merges.index(p))
            merge_idx = self.merges.index(best_pair)

            new_chars = []
            i = 0
            while i < len(chars):
                if i < len(chars) - 1 and (chars[i], chars[i + 1]) == best_pair:
                    new_chars.append(best_pair[0] + best_pair[1])
                    i += 2
                else:
                    new_chars.append(chars[i])
                    i += 1
            chars = new_chars
            history.append({
                "step": step,
                "rule": f"Kural #{merge_idx + 1}: ('{best_pair[0]}' + '{best_pair[1]}') -> '{best_pair[0] + best_pair[1]}'",
                "tokens": list(chars)
            })
            step += 1

        return history

    def encode_with_pipeline(self, text: str, add_special_tokens: bool = True) -> Dict[str, Any]:
        """Metnin tokenizasyon yaşam döngüsünü (Pipeline) adım adım detaylandırır."""
        normalized = text.strip()
        words = re.findall(r"\w+|[^\w\s]", normalized, re.UNICODE)

        token_ids: List[int] = []
        token_details = []

        if add_special_tokens:
            token_ids.append(self.bos_token_id)
            token_details.append({
                "token": "<bos>",
                "id": self.bos_token_id,
                "bytes": 5,
                "is_special": True,
                "color_index": 0
            })

        oov_count = 0
        for w in words:
            subwords = self.tokenize_word(w)
            for sw in subwords:
                tid = self.vocab.get(sw, self.unk_token_id)
                if tid == self.unk_token_id:
                    oov_count += 1
                token_ids.append(tid)
                token_details.append({
                    "token": sw,
                    "id": tid,
                    "bytes": len(sw.encode("utf-8")),
                    "is_special": False,
                    "color_index": len(token_details) % 8
                })

        if add_special_tokens:
            token_ids.append(self.eos_token_id)
            token_details.append({
                "token": "<eos>",
                "id": self.eos_token_id,
                "bytes": 5,
                "is_special": True,
                "color_index": len(token_details) % 8
            })

        decoded = self.decode(token_ids, skip_special_tokens=True)
        token_count = len(token_ids)
        char_count = len(text)
        word_count = max(len(words), 1)
        tokens_per_word = round(token_count / word_count, 2)
        compression = round(char_count / max(token_count, 1), 2)
        oov_rate = round((oov_count / max(token_count, 1)) * 100, 2)

        return {
            "raw_text": text,
            "normalized_text": normalized,
            "pre_tokenized_words": words,
            "token_ids": token_ids,
            "tokens": token_details,
            "token_count": token_count,
            "word_count": len(words),
            "char_count": char_count,
            "tokens_per_word": tokens_per_word,
            "compression_ratio": compression,
            "oov_count": oov_count,
            "oov_rate": oov_rate,
            "decoded_verification": decoded,
            "vocab_size": len(self.vocab)
        }
