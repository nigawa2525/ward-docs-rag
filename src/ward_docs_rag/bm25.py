"""日本語の BM25。Sudachi で分かち書きし、助詞・記号を落として正規化形で数える。"""

import math
import unicodedata
from collections import Counter, defaultdict

from sudachipy import Dictionary, SplitMode

_SKIP_POS = {"助詞", "助動詞", "補助記号", "空白"}
_tokenizer = None


def tokenize(text: str) -> list[str]:
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = Dictionary().tokenizer()
    morphemes = _tokenizer.tokenize(unicodedata.normalize("NFKC", text), SplitMode.A)
    return [m.normalized_form().lower() for m in morphemes if m.part_of_speech()[0] not in _SKIP_POS]


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        counts = [Counter(tokenize(t)) for t in texts]
        self.lengths = [sum(c.values()) for c in counts]
        self.avg_len = sum(self.lengths) / max(len(texts), 1) or 1.0
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, c in enumerate(counts):
            for term, tf in c.items():
                self.postings[term].append((i, tf))

    def search(self, query: str, limit: int) -> list[tuple[int, float]]:
        n = len(self.lengths)
        scores: dict[int, float] = defaultdict(float)
        for term in set(tokenize(query)):
            posting = self.postings.get(term, [])
            idf = math.log(1 + (n - len(posting) + 0.5) / (len(posting) + 0.5))
            for i, tf in posting:
                norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_len)
                scores[i] += idf * tf * (self.k1 + 1) / (tf + norm)
        return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:limit]
