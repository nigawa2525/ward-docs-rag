"""埋め込み。手元で動く日本語モデル（Ruri v3）を使い、文書を外部に送らない。"""

from typing import Protocol

import numpy as np


class Embedder(Protocol):
    def queries(self, texts: list[str]) -> np.ndarray: ...
    def documents(self, texts: list[str]) -> np.ndarray: ...


class RuriEmbedder:
    # Ruri v3 は、検索の質問と文書で前置きを変える決まり
    QUERY, DOCUMENT = "検索クエリ: ", "検索文書: "

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # 読み込みが重いので使うときだけ

        self.model = SentenceTransformer(model_name)

    def _encode(self, prefix: str, texts: list[str]) -> np.ndarray:
        return self.model.encode([prefix + t for t in texts], normalize_embeddings=True, batch_size=32)

    def queries(self, texts: list[str]) -> np.ndarray:
        return self._encode(self.QUERY, texts)

    def documents(self, texts: list[str]) -> np.ndarray:
        return self._encode(self.DOCUMENT, texts)
