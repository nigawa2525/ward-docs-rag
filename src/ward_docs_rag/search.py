"""索引づくりと、BM25・ベクトル・ハイブリッドの検索。"""

import json
import threading
from collections import defaultdict
from dataclasses import dataclass
from typing import Literal

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from .bm25 import BM25
from .chunk import Chunk, chunk_documents
from .config import Settings
from .corpus import Skipped, load_corpus
from .embed import Embedder

Mode = Literal["bm25", "dense", "hybrid"]
RRF_K = 60
CANDIDATES = 50


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


def rrf(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """順位だけを使って複数の検索結果をまとめる（尺度の違うスコアを足さない）。"""
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, i in enumerate(ranking, 1):
            scores[i] += 1 / (k + rank)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


def open_qdrant(s: Settings) -> QdrantClient:
    if s.qdrant_url:
        return QdrantClient(url=s.qdrant_url)
    s.qdrant_path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(s.qdrant_path))


def build_index(s: Settings, embedder: Embedder, qdrant: QdrantClient) -> tuple[list[Chunk], list[Skipped]]:
    docs, skipped = load_corpus(s.corpus_dir, s.manifest)
    chunks = chunk_documents(docs)
    if not chunks:
        raise RuntimeError(f"{s.corpus_dir} に取り込める PDF がない")
    vectors = embedder.documents([c.index_text for c in chunks])
    if qdrant.collection_exists(s.collection):
        qdrant.delete_collection(s.collection)
    qdrant.create_collection(s.collection, vectors_config=VectorParams(size=vectors.shape[1], distance=Distance.COSINE))
    for i in range(0, len(chunks), 256):
        qdrant.upsert(
            s.collection,
            [
                PointStruct(id=c.id, vector=v.tolist(), payload={"file": c.file, "page": c.page})
                for c, v in zip(chunks[i : i + 256], vectors[i : i + 256], strict=True)
            ],
        )
    s.data_dir.mkdir(parents=True, exist_ok=True)
    with s.chunks_path.open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(c.to_dict(), ensure_ascii=False) + "\n" for c in chunks)
    return chunks, skipped


def load_chunks(s: Settings) -> list[Chunk]:
    if not s.chunks_path.exists():
        raise RuntimeError("索引がない。先に `ward-docs-rag index` を実行する")
    with s.chunks_path.open(encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f]


class Searcher:
    def __init__(self, chunks: list[Chunk], embedder: Embedder, qdrant: QdrantClient, collection: str):
        self.chunks, self.embedder, self.qdrant, self.collection = chunks, embedder, qdrant, collection
        self.bm25 = BM25([c.index_text for c in chunks])
        # Sudachi の分かち書きは同時に使えない。API は要求ごとに別スレッドで動くので、検索は 1 件ずつ通す
        self._lock = threading.Lock()

    def _bm25(self, query: str) -> list[tuple[int, float]]:
        return self.bm25.search(query, CANDIDATES)

    def _dense(self, query: str) -> list[tuple[int, float]]:
        vector = self.embedder.queries([query])[0].tolist()
        points = self.qdrant.query_points(self.collection, query=vector, limit=CANDIDATES).points
        return [(int(p.id), p.score) for p in points]

    def search(self, query: str, k: int = 8, mode: Mode = "hybrid") -> list[Hit]:
        with self._lock:
            if mode == "bm25":
                ranked = self._bm25(query)
            elif mode == "dense":
                ranked = self._dense(query)
            else:
                ranked = rrf([[i for i, _ in self._bm25(query)], [i for i, _ in self._dense(query)]])
        return [Hit(self.chunks[i], score) for i, score in ranked[:k]]

    def page(self, file: str, page: int) -> list[Chunk]:
        return [c for c in self.chunks if c.file == file and c.page == page]


def open_searcher(s: Settings) -> Searcher:
    from .embed import RuriEmbedder

    return Searcher(load_chunks(s), RuriEmbedder(s.embed_model), open_qdrant(s), s.collection)
