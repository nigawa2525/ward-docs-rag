import json

import anthropic
import httpx2
import numpy as np
import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from ward_docs_rag.bm25 import tokenize
from ward_docs_rag.chunk import Chunk
from ward_docs_rag.config import Settings
from ward_docs_rag.search import Searcher


class HashEmbedder:
    """モデルを読まない代役。同じ語を含む文どうしが近くなる。"""

    def _encode(self, texts):
        out = np.zeros((len(texts), 64))
        for i, t in enumerate(texts):
            for w in tokenize(t):
                out[i, sum(w.encode()) % 64] += 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)

    queries = documents = _encode


@pytest.fixture
def settings(tmp_path):
    return Settings(corpus_dir=tmp_path, data_dir=tmp_path / "data", llm_model="claude-opus-5-6", top_k=2)


@pytest.fixture
def searcher():
    chunks = [
        Chunk(
            0,
            "a.pdf",
            "令和8年度 予算",
            "2026-02",
            "https://example.com/a.pdf",
            3,
            "水族館運営費 239,661\n歴史館運営費 107,180",
        ),
        Chunk(1, "b.pdf", "令和7年度 予算", "2025-02", "", 5, "水族館運営費 280,466"),
        Chunk(2, "c.pdf", "まちづくり計画", "2023-03", "", 1, "計画期間は10年間です。"),
    ]
    embedder, qdrant = HashEmbedder(), QdrantClient(":memory:")
    qdrant.create_collection("t", vectors_config=VectorParams(size=64, distance=Distance.COSINE))
    vectors = embedder.documents([c.index_text for c in chunks])
    qdrant.upsert("t", [PointStruct(id=c.id, vector=v.tolist()) for c, v in zip(chunks, vectors, strict=True)])
    return Searcher(chunks, embedder, qdrant, "t")


@pytest.fixture
def fake_claude():
    """本物の SDK に、決まった応答を順に返す通信路をつなぐ。送ったリクエストも確かめられる。"""

    def make(*replies):
        sent, queue = [], list(replies)

        def handle(request):
            sent.append(json.loads(request.content))
            body = {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-opus-5-6",
                "stop_sequence": None,
                "usage": {"input_tokens": 100, "output_tokens": 10},
            } | queue.pop(0)
            return httpx2.Response(200, json=body)

        http = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handle))
        return anthropic.Anthropic(api_key="test", http_client=http, max_retries=0), sent

    return make
