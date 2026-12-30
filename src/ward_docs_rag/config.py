"""設定。すべて環境変数で上書きできる。"""

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default: str) -> str:
    return os.environ.get(name) or default


@dataclass(frozen=True)
class Settings:
    corpus_dir: Path = field(default_factory=lambda: Path(_env("RAG_CORPUS_DIR", "corpus")))
    manifest: Path = field(default_factory=lambda: Path(_env("RAG_MANIFEST", "corpus.toml")))
    data_dir: Path = field(default_factory=lambda: Path(_env("RAG_DATA_DIR", "data")))
    # 空ならプロセス内の Qdrant（ファイル保存）。サーバーを使うときだけ URL を入れる
    qdrant_url: str = field(default_factory=lambda: os.environ.get("QDRANT_URL", ""))
    collection: str = field(default_factory=lambda: _env("RAG_COLLECTION", "ward_docs"))
    embed_model: str = field(default_factory=lambda: _env("RAG_EMBED_MODEL", "cl-nagoya/ruri-v3-130m"))
    llm_model: str = field(default_factory=lambda: _env("RAG_LLM_MODEL", "claude-opus-5-6"))
    llm_effort: str = field(default_factory=lambda: _env("RAG_LLM_EFFORT", "medium"))
    top_k: int = field(default_factory=lambda: int(_env("RAG_TOP_K", "8")))

    @property
    def chunks_path(self) -> Path:
        return self.data_dir / "chunks.jsonl"

    @property
    def qdrant_path(self) -> Path:
        return self.data_dir / "qdrant"
