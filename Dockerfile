FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 HF_HOME=/models
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project
COPY src ./src
COPY corpus.toml ./
RUN uv sync --locked --no-dev
# 埋め込みモデルをイメージに入れ、起動時に外から取らない
RUN uv run --no-dev python -c "from sentence_transformers import SentenceTransformer as S; S('cl-nagoya/ruri-v3-130m')"
ENV HF_HUB_OFFLINE=1
RUN useradd --system app && mkdir data && chown app data
USER app
EXPOSE 8000
# 索引（data/）はボリュームで渡す。API キーは実行時の環境変数で渡し、イメージに入れない
CMD ["uv", "run", "--no-dev", "--no-sync", "uvicorn", "ward_docs_rag.api:app", "--host", "0.0.0.0", "--port", "8000"]
