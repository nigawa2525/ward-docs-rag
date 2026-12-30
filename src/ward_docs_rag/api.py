"""HTTP API。`uv run uvicorn ward_docs_rag.api:app` で起動し、/docs で試せる。"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Literal

import anthropic
from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from .config import Settings
from .graph import run_graph
from .llm import AnswerError, CredentialsMissing, answer, make_client, run_agent
from .search import Mode, Searcher, open_searcher

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.settings = Settings()
    app.state.searcher = open_searcher(app.state.settings)
    yield


app = FastAPI(title="ward-docs-rag", description="自治体の公開文書を検索し、引用つきで答える", lifespan=lifespan)


def get_searcher(request: Request) -> Searcher:
    return request.app.state.searcher


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_client() -> anthropic.Anthropic:
    try:
        return make_client()
    except CredentialsMissing as e:
        raise HTTPException(503, str(e)) from e


SearcherDep = Annotated[Searcher, Depends(get_searcher)]
SettingsDep = Annotated[Settings, Depends(get_settings)]
ClientDep = Annotated[anthropic.Anthropic, Depends(get_client)]


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    k: int = Field(8, ge=1, le=30)
    mode: Mode = "hybrid"


class HitOut(BaseModel):
    title: str
    date: str
    page: int
    source: str
    text: str
    score: float


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    mode: Literal["single", "agent", "langgraph"] = "single"


class CitationOut(BaseModel):
    title: str
    source: str
    text: str


class AskResponse(BaseModel):
    answer: str
    citations: list[CitationOut]
    searches: list[str]
    model: str
    input_tokens: int
    output_tokens: int


@app.get("/health")
def health(searcher: SearcherDep) -> dict[str, int | str]:
    return {"status": "ok", "chunks": len(searcher.chunks)}


@app.post("/search")
def search(req: SearchRequest, searcher: SearcherDep) -> list[HitOut]:
    return [
        HitOut(title=c.title, date=c.date, page=c.page, source=c.source, text=c.text, score=h.score)
        for h in searcher.search(req.query, req.k, req.mode)
        for c in [h.chunk]
    ]


@app.post("/ask")
def ask(req: AskRequest, searcher: SearcherDep, settings: SettingsDep, client: ClientDep) -> AskResponse:
    run = {"single": answer, "agent": run_agent, "langgraph": run_graph}[req.mode]
    try:
        a = run(req.question, searcher, settings, client)
    except AnswerError as e:
        raise HTTPException(502, str(e)) from e
    except anthropic.RateLimitError as e:
        raise HTTPException(503, "混み合っています。時間をおいて試してください") from e
    except anthropic.APIStatusError as e:
        log.error("Claude API %s request_id=%s", e.status_code, e.request_id)
        raise HTTPException(502, "回答の生成に失敗しました") from e
    except anthropic.APIConnectionError as e:
        raise HTTPException(502, "Claude API に接続できません") from e
    return AskResponse(
        answer=a.text,
        citations=[CitationOut(title=c.title, source=c.source, text=c.text) for c in a.citations],
        searches=a.searches,
        model=a.model,
        input_tokens=a.input_tokens,
        output_tokens=a.output_tokens,
    )
