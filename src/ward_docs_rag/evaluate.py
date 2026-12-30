"""検索と回答の評価。

検索（費用なし）：正解ページが上位 k 件に入る割合（hit@k）と、最初に出た順位の逆数の平均（MRR）。
回答（Claude API を呼ぶ）：引用が正解ページを指すか、正解と一致するか（LLM 判定）、答えのない質問で控えるか。
"""

import json
import re
import time
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import anthropic

from .config import Settings
from .llm import Answer, AnswerError
from .search import Mode, Searcher

KS = (1, 3, 8)
WORKERS = 6  # 同時に答えさせる質問の数
MODES: tuple[Mode, ...] = ("bm25", "dense", "hybrid")


@dataclass(frozen=True)
class Question:
    id: str
    type: str
    question: str
    evidence: list[dict[str, Any]]
    answer: str | None

    @property
    def pages(self) -> set[tuple[str, int]]:
        return {(e["file"], e["page"]) for e in self.evidence}


def load_questions(path: Path) -> list[Question]:
    return [Question(**json.loads(line)) for line in path.read_text("utf-8").splitlines() if line]


def first_rank(q: Question, searcher: Searcher, mode: Mode, k: int = max(KS)) -> int | None:
    for rank, h in enumerate(searcher.search(q.question, k, mode), 1):
        if (h.chunk.file, h.chunk.page) in q.pages:
            return rank
    return None


def summarize(ranks: list[int | None]) -> dict[str, float]:
    n = len(ranks)
    out = {f"hit@{k}": sum(r is not None and r <= k for r in ranks) / n for k in KS}
    out["mrr"] = sum(1 / r for r in ranks if r) / n
    return out


def evaluate_retrieval(questions: list[Question], searcher: Searcher) -> dict[str, Any]:
    qs = [q for q in questions if q.evidence]
    report: dict[str, Any] = {"questions": len(qs), "modes": {}, "misses": {}}
    for mode in MODES:
        started = time.perf_counter()
        ranks = {q.id: first_rank(q, searcher, mode) for q in qs}
        elapsed = time.perf_counter() - started
        by_type: dict[str, list[int | None]] = defaultdict(list)
        for q in qs:
            by_type[q.type].append(ranks[q.id])
        report["modes"][mode] = {
            "all": summarize(list(ranks.values())),
            **{t: summarize(r) for t, r in by_type.items()},
            "ms_per_query": round(elapsed / len(qs) * 1000, 1),
        }
        report["misses"][mode] = [q.id for q in qs if ranks[q.id] is None]
    return report


JUDGE = """質問への回答を、正解と照らして採点する。
- correct：正解の要点（数字・日付・名前）がすべて合っている。言い回しや丸め方の違い、正しい補足は問わない。
- wrong：要点が違う、または足りない。
- abstained：資料からは確認できないとして、答えを出していない。
正解が null の質問は、資料に答えがない。答えを出していれば wrong、控えていれば abstained。"""
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"verdict": {"type": "string", "enum": ["correct", "wrong", "abstained"]}, "why": {"type": "string"}},
    "required": ["verdict", "why"],
    "additionalProperties": False,
}


def judge(q: Question, a: Answer, s: Settings, client: anthropic.Anthropic) -> dict[str, Any]:
    data = json.dumps({"質問": q.question, "正解": q.answer, "回答": a.text}, ensure_ascii=False)
    m = client.beta.messages.create(
        model=s.llm_model,
        max_tokens=4000,
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": JUDGE_SCHEMA}},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        system=JUDGE,
        messages=[{"role": "user", "content": data}],
    )
    if m.stop_reason != "end_turn":
        raise AnswerError(f"採点が完了しなかった（{m.stop_reason}）")
    verdict = json.loads("".join(b.text for b in m.content if b.type == "text"))
    return verdict | {"judge_input_tokens": m.usage.input_tokens, "judge_output_tokens": m.usage.output_tokens}


def conclusion_cited(text: str) -> bool:
    """結論を書いた最初の行に引用番号があるか。"""
    return re.search(r"\[\d+\]", text.split("\n")[0]) is not None


def evaluate_answers(
    questions: list[Question],
    searcher: Searcher,
    s: Settings,
    client: anthropic.Anthropic,
    run: Callable[[str, Searcher, Settings, anthropic.Anthropic], Answer],
    out: Path,
) -> dict[str, Any]:
    sources = {c.source: (c.file, c.page) for c in searcher.chunks}

    def one(q: Question) -> dict[str, Any]:
        row: dict[str, Any] = {"id": q.id, "type": q.type, "question": q.question}
        started = time.perf_counter()
        try:
            a = run(q.question, searcher, s, client)
            seconds = round(time.perf_counter() - started, 1)
            cited = {sources[c.source] for c in a.citations if c.source in sources}
            checks = {"cited_evidence": bool(cited & q.pages), "conclusion_cited": conclusion_cited(a.text)}
            return row | judge(q, a, s, client) | checks | {"seconds": seconds, **asdict(a)}
        except (AnswerError, anthropic.APIError) as e:
            failed = {"verdict": "error", "why": str(e), "cited_evidence": False, "conclusion_cited": False}
            return row | failed

    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with ThreadPoolExecutor(WORKERS) as pool, out.open("w", encoding="utf-8") as f:
        for row in pool.map(one, questions):
            rows.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
    known, unknown = [r for r in rows if r["type"] != "unanswerable"], [r for r in rows if r["type"] == "unanswerable"]
    right = [r for r in known if r["verdict"] == "correct"]

    def count(rs: list[dict[str, Any]], key: str, value: Any = True) -> str:
        return f"{sum(r[key] == value for r in rs)}/{len(rs)}"

    def total(key: str) -> int:
        return sum(r.get(key, 0) for r in rows)

    return {
        "questions": len(rows),
        "correct": count(known, "verdict", "correct"),
        "wrong": count(known, "verdict", "wrong"),
        "errors": count(rows, "verdict", "error"),
        "cited_evidence": count(known, "cited_evidence"),
        "conclusion_cited_when_correct": count(right, "conclusion_cited"),
        "abstained_when_unanswerable": count(unknown, "verdict", "abstained"),
        "input_tokens": total("input_tokens"),
        "output_tokens": total("output_tokens"),
        "judge_input_tokens": total("judge_input_tokens"),
        "judge_output_tokens": total("judge_output_tokens"),
    }
