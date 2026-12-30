"""コマンド：index / search / ask / eval"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import anthropic

from .config import Settings


def main() -> None:
    p = argparse.ArgumentParser(prog="ward-docs-rag", description="自治体の公開文書を検索し、引用つきで答える")
    agent = {
        "choices": ["sdk", "langgraph"],
        "help": "Claude が検索をくり返して調べる。ループは sdk か langgraph",
    }
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("index", help="PDF を読み、索引を作る")
    x = sub.add_parser("search", help="検索だけ（API キー不要）")
    x.add_argument("query")
    x.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default="hybrid")
    x.add_argument("-k", type=int, default=5)
    x = sub.add_parser("ask", help="質問に答える（Claude API を使う）")
    x.add_argument("question")
    x.add_argument("--agent", **agent)
    x = sub.add_parser("eval", help="評価。既定は検索だけ（費用なし）")
    x.add_argument("--questions", type=Path, default=Path("evals/questions.jsonl"))
    x.add_argument("--answers", action="store_true", help="回答も評価する（Claude API を使う）")
    x.add_argument("--agent", **agent)
    x.add_argument("--only", help="質問の id（コンマ区切り）。結果は別ファイルに書く")
    args = p.parse_args()
    s = Settings()
    try:
        run(args, s)
    except (RuntimeError, anthropic.APIError) as e:
        sys.exit(f"エラー：{e}")


def runner(agent: str | None) -> Any:
    from .llm import answer, run_agent

    if agent == "langgraph":
        from .graph import run_graph

        return run_graph
    return run_agent if agent else answer


def run(args: argparse.Namespace, s: Settings) -> None:
    from .search import build_index, open_qdrant, open_searcher

    if args.cmd == "index":
        from .embed import RuriEmbedder

        chunks, skipped = build_index(s, RuriEmbedder(s.embed_model), open_qdrant(s))
        pages = len({(c.file, c.page) for c in chunks})
        print(f"{len({c.file for c in chunks})} 文書・{pages} ページ・{len(chunks)} チャンクを登録")
        for reason, n in Counter(x.reason for x in skipped).items():
            print(f"  見送り {n} 件：{reason}（{', '.join(x.file for x in skipped if x.reason == reason)}）")
        return

    searcher = open_searcher(s)
    if args.cmd == "search":
        for i, h in enumerate(searcher.search(args.query, args.k, args.mode), 1):
            print(f"[{i}] {h.chunk.title}（{h.chunk.date}）p.{h.chunk.page}\n{h.chunk.text[:200]}\n")
    elif args.cmd == "ask":
        from .llm import make_client

        a = runner(args.agent)(args.question, searcher, s, make_client())
        print(a.text + "\n")
        for i, c in enumerate(a.citations, 1):
            print(f"[{i}] {c.title}  {c.source}")
        print(f"\n{a.model} 入力 {a.input_tokens} / 出力 {a.output_tokens} トークン・検索 {len(a.searches)} 回")
    else:
        from .evaluate import evaluate_answers, evaluate_retrieval, load_questions
        from .llm import make_client

        questions = load_questions(args.questions)
        if args.only:
            questions = [q for q in questions if q.id in args.only.split(",")]
        if args.answers:
            name = f"answers-{args.agent or 'single'}{'-partial' if args.only else ''}.jsonl"
            out = Path("evals/results") / name
            report = evaluate_answers(questions, searcher, s, make_client(), runner(args.agent), out)
        else:
            report = evaluate_retrieval(questions, searcher)
        print(json.dumps(report, ensure_ascii=False, indent=2))
