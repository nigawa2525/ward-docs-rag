"""評価問題の正解ページに、根拠の語句が本当に載っているか。PDF が手元にあるときだけ確かめる。"""

from pathlib import Path

import pytest

from ward_docs_rag.corpus import normalize, read_pdf
from ward_docs_rag.evaluate import load_questions

ROOT = Path(__file__).parent.parent
QUESTIONS = load_questions(ROOT / "evals/questions.jsonl")


def test_ids_are_unique():
    assert len({q.id for q in QUESTIONS}) == len(QUESTIONS)


def test_evidence_quotes_are_on_the_page():
    files = {e["file"] for q in QUESTIONS for e in q.evidence}
    if not all((ROOT / "corpus" / f).exists() for f in files):
        pytest.skip("corpus/ に PDF がない")
    pages = {f: read_pdf(ROOT / "corpus" / f) for f in files}
    squash = lambda t: normalize(t).replace(" ", "").replace("\n", "")  # noqa: E731
    bad = [
        (q.id, e["file"], e["page"], e["quote"])
        for q in QUESTIONS
        for e in q.evidence
        if squash(e["quote"]) not in squash(pages[e["file"]][e["page"] - 1])
    ]
    assert bad == []
