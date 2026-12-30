from concurrent.futures import ThreadPoolExecutor

from ward_docs_rag.bm25 import BM25
from ward_docs_rag.search import rrf


def test_bm25_ranks_matching_text_first_and_ignores_unknown_words():
    index = BM25(["公園を整備する", "図書館を運営する", "道路を広げる"])
    assert index.search("図書館の運営", 3)[0][0] == 1
    assert index.search("ｘｙｚ", 3) == []


def test_rrf_prefers_items_found_by_both():
    assert rrf([[1, 2, 3], [2, 4]])[0][0] == 2


def test_title_and_year_disambiguate_same_table(searcher):
    top = [searcher.search(f"令和{y}年度の水族館の運営費", 1)[0].chunk.file for y in (7, 8)]
    assert top == ["b.pdf", "a.pdf"]


def test_concurrent_searches_do_not_fail(searcher):
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda _: [h.chunk.id for h in searcher.search("水族館 運営費")], range(200)))
    assert all(r == results[0] for r in results)
