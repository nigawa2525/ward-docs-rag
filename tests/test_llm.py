import pytest

from ward_docs_rag.graph import run_graph
from ward_docs_rag.llm import MAX_AGENT_TURNS, AnswerError, answer, run_agent

SRC = "https://example.com/a.pdf#page=3"
CITE = {
    "type": "search_result_location",
    "cited_text": "水族館運営費 239,661",
    "source": SRC,
    "title": "令和8年度 予算",
    "search_result_index": 0,
    "start_block_index": 0,
    "end_block_index": 1,
}
FINAL = {
    "stop_reason": "end_turn",
    "content": [
        {"type": "text", "text": "239,661千円です。", "citations": [CITE]},
        {"type": "text", "text": "前年度より減りました。", "citations": [CITE]},
    ],
}


def test_answer_sends_citable_results_and_numbers_citations(searcher, settings, fake_claude):
    client, sent = fake_claude(FINAL)
    a = answer("令和8年度の水族館の運営費は？", searcher, settings, client)
    assert a.text == "239,661千円です。[1]前年度より減りました。[1]"
    assert [c.source for c in a.citations] == [SRC]
    *results, question = sent[0]["messages"][0]["content"]
    assert results[0]["type"] == "search_result" and results[0]["citations"] == {"enabled": True}
    assert results[0]["source"] == SRC and question["text"].startswith("令和8年度")


@pytest.mark.parametrize("reason", ["refusal", "max_tokens"])
def test_unfinished_answer_is_an_error(searcher, settings, fake_claude, reason):
    client, _ = fake_claude({"stop_reason": reason, "content": [{"type": "text", "text": "途中"}]})
    with pytest.raises(AnswerError, match=reason):
        answer("質問", searcher, settings, client)


def tool_use(id_, name, **input_):
    return {"stop_reason": "tool_use", "content": [{"type": "tool_use", "id": id_, "name": name, "input": input_}]}


@pytest.mark.parametrize("run", [run_agent, run_graph])
def test_agent_searches_reads_page_then_answers(searcher, settings, fake_claude, run):
    client, sent = fake_claude(
        tool_use("t1", "search_documents", query="水族館 運営費 令和8年度"),
        tool_use("t2", "read_page", source=SRC),
        FINAL,
    )
    a = run("水族館の運営費は？", searcher, settings, client)
    assert a.searches == ["水族館 運営費 令和8年度", f"read:{SRC}"]
    assert a.input_tokens == 300 and a.citations[0].source == SRC
    # SDK は会話の差分だけを送ることがあるので、全リクエストから集めて重複を除く
    results = {
        m["content"][0]["tool_use_id"]: m["content"][0]["content"]
        for request in sent
        for m in request["messages"]
        if m["role"] == "user" and isinstance(m["content"], list) and m["content"][0]["type"] == "tool_result"
    }
    assert list(results) == ["t1", "t2"]
    assert all(b["type"] == "search_result" for blocks in results.values() for b in blocks)


@pytest.mark.parametrize("run", [run_agent, run_graph])
def test_agent_gets_a_message_for_a_bad_source(searcher, settings, fake_claude, run):
    client, sent = fake_claude(tool_use("t1", "read_page", source="../../etc/passwd"), FINAL)
    run("質問", searcher, settings, client)
    assert "そのページはありません" in str(sent[-1]["messages"])


@pytest.mark.parametrize("run", [run_agent, run_graph])
def test_agent_stops_at_the_turn_limit(searcher, settings, fake_claude, run):
    replies = [tool_use(f"t{i}", "search_documents", query="水族館") for i in range(MAX_AGENT_TURNS + 2)]
    client, sent = fake_claude(*replies)
    with pytest.raises(AnswerError, match="tool_use"):
        run("質問", searcher, settings, client)
    assert len(sent) == MAX_AGENT_TURNS


def test_both_agents_send_the_same_settings(searcher, settings, fake_claude):
    first = []
    for run in (run_agent, run_graph):
        client, sent = fake_claude(FINAL)
        run("質問", searcher, settings, client)
        first.append(sent[0])
    sdk, graph = first
    for key in ("model", "max_tokens", "output_config", "fallbacks", "cache_control"):
        assert sdk[key] == graph[key], key
    assert [(t["name"], t["description"]) for t in sdk["tools"]] == [
        (t["name"], t["description"]) for t in graph["tools"]
    ]
