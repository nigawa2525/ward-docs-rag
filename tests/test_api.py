import pytest
from fastapi.testclient import TestClient
from test_llm import FINAL, SRC

from ward_docs_rag.api import app, get_client, get_searcher, get_settings


@pytest.fixture
def api(searcher, settings, fake_claude):
    def make(*replies):
        client, _ = fake_claude(*replies)
        app.dependency_overrides = {
            get_searcher: lambda: searcher,
            get_settings: lambda: settings,
            get_client: lambda: client,
        }
        return TestClient(app)

    yield make
    app.dependency_overrides = {}


def test_search(api):
    r = api().post("/search", json={"query": "水族館", "k": 2})
    assert r.status_code == 200 and {h["page"] for h in r.json()} == {3, 5}


def test_ask_returns_citations(api):
    body = api(FINAL).post("/ask", json={"question": "運営費は？"}).json()
    assert body["citations"][0]["source"] == SRC


def test_refusal_is_502_not_a_fake_answer(api):
    assert api({"stop_reason": "refusal", "content": []}).post("/ask", json={"question": "x"}).status_code == 502


def test_empty_question_is_rejected(api):
    assert api().post("/ask", json={"question": ""}).status_code == 422


def test_missing_credentials_is_503(searcher, settings, monkeypatch):
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(settings.data_dir))
    app.dependency_overrides = {get_searcher: lambda: searcher, get_settings: lambda: settings}
    try:
        assert TestClient(app).post("/ask", json={"question": "x"}).status_code == 503
    finally:
        app.dependency_overrides = {}
