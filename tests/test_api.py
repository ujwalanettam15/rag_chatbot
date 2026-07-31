"""
API contract tests.

The chat routes are exercised with a stubbed chain — no LLM call is made. What
is tested is the contract: status codes, response shape, session lifecycle, and
that missing credentials degrade to 503 rather than crashing the process.
"""

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

import api
import config
from chain import serialize_sources


@pytest.fixture
def client():
    with TestClient(api.app) as c:
        yield c


@pytest.fixture
def stub_chain(monkeypatch):
    """Replace the conversational chain so no LLM is contacted."""

    class StubConv:
        def __init__(self, *a, **kw):
            self.history = []

        def condense(self, question):
            return question

        def invoke(self, question):
            answer = f"stub answer for {question}"
            self.history.append((question, answer))
            return {
                "answer": answer,
                "sources": [
                    Document(page_content="supporting text",
                             metadata={"source": "doc.pdf", "page": 1, "chunk_index": 0})
                ],
            }

    monkeypatch.setattr(api, "ConversationalRAGChain", StubConv)
    api._sessions.clear()
    yield
    api._sessions.clear()


# ---------------------------------------------------------------------------
# health
# ---------------------------------------------------------------------------

def test_health_returns_200(client):
    assert client.get("/health").status_code == 200


def test_health_reports_provider_and_embeddings(client):
    body = client.get("/health").json()
    assert body["llm"]["provider"] == config.LLM_PROVIDER
    assert body["embeddings"]["dims"] == config.EMBEDDING_DIMS


def test_health_flags_dimension_mismatch(client):
    """
    dims_match is the guard against the failure that cost us an afternoon:
    a 1536-dim provider querying a 384-dim store.
    """
    store = client.get("/health").json()["store"]
    if store.get("dims") is not None:
        assert store["dims_match"] == (store["dims"] == config.EMBEDDING_DIMS)


def test_health_works_without_credentials(client, monkeypatch):
    """Health must never call the LLM, so it answers with an empty .env."""
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "")
    monkeypatch.setattr(config, "LLM_PROVIDER", "openrouter")
    body = client.get("/health").json()
    assert body["llm"]["credentials_present"] is False
    assert body["status"] == "degraded"


# ---------------------------------------------------------------------------
# chat
# ---------------------------------------------------------------------------

def test_chat_returns_answer_and_sources(client, stub_chain):
    r = client.post("/chat", json={"message": "hello"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"].startswith("stub answer")
    assert body["sources"][0]["source"] == "doc.pdf"
    assert body["session_id"]


def test_chat_rejects_empty_message(client, stub_chain):
    assert client.post("/chat", json={"message": ""}).status_code == 422


def test_chat_without_credentials_returns_503(client, stub_chain, monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "openrouter")
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "   ")
    r = client.post("/chat", json={"message": "hi"})
    assert r.status_code == 503
    assert "not configured" in r.json()["detail"]


def test_chat_reuses_session_id(client, stub_chain):
    first = client.post("/chat", json={"message": "one"}).json()["session_id"]
    second = client.post("/chat", json={"message": "two", "session_id": first}).json()
    assert second["session_id"] == first


def test_chat_creates_distinct_sessions(client, stub_chain):
    a = client.post("/chat", json={"message": "one"}).json()["session_id"]
    b = client.post("/chat", json={"message": "two"}).json()["session_id"]
    assert a != b


# ---------------------------------------------------------------------------
# sessions
# ---------------------------------------------------------------------------

def test_history_accumulates_turns(client, stub_chain):
    sid = client.post("/chat", json={"message": "one"}).json()["session_id"]
    client.post("/chat", json={"message": "two", "session_id": sid})
    turns = client.get(f"/sessions/{sid}/history").json()["turns"]
    assert len(turns) == 2
    assert turns[0]["question"] == "one"


def test_history_unknown_session_404(client):
    assert client.get("/sessions/does-not-exist/history").status_code == 404


def test_delete_session_then_404(client, stub_chain):
    sid = client.post("/chat", json={"message": "one"}).json()["session_id"]
    assert client.delete(f"/sessions/{sid}").status_code == 200
    assert client.get(f"/sessions/{sid}/history").status_code == 404


def test_delete_unknown_session_404(client):
    assert client.delete("/sessions/nope").status_code == 404


# ---------------------------------------------------------------------------
# ingest
# ---------------------------------------------------------------------------

def test_ingest_rejects_non_pdf(client):
    r = client.post("/ingest", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 400


# ---------------------------------------------------------------------------
# serialisation
# ---------------------------------------------------------------------------

def test_serialize_sources_shape():
    out = serialize_sources([
        Document(page_content="x" * 500, metadata={"source": "a.pdf", "page": 2, "chunk_index": 7})
    ])
    assert out[0]["source"] == "a.pdf"
    assert out[0]["page"] == 2
    assert len(out[0]["excerpt"]) <= 300


def test_serialize_sources_tolerates_missing_metadata():
    out = serialize_sources([Document(page_content="x", metadata={})])
    assert out[0]["source"] == "unknown"
    assert out[0]["page"] is None
