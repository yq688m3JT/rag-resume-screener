"""Tests run offline with fake models: no API key, cost or model download.

Run:  pytest -q
"""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.main import create_app
from rag.ingest import chunk_text, load_resumes

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "sample_resumes"


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("RESUME_DIR", str(SAMPLES))
    monkeypatch.setenv("INDEX_DIR", str(tmp_path / "index"))
    monkeypatch.setenv("TOP_K", "3")
    monkeypatch.setenv("RERANK", "0")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "")
    monkeypatch.setenv("OPENAI_API_KEY", "")


@pytest.fixture
def client(settings):
    # A follow-up uses two LLM calls: rewrite the question, then answer it.
    llm = FakeListChatModel(responses=["Fake answer one.", "Priya Shah details", "Fake answer two."])
    app = create_app(embeddings=DeterministicFakeEmbedding(size=64), llm=llm)
    with TestClient(app) as c:  # "with" runs startup, which builds the index
        yield c


def test_chunking_overlaps_and_tags_source():
    text = ". ".join(f"Sentence {i}" for i in range(30)) + "."
    chunks = chunk_text(text, "a.txt", size=15, overlap=1)
    assert len(chunks) == 3  # starts at sentence 0, 14, 28
    assert all(c.text.startswith("[a.txt]") for c in chunks)
    assert "Sentence 14" in chunks[0].text and "Sentence 14" in chunks[1].text


def test_loads_all_sample_resumes():
    assert len({c.source for c in load_resumes(SAMPLES)}) == 30


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "llm_ready": True}


def test_ask_returns_answer_sources_and_session(client):
    r = client.post("/ask", json={"question": "Who fits a data analyst role?"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "Fake answer one."
    assert 1 <= len(body["sources"]) <= 3
    assert body["session_id"]


def test_follow_up_is_rewritten_before_retrieval(client):
    first = client.post("/ask", json={"question": "Top financial analysts?"}).json()
    second = client.post(
        "/ask", json={"question": "Tell me more about the second one.", "session_id": first["session_id"]}
    ).json()
    assert second["session_id"] == first["session_id"]
    assert second["answer"] == "Fake answer two."
    # BM25 finds "Priya Shah" because the rewritten query was searched, not "the second one".
    assert "priya_shah_financial_analyst.txt" in second["sources"]


def test_rejects_too_short_question(client):
    assert client.post("/ask", json={"question": "hi"}).status_code == 422


def test_without_key_search_works_and_ask_returns_503(settings, monkeypatch):
    monkeypatch.setenv("RETRIEVAL_MODE", "bm25")  # the fake embeddings are random
    with TestClient(create_app(embeddings=DeterministicFakeEmbedding(size=64))) as c:
        hits = c.post("/search", json={"question": "Who has used Epic EHR?"}).json()
        assert "hannah_brooks_registered_nurse.txt" in [h["source"] for h in hits]
        assert c.post("/ask", json={"question": "Who is a nurse?"}).status_code == 503
