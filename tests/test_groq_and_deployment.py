"""Configuration, Groq integration, persistence, and FastAPI deployment tests."""
from __future__ import annotations

import importlib
import json
import sys
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from evidence_grounded_doc_rag import config, llm
from evidence_grounded_doc_rag.embeddings import get_embedder
from evidence_grounded_doc_rag.engine import RagEngine
from evidence_grounded_doc_rag.store import Chunk, ScoredChunk, VectorStore

api = importlib.import_module("evidence_grounded_doc_rag.api.app")


def test_groq_config_requires_both_key_and_model(monkeypatch):
    monkeypatch.setattr(config.settings, "groq_api_key", "")
    monkeypatch.setattr(config.settings, "groq_chat_model", "")
    assert config.settings.offline is True
    assert config.settings.llm_enabled is False

    monkeypatch.setattr(config.settings, "groq_api_key", "gsk-only-key")
    monkeypatch.setattr(config.settings, "groq_chat_model", "")
    assert config.settings.offline is True

    monkeypatch.setattr(config.settings, "groq_api_key", "")
    monkeypatch.setattr(config.settings, "groq_chat_model", "llama-3.1-8b-instant")
    assert config.settings.offline is True

    monkeypatch.setattr(config.settings, "groq_api_key", "gsk-valid")
    monkeypatch.setattr(config.settings, "groq_chat_model", "llama-3.1-8b-instant")
    assert config.settings.llm_enabled is True
    assert config.settings.offline is False


def test_openai_embedder_checks_openai_key_not_groq(monkeypatch):
    monkeypatch.setattr(config.settings, "embedder", "openai")
    monkeypatch.setattr(config.settings, "groq_api_key", "gsk-valid")
    monkeypatch.setattr(config.settings, "groq_chat_model", "llama-3.1-8b-instant")
    monkeypatch.setattr(config.settings, "openai_api_key", "")
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        get_embedder()


def test_client_guards_against_empty_groq_config(monkeypatch):
    monkeypatch.setattr(config.settings, "groq_api_key", "")
    monkeypatch.setattr(config.settings, "groq_chat_model", "")
    llm.reset_clients()
    with pytest.raises(llm.LLMProviderError, match="not configured"):
        llm._client()


def test_groq_answer_uses_configured_base_url_key_and_model(monkeypatch):
    captured = {}

    class FakeOpenAI:
        def __init__(self, **kwargs):
            captured["init"] = kwargs
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, **kwargs):
            captured["create"] = kwargs
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Thirty days [1]."))],
                usage=SimpleNamespace(prompt_tokens=40, completion_tokens=6),
            )

    monkeypatch.setattr(config.settings, "groq_api_key", "gsk-secret-value")
    monkeypatch.setattr(config.settings, "groq_base_url", "https://api.groq.com/openai/v1")
    monkeypatch.setattr(config.settings, "groq_chat_model", "llama-3.3-70b-versatile")
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))
    llm.reset_clients()

    chunks = [ScoredChunk(Chunk("c1", "Employees get 30 days of annual leave.", "leave", {"source": "leave.md"}), 0.91)]
    res = llm.answer("How many leave days?", chunks)
    llm.reset_clients()

    assert res.text == "Thirty days [1]."
    assert res.citations[0]["doc_id"] == "leave"
    assert res.citations[0]["source"] == "leave.md"
    assert captured["init"]["api_key"] == "gsk-secret-value"
    assert captured["init"]["base_url"] == "https://api.groq.com/openai/v1"
    assert captured["create"]["model"] == "llama-3.3-70b-versatile"


def test_groq_stream_handles_empty_choices_chunk(monkeypatch):
    class FakeOpenAI:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, **kwargs):
            return iter(
                [
                    SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Thirty "))]),
                    SimpleNamespace(choices=[]),
                    SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="days [1]."))]),
                ]
            )

    monkeypatch.setattr(config.settings, "groq_api_key", "gsk-secret-value")
    monkeypatch.setattr(config.settings, "groq_chat_model", "llama-3.1-8b-instant")
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))
    llm.reset_clients()

    chunks = [ScoredChunk(Chunk("c1", "Employees get 30 days.", "leave", {}), 0.88)]
    events = list(llm.answer_stream("How many days?", chunks))
    llm.reset_clients()

    tokens = "".join(tok for tok, cit in events if cit is None)
    assert tokens == "Thirty days [1]."
    assert events[-1][1][0]["doc_id"] == "leave"


@pytest.mark.parametrize(
    ("exc", "expected_fragment"),
    [
        (SimpleNamespace(status_code=401), "authentication failed"),
        (SimpleNamespace(status_code=429), "rate limited"),
        (TimeoutError("timed out against https://api.groq.com with gsk-secret"), "timed out"),
        (RuntimeError("raw backend failure with gsk-secret"), "temporarily unavailable"),
    ],
)
def test_provider_errors_never_leak_secrets(monkeypatch, exc, expected_fragment):
    class FakeStatusError(Exception):
        def __init__(self, code):
            super().__init__("bearer gsk-secret-key")
            self.status_code = code

    err = FakeStatusError(exc.status_code) if hasattr(exc, "status_code") else exc
    safe = llm._provider_error(err)
    assert isinstance(safe, llm.LLMProviderError)
    assert expected_fragment in str(safe)
    assert "gsk-secret" not in str(safe)


def test_vector_store_utf8_persistence_roundtrip(tmp_path):
    store = VectorStore(dim=4)
    chunk = Chunk(
        id="c1",
        doc_id="policy",
        text="Leave policy → up to 30 days — paid annually.",
        metadata={"source": "policy.md"},
    )
    import numpy as np

    vec = np.array([[0.5, 0.5, 0.5, 0.5]], dtype=np.float32)
    store.add([chunk], vec)
    store.save(tmp_path)

    loaded = VectorStore.load(tmp_path)
    assert len(loaded) == 1
    assert loaded.chunks()[0].text == chunk.text


def test_api_health_branding_upload_persistence_and_admin_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(config.settings, "data_dir", str(tmp_path))
    monkeypatch.setattr(config.settings, "index_dir", str(tmp_path / "index"))
    monkeypatch.setattr(config.settings, "admin_key", "top-secret-admin")
    monkeypatch.setattr(api, "engine", RagEngine())
    monkeypatch.setattr(api, "enforce", lambda *a, **k: None)

    client = TestClient(api.app)

    health = client.get("/health").json()
    assert health["status"] == "ok"
    assert health["offline_mode"] is True
    assert health["llm_provider"] is None
    assert health["ingest_locked"] is True

    demo_html = client.get("/demo/").text
    assert "Evidence Intelligence" in demo_html

    # Unauthorized upload rejected with 401
    unauth = client.post(
        "/ingest/upload",
        files={"files": ("handbook.txt", b"Employees get 30 days of annual leave.", "text/plain")},
    )
    assert unauth.status_code == 401

    # Authorized upload indexes chunks and retains original file in uploads_dir
    ok = client.post(
        "/ingest/upload",
        headers={"X-Admin-Key": "top-secret-admin"},
        files={"files": ("handbook.txt", b"Employees get 30 days of annual leave.", "text/plain")},
    )
    assert ok.status_code == 200
    assert ok.json()["files_indexed"] == 1
    assert ok.json()["chunks_indexed"] >= 1
    assert list((tmp_path / "uploads").glob("*_handbook.txt"))

    # Query returns grounded offline answer + real citation
    q = client.post("/query", json={"question": "How many days of annual leave?", "mode": "hybrid", "k": 3})
    assert q.status_code == 200
    body = q.json()
    assert body["citations"][0]["doc_id"] == "handbook"
    assert body["abstained"] is False

    # Unsupported extension rejected cleanly
    bad_ext = client.post(
        "/ingest/upload",
        headers={"X-Admin-Key": "top-secret-admin"},
        files={"files": ("data.exe", b"binary", "application/octet-stream")},
    )
    assert bad_ext.status_code == 400
