"""Configuration, Groq integration, persistence, and FastAPI deployment tests."""
from __future__ import annotations

import importlib
import logging
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from evidence_grounded_doc_rag import config, llm
from evidence_grounded_doc_rag.embeddings import OpenAIEmbedder, get_embedder
from evidence_grounded_doc_rag.engine import RagEngine
from evidence_grounded_doc_rag.ingestion.pipeline import ingest_documents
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
        (SimpleNamespace(status_code=404), "unsupported or unavailable"),
        (SimpleNamespace(status_code=429), "rate limited"),
        (TimeoutError("timed out against https://api.groq.com with gsk-secret"), "timed out"),
        (RuntimeError("raw backend failure with gsk-secret"), "temporarily unavailable"),
    ],
)
def test_provider_errors_never_leak_secrets(exc, expected_fragment):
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
    assert health["llm_enabled"] is False
    assert health["llm_provider"] is None
    assert health["storage_backend"] == "memory"
    assert health["embedding_dim"] == 512
    assert health["ingest_locked"] is False
    assert health["reset_locked"] is True
    assert health["public_upload_enabled"] is True
    assert health["chunks_indexed"] == 0

    demo_html = client.get("/demo/").text
    assert "Evidence Intelligence" in demo_html
    assert "adminKey" not in demo_html
    assert "resetBtn" not in demo_html
    assert "top-secret-admin" not in demo_html

    # Public upload is allowed without X-Admin-Key and retains original file in uploads_dir
    ok = client.post(
        "/ingest/upload",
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
        files={"files": ("data.exe", b"binary", "application/octet-stream")},
    )
    assert bad_ext.status_code == 400

    # Empty / whitespace-only upload rejected cleanly without persisting empty file
    empty_up = client.post(
        "/ingest/upload",
        files={"files": ("empty.txt", b"   \n  ", "text/plain")},
    )
    assert empty_up.status_code == 400
    assert "empty" in empty_up.json()["detail"] or "No extractable text" in empty_up.json()["detail"]
    assert not list((tmp_path / "uploads").glob("*_empty.txt"))

    # Reset index remains admin-only
    assert client.post("/reset").status_code == 401
    assert client.post("/reset", headers={"X-Admin-Key": "wrong"}).status_code == 401
    assert client.post("/reset", headers={"X-Admin-Key": "top-secret-admin"}).status_code == 200


def test_empty_vector_store_load_preserves_dim(tmp_path):
    store = VectorStore(dim=512)
    store.save(tmp_path)
    loaded = VectorStore.load(tmp_path)
    assert len(loaded) == 0
    assert loaded.dim == 512


def test_reset_clears_and_closes_database_store(tmp_path, monkeypatch):
    calls = {"cleared": 0, "closed": 0}

    class FakeDbStore:
        dim = 512

        def __len__(self):
            return 3

        def chunks(self):
            return []

        def clear(self):
            calls["cleared"] += 1
            return 3

        def close(self):
            calls["closed"] += 1

        def save(self, directory):
            pass

    monkeypatch.setattr(config.settings, "data_dir", str(tmp_path))
    monkeypatch.setattr(config.settings, "index_dir", str(tmp_path / "index"))
    monkeypatch.setattr(config.settings, "admin_key", "")
    monkeypatch.setattr(api, "engine", RagEngine(store=FakeDbStore()))
    monkeypatch.setattr(api, "enforce", lambda *a, **k: None)

    resp = TestClient(api.app).post("/reset")
    assert resp.status_code == 200
    assert calls == {"cleared": 1, "closed": 1}


def test_openai_embedder_empty_texts_short_circuits(monkeypatch):
    class FailOpenAI:
        def __init__(self, **kwargs):
            self.embeddings = SimpleNamespace(
                create=lambda **kw: pytest.fail("OpenAI embeddings must not be called on empty list")
            )

    monkeypatch.setattr(config.settings, "openai_api_key", "sk-test")
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FailOpenAI))
    emb = OpenAIEmbedder()
    out = emb.embed([])
    assert out.shape == (0, emb.dim)


def test_partial_groq_config_raises_instead_of_silent_offline(monkeypatch):
    monkeypatch.setattr(config.settings, "groq_api_key", "gsk-only-key")
    monkeypatch.setattr(config.settings, "groq_chat_model", "")
    chunks = [ScoredChunk(Chunk("c1", "Annual leave is 30 days.", "leave", {}), 0.9)]
    with pytest.raises(llm.LLMProviderError, match="incomplete"):
        llm.answer("How many leave days?", chunks)


def test_pdf_pages_propagate_to_chunk_metadata_and_citations():
    store = VectorStore(dim=512)
    doc = {
        "id": "handbook",
        "text": "Page one text.\n\nPage two retention is 30 days.",
        "metadata": {
            "source": "handbook.pdf",
            "pages": [
                {"page": 1, "text": "Page one covers onboarding."},
                {"page": 2, "text": "Page two retention is 30 days."},
            ],
        },
    }
    ingest_documents([doc], store=store, embedder=get_embedder(), chunk_size=50, overlap=0)
    chunks = store.chunks()
    assert [c.metadata["page"] for c in chunks] == [1, 2]
    assert "pages" not in chunks[0].metadata

    citations = llm._citations([ScoredChunk(chunks[1], 0.95)])
    assert citations[0]["page"] == 2
    assert citations[0]["source"] == "handbook.pdf"
    assert "30 days" in citations[0]["snippet"]


def test_manifest_detects_embedder_mismatch_even_with_matching_dim(tmp_path):
    eng = RagEngine()
    eng.add_documents([{"id": "d1", "text": "Short test document for manifest check."}])
    eng.save(tmp_path)
    manifest = tmp_path / "manifest.json"
    assert manifest.is_file()

    # Simulate an index created by a different model with the same vector dim
    manifest.write_text('{"embedder": "OtherEmbedder", "embedding_model": "other", "dim": 512}', encoding="utf-8")
    with pytest.raises(RuntimeError, match="reindex"):
        RagEngine.load(tmp_path)


def test_three_grounding_and_abstention_scenarios(monkeypatch):
    eng = RagEngine()
    eng.add_documents(
        [{"id": "policy", "text": "Employees receive 30 working days of annual paid leave."}],
        chunk_size=50,
        overlap=0,
    )

    # Scenario 1: Explicitly available in document
    res1 = eng.query("How many annual paid leave days do employees receive?", mode="bm25")
    assert not res1.abstained and "30 working days" in res1.text and res1.citations[0]["doc_id"] == "policy"

    # Scenario 2: Partially available (with mocked Groq explaining supported vs missing parts)
    class FakePartialGroq:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, **kwargs):
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content="Annual paid leave is 30 working days [1], but carry-over rules are not stated in the context."
                        )
                    )
                ],
                usage=None,
            )

    monkeypatch.setattr(config.settings, "groq_api_key", "gsk-test")
    monkeypatch.setattr(config.settings, "groq_chat_model", "openai/gpt-oss-20b")
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakePartialGroq))
    llm.reset_clients()
    res2 = eng.query("How many annual leave days are given and how many carry over?", mode="bm25")
    llm.reset_clients()
    assert "30 working days" in res2.text and "not stated" in res2.text and res2.citations

    # Scenario 3: Completely absent -> similarity gate abstains without calling Groq
    monkeypatch.setattr(config.settings, "groq_api_key", "")
    monkeypatch.setattr(config.settings, "groq_chat_model", "")
    monkeypatch.setattr(config.settings, "abstain_threshold", 0.99)
    res3 = eng.query("What is the company stock ticker?")
    assert res3.abstained is True and res3.citations == []


def test_duplicate_upload_fingerprint_skips_identical_content_but_keeps_modified(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(config.settings, "data_dir", str(tmp_path))
    monkeypatch.setattr(config.settings, "index_dir", str(tmp_path / "index"))
    monkeypatch.setattr(config.settings, "admin_key", "")
    monkeypatch.setattr(api, "engine", RagEngine())
    monkeypatch.setattr(api, "enforce", lambda *a, **k: None)

    client = TestClient(api.app)
    secret_phrase = "CONFIDENTIAL_DOC_BODY_SHOULD_NOT_BE_LOGGED"
    payload_v1 = f"Version one policy: {secret_phrase}.".encode()
    payload_v2 = b"Version two policy: updated benefits allowance."

    with caplog.at_level(logging.INFO, logger="evidence_grounded_doc_rag"):
        first = client.post("/ingest/upload", files={"files": ("notes.txt", payload_v1, "text/plain")})
        dup = client.post("/ingest/upload", files={"files": ("notes.txt", payload_v1, "text/plain")})
        updated = client.post("/ingest/upload", files={"files": ("notes.txt", payload_v2, "text/plain")})

    assert first.status_code == 200 and first.json()["files_indexed"] == 1
    first_chunks = first.json()["chunks_indexed"]
    assert dup.status_code == 200
    assert dup.json()["files_indexed"] == 0
    assert dup.json()["skipped_duplicates"] == 1
    assert dup.json()["chunks_indexed"] == first_chunks

    # Different content with the same filename is indexed without overwriting existing chunks
    assert updated.status_code == 200
    assert updated.json()["files_indexed"] == 1
    assert updated.json()["skipped_duplicates"] == 0
    assert updated.json()["chunks_indexed"] > first_chunks

    log_blob = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "upload_extracted" in log_blob
    assert "ingest_pipeline_timings" in log_blob
    assert "index_persisted" in log_blob
    assert "upload_request_complete" in log_blob
    assert secret_phrase not in log_blob


def test_eval_warns_when_expected_ground_truth_docs_are_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(config.settings, "data_dir", str(tmp_path))
    monkeypatch.setattr(config.settings, "index_dir", str(tmp_path / "index"))
    monkeypatch.setattr(config.settings, "admin_key", "")
    monkeypatch.setattr(api, "engine", RagEngine())
    monkeypatch.setattr(api, "enforce", lambda *a, **k: None)

    client = TestClient(api.app)
    client.post(
        "/ingest/upload",
        files={"files": ("my_custom_pdf.txt", b"Custom PDF content unrelated to sample handbook.", "text/plain")},
    )
    eval_res = client.get("/eval").json()
    assert eval_res["recall@k"] == 0.0
    assert eval_res["ground_truth_coverage"] == 0.0
    assert eval_res["missing_expected_docs"]
    assert "None of the" in eval_res["warning"]

    # Sample corpus evaluation continues working with full ground-truth coverage
    client.post("/ingest/sample")
    sample_res = client.get("/eval").json()
    assert sample_res["ground_truth_coverage"] == 1.0
    assert sample_res["missing_expected_docs"] == []
    assert sample_res["warning"] is None
    assert sample_res["recall@k"] > 0.0
