"""Tests for the streaming /query/stream endpoint."""
import importlib
import json
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from evidence_grounded_doc_rag.api.app import app
from evidence_grounded_doc_rag.engine import RagEngine

# Not `import evidence_grounded_doc_rag.api.app as api_module`: evidence_grounded_doc_rag.api re-exports `app`,
# so that attribute path resolves to the FastAPI object, not the module, and
# seeding `api_module.engine` would silently do nothing.
api_module = importlib.import_module("evidence_grounded_doc_rag.api.app")

_DOC = {"id": "d1", "text": "Engineers get 25 vacation days per year."}


@pytest.fixture
def client(tmp_path, monkeypatch):
    """TestClient with an isolated index_dir and seeded engine.

    Points ``settings.index_dir`` to ``tmp_path`` BEFORE entering ``TestClient(app)``
    so lifespan startup does not read the local ``data/index`` directory, then
    seeds ``api_module.engine`` AFTER lifespan so tests run against ``_DOC``.
    """
    monkeypatch.setattr(api_module.settings, "data_dir", str(tmp_path))
    monkeypatch.setattr(api_module.settings, "index_dir", str(tmp_path / "index"))
    with TestClient(app) as c:
        eng = RagEngine()
        eng.add_documents([_DOC])
        monkeypatch.setattr(api_module, "engine", eng)
        yield c


def test_stream_returns_sse_events(client):
    resp = client.post("/query/stream", json={"question": "How many vacation days?", "k": 3})
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]

    lines = [ln for ln in resp.text.splitlines() if ln.startswith("data: ")]
    assert len(lines) >= 2  # at least one token + final done event

    events = [json.loads(ln[len("data: "):]) for ln in lines]
    done_events = [e for e in events if e.get("done")]
    token_events = [e for e in events if "token" in e]

    assert len(done_events) == 1
    assert "citations" in done_events[0]
    assert len(token_events) >= 1


def test_stream_409_when_empty(client):
    # Simulate empty index by patching store length on the live engine.
    with patch.object(type(api_module.engine.store), "__len__", return_value=0):
        resp = client.post("/query/stream", json={"question": "anything", "k": 3})
    assert resp.status_code == 409
