"""Regression tests for upload concurrency, cancellation, chunking, and PDF handles."""
from __future__ import annotations

import asyncio
import importlib
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from evidence_grounded_doc_rag import config
from evidence_grounded_doc_rag.engine import RagEngine
from evidence_grounded_doc_rag.ingestion.chunker import chunk_text
from evidence_grounded_doc_rag.ingestion.loaders import load_pdf
from evidence_grounded_doc_rag.store import Chunk, VectorStore

api = importlib.import_module("evidence_grounded_doc_rag.api.app")


def _make_pdf_bytes(pages: list[str]) -> bytes:
    """Build a minimal valid multi-page PDF with extractable text per page."""
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(len(pages)))
    objects: list[bytes] = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        f"2 0 obj\n<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>\nendobj\n".encode(),
        b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]
    for i, text in enumerate(pages):
        page_id = 4 + 2 * i
        content_id = 5 + 2 * i
        safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({safe}) Tj ET".encode("latin-1", errors="replace")
        objects.append(
            f"{page_id} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>\nendobj\n".encode()
        )
        objects.append(
            f"{content_id} 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode()
            + stream
            + b"\nendstream\nendobj\n"
        )
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode())
    out.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode()
    )
    return bytes(out)


@pytest.fixture
def isolated_api(tmp_path, monkeypatch):
    """Configure an isolated temp-dir engine and lock so data/index is never touched."""
    monkeypatch.setattr(config.settings, "data_dir", str(tmp_path))
    monkeypatch.setattr(config.settings, "index_dir", str(tmp_path / "index"))
    monkeypatch.setattr(config.settings, "admin_key", "")
    monkeypatch.setattr(config.settings, "hosted", False)
    eng = RagEngine()
    monkeypatch.setattr(api, "engine", eng)
    monkeypatch.setattr(api, "index_lock", asyncio.Lock())
    monkeypatch.setattr(api, "_active_index_future", None)
    monkeypatch.setattr(api, "enforce", lambda *a, **k: None)
    return eng


def _async_client():
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test")


async def test_twenty_consecutive_uploads_succeed_without_hang(isolated_api, caplog):
    prev_chunks = 0
    with caplog.at_level(logging.INFO, logger="evidence_grounded_doc_rag"):
        async with _async_client() as c:
            for i in range(20):
                body = f"Policy revision {i}. Employees follow procedure step {i} during release."
                resp = await c.post(
                    "/ingest/upload",
                    files=[("files", (f"policy_{i:02d}.txt", body.encode(), "text/plain"))],
                )
                assert resp.status_code == 200, resp.text
                payload = resp.json()
                assert payload["files_indexed"] == 1
                assert payload["chunks_indexed"] > prev_chunks
                prev_chunks = payload["chunks_indexed"]

    assert isolated_api.store._vectors.shape[0] == len(isolated_api.store.chunks()) == prev_chunks
    logs = "\n".join(r.getMessage() for r in caplog.records)
    for event in (
        "upload_request_started",
        "upload_extract_started",
        "upload_extracted",
        "index_lock_acquired",
        "ingest_chunking_complete",
        "ingest_embedding_started",
        "ingest_pipeline_timings",
        "index_save_started",
        "index_persisted",
        "upload_request_complete",
    ):
        assert event in logs


async def test_repeated_multipage_pdf_uploads(isolated_api, tmp_path):
    pytest.importorskip("pypdf")
    prev_chunks = 0
    async with _async_client() as c:
        for i in range(5):
            long_table = " ".join(f"row_{i}_{j}" for j in range(160))
            pdf_bytes = _make_pdf_bytes(
                [
                    f"Document {i} page one summary text.",
                    f"Document {i} page two architecture notes.",
                    f"Document {i} page three table {long_table}",
                    f"Document {i} page four retention period is {10 + i} days.",
                ]
            )
            resp = await c.post(
                "/ingest/upload",
                files=[("files", (f"guide_{i}.pdf", pdf_bytes, "application/pdf"))],
            )
            assert resp.status_code == 200, resp.text
            data = resp.json()
            assert data["files_indexed"] == 1
            assert data["chunks_indexed"] > prev_chunks
            prev_chunks = data["chunks_indexed"]

    pages = {ch.metadata.get("page") for ch in isolated_api.store.chunks()}
    assert {1, 2, 3, 4} <= pages
    assert (tmp_path / "index" / "vectors.npy").is_file()
    assert len(list((tmp_path / "uploads").glob("*.pdf"))) == 5


async def test_cancellation_keeps_index_lock_until_worker_finishes(isolated_api, monkeypatch, caplog):
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    real_embed = isolated_api.embedder.embed

    def slow_embed(texts):
        if any("Slow first document" in t for t in texts):
            started.set()
            assert release.wait(timeout=5.0)
            out = real_embed(texts)
            finished.set()
            return out
        return real_embed(texts)

    monkeypatch.setattr(isolated_api.embedder, "embed", slow_embed)

    with caplog.at_level(logging.INFO, logger="evidence_grounded_doc_rag"):
        async with _async_client() as c:
            t1 = asyncio.create_task(
                c.post(
                    "/ingest/upload",
                    files=[("files", ("slow.txt", b"Slow first document in worker.", "text/plain"))],
                )
            )
            await asyncio.to_thread(started.wait, 2.0)
            assert started.is_set()

            # Cancel the outer HTTP coroutine while worker thread is blocked in embed().
            t1.cancel()
            await asyncio.sleep(0.05)

            # index_lock MUST remain held until the background thread completes.
            assert api.index_lock.locked()
            assert not finished.is_set()

            t2 = asyncio.create_task(
                c.post(
                    "/ingest/upload",
                    files=[("files", ("fast.txt", b"Second document waits safely.", "text/plain"))],
                )
            )
            await asyncio.sleep(0.05)
            assert not t2.done()

            release.set()
            with pytest.raises(asyncio.CancelledError):
                await t1
            r2 = await t2

    assert r2.status_code == 200
    assert finished.is_set()
    doc_ids = {ch.doc_id for ch in isolated_api.store.chunks()}
    assert {"slow", "fast"} == doc_ids
    assert isolated_api.store._vectors.shape[0] == len(isolated_api.store.chunks())
    logs = "\n".join(r.getMessage() for r in caplog.records)
    assert "index_worker_cancelled" in logs
    assert "index_worker_finished_after_cancel" in logs


async def test_second_upload_waits_for_active_worker_and_serializes_writes(
    isolated_api, monkeypatch, caplog
):
    entered = threading.Event()
    release = threading.Event()
    active = 0
    max_active = 0
    guard = threading.Lock()
    real_index = api._index_documents

    def synchronized_index(eng, docs, chunk_size, overlap):
        nonlocal active, max_active
        with guard:
            active += 1
            max_active = max(max_active, active)
        try:
            if docs[0]["id"] == "first":
                entered.set()
                assert release.wait(timeout=5.0)
            return real_index(eng, docs, chunk_size, overlap)
        finally:
            with guard:
                active -= 1

    monkeypatch.setattr(api, "_index_documents", synchronized_index)

    with caplog.at_level(logging.INFO, logger="evidence_grounded_doc_rag"):
        async with _async_client() as c:
            t1 = asyncio.create_task(
                c.post(
                    "/ingest/upload",
                    files=[("files", ("first.txt", b"First upload payload.", "text/plain"))],
                )
            )
            await asyncio.to_thread(entered.wait, 2.0)
            t2 = asyncio.create_task(
                c.post(
                    "/ingest/upload",
                    files=[("files", ("second.txt", b"Second upload payload.", "text/plain"))],
                )
            )
            await asyncio.sleep(0.05)
            assert not t2.done()
            release.set()
            r1, r2 = await asyncio.gather(t1, t2)

    assert r1.status_code == 200 and r2.status_code == 200
    assert max_active == 1
    assert "index_lock_waiting" in "\n".join(r.getMessage() for r in caplog.records)


async def test_concurrent_query_during_ingestion_stays_consistent(isolated_api, monkeypatch):
    isolated_api.add_documents([{"id": "seed", "text": "Deployments run daily at noon."}])
    in_embed = threading.Event()
    release_embed = threading.Event()
    real_embed = isolated_api.embedder.embed

    def slow_embed(texts):
        in_embed.set()
        release_embed.wait(timeout=5.0)
        return real_embed(texts)

    monkeypatch.setattr(isolated_api.embedder, "embed", slow_embed)

    async with _async_client() as c:
        up = asyncio.create_task(
            c.post(
                "/ingest/upload",
                files=[("files", ("extra.txt", b"Quarterly reviews occur in March.", "text/plain"))],
            )
        )
        await asyncio.to_thread(in_embed.wait, 2.0)
        queries = await asyncio.gather(
            *[
                c.post("/query", json={"question": "When do deployments run?", "k": 3})
                for _ in range(5)
            ]
        )
        release_embed.set()
        up_resp = await up

    assert up_resp.status_code == 200
    assert all(q.status_code == 200 for q in queries)

    # Directly stress VectorStore thread safety with concurrent writers and readers.
    store = VectorStore(dim=4)
    errors: list[Exception] = []

    def writer(n: int) -> None:
        try:
            for j in range(10):
                ch = [Chunk(id=f"{n}-{j}", text=f"chunk {n} {j}", doc_id="d", metadata={})]
                vec = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
                store.add(ch, vec)
        except Exception as exc:  # noqa: BLE001 - record any concurrent write error
            errors.append(exc)

    def reader() -> None:
        try:
            q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            for _ in range(40):
                store.search(q, k=5)
                _ = len(store.chunks())
                time.sleep(0.001)
        except Exception as exc:  # noqa: BLE001 - record any concurrent read error
            errors.append(exc)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [
            pool.submit(writer, 1),
            pool.submit(writer, 2),
            pool.submit(reader),
            pool.submit(reader),
        ]
        for f in futs:
            f.result()
    assert errors == []
    assert len(store.chunks()) == store._vectors.shape[0] == 20


async def test_reset_during_active_upload_waits_for_completion(isolated_api, monkeypatch):
    started = threading.Event()
    release = threading.Event()
    order: list[str] = []
    real_index = api._index_documents

    def slow_index(eng, docs, chunk_size, overlap):
        started.set()
        assert release.wait(timeout=5.0)
        order.append("upload_done")
        return real_index(eng, docs, chunk_size, overlap)

    monkeypatch.setattr(api, "_index_documents", slow_index)

    async with _async_client() as c:
        up = asyncio.create_task(
            c.post(
                "/ingest/upload",
                files=[("files", ("doc.txt", b"Important content before reset.", "text/plain"))],
            )
        )
        await asyncio.to_thread(started.wait, 2.0)
        rst = asyncio.create_task(c.post("/reset"))
        await asyncio.sleep(0.05)
        assert not rst.done()

        release.set()
        up_res = await up
        rst_res = await rst
        order.append("reset_done")

    assert up_res.status_code == 200
    assert rst_res.status_code == 200
    assert order == ["upload_done", "reset_done"]
    assert len(api.engine.store) == 0


def test_chunk_text_bounds_long_punctuation_less_text():
    long_table = " ".join(f"cell{i}" for i in range(250))
    chunks = chunk_text(long_table, chunk_size=100, overlap=20)
    assert len(chunks) == 3
    words_per_chunk = [c.split() for c in chunks]
    assert all(len(w) <= 100 for w in words_per_chunk)
    assert len(words_per_chunk[0]) == 100
    assert len(words_per_chunk[1]) == 100
    assert words_per_chunk[0][-20:] == words_per_chunk[1][:20]
    assert words_per_chunk[1][-20:] == words_per_chunk[2][:20]

    # Ordinary sentence chunking remains sentence-packed with overlap.
    prose = "One two three. Four five six. Seven eight nine. Ten eleven twelve."
    prose_chunks = chunk_text(prose, chunk_size=6, overlap=2)
    assert prose_chunks == [
        "One two three. Four five six.",
        "five six. Seven eight nine.",
        "eight nine. Ten eleven twelve.",
    ]

    with pytest.raises(ValueError, match="overlap"):
        chunk_text("hello world", chunk_size=10, overlap=-1)


def test_pdf_file_handle_closed_and_temp_files_cleaned(isolated_api, tmp_path):
    pytest.importorskip("pypdf")
    pdf_path = tmp_path / "handle_check.pdf"
    pdf_path.write_bytes(_make_pdf_bytes(["Deterministic handle close test."]))

    doc = load_pdf(pdf_path)
    assert "Deterministic handle close test." in doc["text"]
    # Immediately unlink the file; on Windows an unclosed handle fails with PermissionError.
    pdf_path.unlink()
    assert not pdf_path.exists()

    # Corrupt PDF upload must return 400 and leave no saved upload behind.
    client = TestClient(api.app)
    bad = client.post(
        "/ingest/upload",
        files=[("files", ("corrupt.pdf", b"not-a-valid-pdf", "application/pdf"))],
    )
    assert bad.status_code == 400
    assert not (tmp_path / "uploads").exists() or not list((tmp_path / "uploads").glob("*"))
