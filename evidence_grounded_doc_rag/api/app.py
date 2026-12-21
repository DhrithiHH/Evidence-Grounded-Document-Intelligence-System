"""FastAPI surface for the RAG engine: ingest, query, stream, stats, health."""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import tempfile
import threading
import time
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query, Request, UploadFile
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

from .. import tracing
from ..config import settings
from ..engine import RagEngine
from ..eval import evaluate
from ..eval.harness import load_cases
from ..ingestion.loaders import _LOADERS, load_file
from ..llm import ABSTAIN_TEXT, LLMProviderError, answer_stream_async
from ..retrieval import RetrievalMode, Retriever
from .ratelimit import enforce

_STATIC_DIR = Path(__file__).resolve().parent / "static"
_SAMPLE_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "docs"
_READ_CHUNK = 64 * 1024
_logger = logging.getLogger(__name__)


def _configure_package_logging() -> None:
    """Ensure package INFO timings are visible under Uvicorn without duplicating test logs."""
    pkg_logger = logging.getLogger("evidence_grounded_doc_rag")
    if pkg_logger.level == logging.NOTSET:
        pkg_logger.setLevel(logging.INFO)
    if not pkg_logger.handlers and not logging.getLogger().handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s"))
        pkg_logger.addHandler(handler)


_configure_package_logging()

# Replaced by lifespan; initialised here so the name always exists (e.g. in tests).
engine: RagEngine = RagEngine()

# Serialises every index mutation (add_documents, save, engine swaps): the store is not
# safe for concurrent writers. Always read `engine` after acquiring it, so a write never
# lands on an engine that a concurrent /reset has just replaced.
index_lock = asyncio.Lock()
_index_worker_lock = threading.RLock()
_active_index_future: asyncio.Future | None = None


def _run_with_worker_lock(fn, *args):
    with _index_worker_lock:
        return fn(*args)


async def _await_active_worker(op_name: str) -> None:
    global _active_index_future
    worker = _active_index_future
    if worker is None or worker.done():
        return
    try:
        loop = asyncio.get_running_loop()
        if worker.get_loop() is loop:
            _logger.info("index_waiting_orphaned_worker op=%s", op_name)
            await asyncio.shield(worker)
    except RuntimeError:
        pass
    finally:
        if _active_index_future is worker and worker.done():
            _active_index_future = None


@asynccontextmanager
async def _acquire_index_lock(op_name: str):
    t_wait = time.perf_counter()
    if index_lock.locked():
        _logger.info("index_lock_waiting op=%s", op_name)
    async with index_lock:
        await _await_active_worker(op_name)
        wait_ms = round((time.perf_counter() - t_wait) * 1000, 2)
        _logger.info("index_lock_acquired op=%s lock_wait_ms=%.2f", op_name, wait_ms)
        yield


async def _run_worker_shielded(op_name: str, fn, *args):
    """Run a blocking index mutation in a worker thread without releasing index_lock early
    if the calling coroutine is cancelled (for example on client timeout or disconnect).
    """
    global _active_index_future
    worker = asyncio.ensure_future(asyncio.to_thread(_run_with_worker_lock, fn, *args))
    _active_index_future = worker
    t0 = time.perf_counter()
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        _logger.warning(
            "index_worker_cancelled op=%s elapsed_ms=%.2f waiting_for_worker=true",
            op_name,
            elapsed_ms,
        )
        try:
            await asyncio.shield(worker)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - log worker failure during cancel cleanup
            _logger.error(
                "index_worker_failed_after_cancel op=%s error=%s",
                op_name,
                type(exc).__name__,
            )
        else:
            _logger.info(
                "index_worker_finished_after_cancel op=%s total_elapsed_ms=%.2f",
                op_name,
                round((time.perf_counter() - t0) * 1000, 2),
            )
        raise
    except Exception as exc:
        _logger.error(
            "index_worker_failed op=%s elapsed_ms=%.2f error=%s",
            op_name,
            round((time.perf_counter() - t0) * 1000, 2),
            type(exc).__name__,
        )
        raise
    finally:
        if _active_index_future is worker and worker.done():
            _active_index_future = None


def _load_sample_docs() -> list[dict]:
    """Parse the bundled sample corpus (blocking)."""
    files = sorted(p for p in _SAMPLE_DIR.iterdir() if p.suffix.lower() in _LOADERS)
    docs = []
    for p in files:
        doc = load_file(p)
        doc.setdefault("metadata", {})["ingest_fingerprint"] = (
            f"sample:{doc['id']}:120:20:{int(settings.contextual)}"
        )
        docs.append(doc)
    return docs


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    _configure_package_logging()
    tracing.setup_from_env()  # no-op unless LUMEN_TRACING is set
    index = Path(settings.index_dir)

    def _startup_sync() -> RagEngine:
        if hasattr(engine.store, "close"):
            engine.store.close()
        if settings.store.lower() != "memory" or (index / "chunks.json").exists():
            loaded = RagEngine.load(index)
        else:
            loaded = RagEngine()
        # The hosted demo locks visitor ingestion, so it starts with the sample corpus
        # instead of an empty index (LUMEN_SEED_SAMPLE; on by default when hosted).
        if settings.seed_sample and len(loaded.store) == 0 and _SAMPLE_DIR.is_dir():
            docs = _load_sample_docs()
            _index_documents(loaded, docs, 120, 20)
        return loaded

    async with _acquire_index_lock("startup"):
        engine = await _run_worker_shielded("startup", _startup_sync)
    try:
        yield
    finally:
        def _shutdown_sync() -> None:
            if hasattr(engine.store, "close"):
                engine.store.close()

        async with _acquire_index_lock("shutdown"):
            await _run_worker_shielded("shutdown", _shutdown_sync)


app = FastAPI(
    title="Evidence-Grounded Document Intelligence System",
    version="0.1.0",
    description=(
        "Evidence Intelligence: ingest documents, retrieve with vector/BM25/hybrid search, "
        "and answer only from cited indexed evidence."
    ),
    lifespan=lifespan,
)

if _STATIC_DIR.is_dir():
    app.mount("/demo", StaticFiles(directory=_STATIC_DIR, html=True), name="demo")


_MAX_DOC_CHARS = 2_000_000  # ~2M chars per document
_MAX_DOCS_PER_REQUEST = 100


def ingest_locked() -> bool:
    """Public file upload and sample loading are enabled without an admin key."""
    return False


def reset_locked() -> bool:
    """True when destructive/admin routes (/reset, /ingest) require ADMIN_KEY or are locked."""
    return bool(settings.admin_key) or settings.hosted


def admin_denial(provided: str) -> int | None:
    """Status code that refuses a protected administrative mutation, or None to allow it.

    ADMIN_KEY set: the caller must send it (401 otherwise). Not set: refused when
    hosted (403, so a public deployment is never left open to resets), allowed locally.
    """
    admin_key = settings.admin_key
    if admin_key:
        return None if hmac.compare_digest(provided.encode(), admin_key.encode()) else 401
    return 403 if settings.hosted else None


def require_admin(request: Request) -> None:
    """Dependency guarding administrative routes (/reset, /ingest)."""
    status = admin_denial(request.headers.get("x-admin-key", ""))
    if status == 401:
        # Throttle key guessing: failed attempts share one bucket per client.
        enforce(request, "admin-auth", limit=5, window_s=60)
        raise HTTPException(status_code=401, detail="Missing or invalid X-Admin-Key header.")
    if status == 403:
        raise HTTPException(
            status_code=403,
            detail="Administrative operation is locked on the public demo (no ADMIN_KEY configured).",
        )


def check_chunking(chunk_size: int, overlap: int) -> None:
    """Raise ValueError unless chunk_size and overlap are within the configured bounds."""
    lo, hi = settings.min_chunk_size, settings.max_chunk_size
    if not lo <= chunk_size <= hi:
        raise ValueError(f"chunk_size must be between {lo} and {hi}")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")


class Document(BaseModel):
    id: str | None = None
    text: str = Field(min_length=1, max_length=_MAX_DOC_CHARS)
    metadata: dict = Field(default_factory=dict)


class IngestRequest(BaseModel):
    documents: list[Document] = Field(max_length=_MAX_DOCS_PER_REQUEST)
    chunk_size: int = 120
    overlap: int = 20

    @model_validator(mode="after")
    def _bounded_chunking(self) -> IngestRequest:
        check_chunking(self.chunk_size, self.overlap)  # ValueError -> 422
        return self


class QueryRequest(BaseModel):
    question: str = Field(min_length=1)
    k: int = Field(default=5, ge=1, le=20)
    mode: RetrievalMode = "hybrid"


@app.get("/")
def root():
    from fastapi.responses import RedirectResponse

    return RedirectResponse(url="/demo/")


@app.get("/health")
def health() -> dict:
    emb = engine.embedder
    return {
        "status": "ok",
        "offline_mode": settings.offline,
        "llm_enabled": settings.llm_enabled,
        "llm_provider": "groq" if settings.llm_enabled else None,
        # Which embedder is live, so the demo UI can say what it is running on.
        "embedder": type(emb).__name__,
        "embedding_model": getattr(emb, "model_name", None),
        "embedding_dim": engine.store.dim,
        "storage_backend": settings.store.lower(),
        "abstain_threshold": settings.abstain_threshold,
        "reader": settings.reader_model or None,
        "reader_threshold": settings.reader_threshold if settings.reader_model else None,
        # Public file upload is enabled; reset and direct /ingest remain admin-protected.
        "ingest_locked": ingest_locked(),
        "reset_locked": reset_locked(),
        "public_upload_enabled": True,
        "chunks_indexed": len(engine.store),
    }


@app.get("/stats")
def stats() -> dict:
    return {"chunks_indexed": len(engine.store), "embedding_dim": engine.store.dim}


@app.post("/ingest", dependencies=[Depends(require_admin)])
async def ingest(req: IngestRequest, request: Request) -> dict:
    enforce(request, "ingest", limit=10, window_s=60)
    docs = [d.model_dump() for d in req.documents]
    async with _acquire_index_lock("ingest"):
        total = await _run_worker_shielded(
            "ingest", _index_documents, engine, docs, req.chunk_size, req.overlap
        )
    return {"chunks_indexed": total}


@app.post("/query")
async def query(req: QueryRequest, request: Request) -> dict:
    enforce(request, "query", limit=30, window_s=60)
    if len(engine.store) == 0:
        raise HTTPException(status_code=409, detail="Index is empty. Ingest documents first.")
    try:
        result = await engine.aquery(req.question, k=req.k, mode=req.mode)
    except LLMProviderError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {
        "answer": result.text,
        "citations": result.citations,
        "abstained": result.abstained,
        "confidence": result.confidence,
        "answerability": result.answerability,
    }


def _validate_upload_content(data: bytes, filename: str, suffix: str) -> None:
    """Validate basic file signatures instead of trusting filenames or MIME types alone."""
    safe_name = Path(filename).name or "upload"
    if not data:
        raise HTTPException(status_code=400, detail=f"Uploaded file {safe_name} is empty.")
    if suffix == ".pdf" and b"%PDF-" not in data[:1024]:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid PDF content in {safe_name}: missing %PDF- header.",
        )
    if suffix == ".docx" and data[:4] != b"PK\x03\x04":
        raise HTTPException(
            status_code=400,
            detail=f"Invalid DOCX content in {safe_name}.",
        )
    if suffix in {".txt", ".md", ".html", ".htm"} and b"\x00" in data:
        raise HTTPException(
            status_code=400,
            detail=f"Binary content is not allowed for {safe_name}.",
        )


def _load_upload(data: bytes, filename: str, suffix: str) -> dict:
    """Parse one uploaded file into a document (blocking, Windows-safe temp file)."""
    _validate_upload_content(data, filename, suffix)
    t0 = time.perf_counter()
    _logger.info("upload_extract_started suffix=%s bytes=%d", suffix, len(data))
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        tmp.flush()
        temp_name = tmp.name
    try:
        try:
            doc = load_file(temp_name)
        except ImportError as e:  # optional loader extra not installed
            extract_ms = round((time.perf_counter() - t0) * 1000, 2)
            _logger.warning(
                "upload_extract_failed suffix=%s bytes=%d extract_ms=%.2f error=%s",
                suffix,
                len(data),
                extract_ms,
                type(e).__name__,
            )
            raise HTTPException(status_code=400, detail=str(e)) from e
        except Exception as e:
            extract_ms = round((time.perf_counter() - t0) * 1000, 2)
            _logger.warning(
                "upload_extract_failed suffix=%s bytes=%d extract_ms=%.2f error=%s",
                suffix,
                len(data),
                extract_ms,
                type(e).__name__,
            )
            raise HTTPException(
                status_code=400,
                detail=f"Could not parse uploaded file {Path(filename).name or 'upload'}: {type(e).__name__}",
            ) from e
    finally:
        Path(temp_name).unlink(missing_ok=True)
    extract_ms = round((time.perf_counter() - t0) * 1000, 2)
    safe_name = Path(filename).name or "upload"
    if not doc["text"].strip():
        _logger.warning(
            "upload_extract_empty suffix=%s bytes=%d extract_ms=%.2f",
            suffix,
            len(data),
            extract_ms,
        )
        raise HTTPException(status_code=400, detail=f"No extractable text found in {safe_name}.")
    doc["id"] = Path(safe_name).stem or "upload"
    doc["metadata"]["source"] = safe_name
    doc["metadata"]["content_sha256"] = hashlib.sha256(data).hexdigest()
    pages = len(doc["metadata"].get("pages") or []) or 1
    _logger.info(
        "upload_extracted suffix=%s bytes=%d pages=%d chars=%d extract_ms=%.2f",
        suffix,
        len(data),
        pages,
        len(doc["text"]),
        extract_ms,
    )
    return doc


def _persist_upload(data: bytes, filename: str, suffix: str) -> None:
    """Retain accepted originals outside the source tree for index traceability."""
    destination = settings.uploads_dir
    destination.mkdir(parents=True, exist_ok=True)
    stem = Path(filename).stem or "upload"
    safe_stem = "".join(char for char in stem if char.isalnum() or char in "-_ ").strip() or "upload"
    target = destination / f"{uuid.uuid4().hex}_{safe_stem}{suffix}"
    with tempfile.NamedTemporaryFile(dir=destination, delete=False) as tmp:
        tmp.write(data)
        temp_name = tmp.name
    try:
        Path(temp_name).replace(target)
    finally:
        Path(temp_name).unlink(missing_ok=True)


def _index_documents(eng: RagEngine, docs: list[dict], chunk_size: int, overlap: int) -> int:
    """Embed, store and persist documents (blocking)."""
    t_index = time.perf_counter()
    before = len(eng.store)
    _logger.info(
        "index_documents_started docs=%d before_chunks=%d chunk_size=%d overlap=%d",
        len(docs),
        before,
        chunk_size,
        overlap,
    )
    try:
        total = eng.add_documents(docs, chunk_size=chunk_size, overlap=overlap)
        _logger.info("index_save_started docs=%d total_chunks=%d", len(docs), total)
        t_save = time.perf_counter()
        eng.save()
    except Exception as exc:
        _logger.error(
            "index_documents_failed docs=%d elapsed_ms=%.2f error=%s",
            len(docs),
            round((time.perf_counter() - t_index) * 1000, 2),
            type(exc).__name__,
        )
        raise
    save_ms = round((time.perf_counter() - t_save) * 1000, 2)
    index_ms = round((time.perf_counter() - t_index) * 1000, 2)
    _logger.info(
        "index_persisted docs=%d new_chunks=%d total_chunks=%d save_ms=%.2f index_ms=%.2f",
        len(docs),
        total - before,
        total,
        save_ms,
        index_ms,
    )
    return total


async def _read_bounded(f: UploadFile, limit: int) -> bytes:
    """Read an upload in chunks, refusing with 413 as soon as it passes `limit` bytes."""
    parts: list[bytes] = []
    size = 0
    while chunk := await f.read(_READ_CHUNK):
        size += len(chunk)
        if size > limit:
            raise HTTPException(
                status_code=413,
                detail=f"{f.filename} exceeds the {limit // (1024 * 1024)}MB upload limit",
            )
        parts.append(chunk)
    return b"".join(parts)


@app.post("/ingest/upload")
async def ingest_upload(
    request: Request, files: list[UploadFile], chunk_size: int = 120, overlap: int = 20
) -> dict:
    enforce(request, "ingest", limit=10, window_s=60)
    try:
        check_chunking(chunk_size, overlap)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    if not files:
        raise HTTPException(status_code=400, detail="At least one file is required.")
    if len(files) > settings.max_upload_files:
        raise HTTPException(
            status_code=413, detail=f"At most {settings.max_upload_files} files per upload"
        )
    t_req = time.perf_counter()
    _logger.info(
        "upload_request_started files=%d chunk_size=%d overlap=%d",
        len(files),
        chunk_size,
        overlap,
    )
    new_docs: list[dict] = []
    skipped = 0
    total = len(engine.store)
    persist_ms = 0.0
    try:
        parsed: list[tuple[dict, bytes, str, str]] = []
        for f in files:
            suffix = Path(f.filename or "").suffix.lower()
            if suffix not in _LOADERS:
                raise HTTPException(status_code=400, detail=f"Unsupported file type: {f.filename}")
            data = await _read_bounded(f, settings.max_upload_bytes)
            # Parsing (PDF/DOCX can be heavy) and indexing (embedding calls) block: run them off the loop.
            doc = await asyncio.to_thread(_load_upload, data, f.filename or "", suffix)
            fingerprint = (
                f"{doc['id']}:{doc['metadata']['content_sha256']}:"
                f"{chunk_size}:{overlap}:{int(settings.contextual)}"
            )
            doc["metadata"]["ingest_fingerprint"] = fingerprint
            parsed.append((doc, data, f.filename or "", suffix))

        async with _acquire_index_lock("ingest_upload"):
            eng = engine
            existing_fps = {
                c.metadata.get("ingest_fingerprint")
                for c in eng.store.chunks()
                if c.metadata.get("ingest_fingerprint")
            }
            to_persist: list[tuple[bytes, str, str]] = []
            for doc, data, fname, suffix in parsed:
                fp = doc["metadata"]["ingest_fingerprint"]
                if fp in existing_fps:
                    skipped += 1
                    continue
                existing_fps.add(fp)
                new_docs.append(doc)
                to_persist.append((data, fname, suffix))

            if new_docs:
                total = await _run_worker_shielded(
                    "ingest_upload", _index_documents, eng, new_docs, chunk_size, overlap
                )
            else:
                total = len(eng.store)

        if to_persist:
            t_persist = time.perf_counter()
            for data, fname, suffix in to_persist:
                await asyncio.to_thread(_persist_upload, data, fname, suffix)
            persist_ms = round((time.perf_counter() - t_persist) * 1000, 2)
    except asyncio.CancelledError:
        _logger.warning(
            "upload_request_cancelled files=%d elapsed_ms=%.2f",
            len(files),
            round((time.perf_counter() - t_req) * 1000, 2),
        )
        raise
    except HTTPException as exc:
        _logger.warning(
            "upload_request_rejected status=%d files=%d elapsed_ms=%.2f",
            exc.status_code,
            len(files),
            round((time.perf_counter() - t_req) * 1000, 2),
        )
        raise
    except Exception as exc:
        _logger.error(
            "upload_request_failed files=%d elapsed_ms=%.2f error=%s",
            len(files),
            round((time.perf_counter() - t_req) * 1000, 2),
            type(exc).__name__,
        )
        raise

    total_ms = round((time.perf_counter() - t_req) * 1000, 2)
    _logger.info(
        "upload_request_complete files_submitted=%d files_indexed=%d skipped_duplicates=%d "
        "total_chunks=%d persist_uploads_ms=%.2f total_ms=%.2f",
        len(files),
        len(new_docs),
        skipped,
        total,
        persist_ms,
        total_ms,
    )
    return {"files_indexed": len(new_docs), "skipped_duplicates": skipped, "chunks_indexed": total}


@app.post("/ingest/sample")
async def ingest_sample(request: Request) -> dict:
    enforce(request, "ingest", limit=10, window_s=60)
    if not _SAMPLE_DIR.is_dir():
        raise HTTPException(status_code=404, detail="Bundled sample corpus not found.")
    docs = await asyncio.to_thread(_load_sample_docs)
    async with _acquire_index_lock("ingest_sample"):
        eng = engine
        existing_fps = {
            c.metadata.get("ingest_fingerprint")
            for c in eng.store.chunks()
            if c.metadata.get("ingest_fingerprint")
        }
        existing_doc_ids = {c.doc_id for c in eng.store.chunks()}
        new_docs = [
            d
            for d in docs
            if d["metadata"].get("ingest_fingerprint") not in existing_fps
            and d["id"] not in existing_doc_ids
        ]
        skipped = len(docs) - len(new_docs)
        if new_docs:
            total = await _run_worker_shielded(
                "ingest_sample", _index_documents, eng, new_docs, 120, 20
            )
        else:
            total = len(eng.store)
    return {"files_indexed": len(new_docs), "skipped_duplicates": skipped, "chunks_indexed": total}


@app.post("/reset", dependencies=[Depends(require_admin)])
async def reset(request: Request) -> dict:
    # Wipes the (single, shared) index. require_admin gates it (ADMIN_KEY, or
    # refused when hosted without one) and throttles failed key attempts.
    enforce(request, "reset", limit=5, window_s=60)

    global engine

    def _do_reset(eng: RagEngine) -> RagEngine:
        if hasattr(eng.store, "clear"):
            eng.store.clear()
        if hasattr(eng.store, "close"):
            eng.store.close()
        fresh = RagEngine()
        fresh.save()
        return fresh

    async with _acquire_index_lock("reset"):
        engine = await _run_worker_shielded("reset", _do_reset, engine)
    return {"status": "reset"}


_EVAL_DIR = Path(__file__).resolve().parent.parent.parent / "data"


@app.get("/eval")
def run_eval(request: Request, dataset: str = "eval.jsonl", k: int = Query(default=5, ge=1, le=50)) -> dict:
    enforce(request, "query", limit=30, window_s=60)
    path = (_EVAL_DIR / dataset).resolve()
    if path != _EVAL_DIR and _EVAL_DIR not in path.parents:
        raise HTTPException(status_code=400, detail="Invalid dataset path")
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"Eval set not found: {dataset}")
    if len(engine.store) == 0:
        raise HTTPException(status_code=409, detail="Index is empty. Ingest documents first.")
    cases = load_cases(path)
    report = evaluate(Retriever(engine.store, engine.embedder), cases, k=k)
    indexed_docs = {c.doc_id for c in engine.store.chunks()}
    expected_docs = {doc_id for case in cases if case.answerable for doc_id in case.relevant_doc_ids}
    matched_docs = expected_docs & indexed_docs
    missing_docs = sorted(expected_docs - indexed_docs)
    coverage = round(len(matched_docs) / len(expected_docs), 4) if expected_docs else 1.0
    warning = None
    if expected_docs and not matched_docs:
        warning = (
            f"None of the {len(expected_docs)} expected ground-truth document(s) for '{dataset}' "
            "are currently indexed. Metrics are 0 because this dataset has no labels matching the "
            "uploaded documents."
        )
    elif missing_docs:
        warning = (
            f"{len(missing_docs)} of {len(expected_docs)} expected ground-truth document(s) for "
            f"'{dataset}' are missing from the current index."
        )
    return report.as_dict() | {
        "per_case": report.per_case,
        "ground_truth_coverage": coverage,
        "missing_expected_docs": missing_docs,
        "warning": warning,
    }


@app.post("/query/stream")
async def query_stream(req: QueryRequest, request: Request) -> StreamingResponse:
    """Stream the answer as Server-Sent Events.

    Each event is ``data: <json>\\n\\n``. Token events carry ``{"token": "..."}``
    and the final event carries ``{"done": true, "citations": [...]}``.
    """
    enforce(request, "query", limit=30, window_s=60)
    if len(engine.store) == 0:
        raise HTTPException(status_code=409, detail="Index is empty. Ingest documents first.")

    # Retrieval can be CPU-bound or a network round trip: keep it off the event loop.
    r = await asyncio.to_thread(engine.retrieve, req.question, req.k, req.mode)
    answerability = r.reading.answerability if r.reading else None

    async def _sse() -> AsyncGenerator[str, None]:
        if r.abstained:
            yield f"data: {json.dumps({'token': ABSTAIN_TEXT})}\n\n"
            done = {
                "done": True,
                "citations": [],
                "abstained": True,
                "confidence": r.confidence,
                "answerability": answerability,
            }
            yield f"data: {json.dumps(done)}\n\n"
            return
        reading = r.reading if settings.reader_answers else None
        try:
            async for token, citations in answer_stream_async(req.question, r.chunks, reading):
                if citations is not None:
                    payload = json.dumps(
                        {
                            "done": True,
                            "citations": citations,
                            "abstained": False,
                            "confidence": r.confidence,
                            "answerability": answerability,
                        }
                    )
                else:
                    payload = json.dumps({"token": token})
                yield f"data: {payload}\n\n"
        except LLMProviderError as exc:
            # Headers are already sent for SSE. Finish with a safe structured event
            # rather than exposing a provider response or treating a partial answer as final.
            yield f"data: {json.dumps({'done': True, 'error': str(exc), 'citations': []})}\n\n"

    return StreamingResponse(_sse(), media_type="text/event-stream")
