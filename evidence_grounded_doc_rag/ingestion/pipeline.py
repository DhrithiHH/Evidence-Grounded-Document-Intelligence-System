"""Document → chunks → embeddings → vector store."""
from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path

from ..config import settings
from ..embeddings import Embedder, get_embedder
from ..store import Chunk, Store, VectorStore
from .chunker import chunk_text
from .context import chunk_headers, contextual_text
from .loaders import load_file

_logger = logging.getLogger(__name__)


def ingest_documents(
    documents: list[dict],
    store: Store | None = None,
    embedder: Embedder | None = None,
    chunk_size: int = 120,
    overlap: int = 20,
    contextual: bool | None = None,
) -> Store:
    """Ingest a list of ``{"id", "text", "metadata"?}`` dicts into a store.

    With ``contextual`` (default: ``LUMEN_CONTEXTUAL``) each chunk gets a header naming
    its document and section, stored in ``metadata["context"]`` and embedded with it.
    """
    contextual = settings.contextual if contextual is None else contextual
    embedder = embedder or get_embedder()
    # NB: use an explicit None check — an empty VectorStore is falsy (__len__ == 0),
    # so `store or VectorStore(...)` would discard a passed-in empty store.
    if store is None:
        store = VectorStore(dim=embedder.dim)

    t_start = time.perf_counter()
    chunks: list[Chunk] = []
    for doc in documents:
        doc_id = str(doc.get("id") or uuid.uuid4())
        base_meta = dict(doc.get("metadata", {}))
        pages = base_meta.pop("pages", None)
        if isinstance(pages, list) and pages:
            for entry in pages:
                page_text = str(entry.get("text", ""))
                if not page_text.strip():
                    continue
                pieces = chunk_text(page_text, chunk_size, overlap)
                headers = (
                    chunk_headers({**doc, "id": doc_id, "text": page_text}, pieces)
                    if contextual
                    else [None] * len(pieces)
                )
                for piece, header in zip(pieces, headers, strict=True):
                    metadata = dict(base_meta)
                    if entry.get("page") is not None:
                        metadata["page"] = int(entry["page"])
                    if header:
                        metadata["context"] = header
                    chunks.append(Chunk(id=str(uuid.uuid4()), text=piece, doc_id=doc_id, metadata=metadata))
            continue

        pieces = chunk_text(doc["text"], chunk_size, overlap)
        headers = chunk_headers({**doc, "id": doc_id}, pieces) if contextual else [None] * len(pieces)
        for piece, header in zip(pieces, headers, strict=True):
            metadata = dict(base_meta)
            if header:
                metadata["context"] = header
            chunks.append(Chunk(id=str(uuid.uuid4()), text=piece, doc_id=doc_id, metadata=metadata))

    chunk_ms = round((time.perf_counter() - t_start) * 1000, 2)
    total_chars = sum(len(c.text) for c in chunks)
    max_chunk_words = max((len(c.text.split()) for c in chunks), default=0)
    _logger.info(
        "ingest_chunking_complete docs=%d chunks=%d total_chars=%d max_chunk_words=%d chunk_ms=%.2f",
        len(documents),
        len(chunks),
        total_chars,
        max_chunk_words,
        chunk_ms,
    )
    embed_ms = 0.0
    store_add_ms = 0.0
    if chunks:
        embedder_name = type(embedder).__name__
        _logger.info(
            "ingest_embedding_started docs=%d chunks=%d embedder=%s",
            len(documents),
            len(chunks),
            embedder_name,
        )
        t_embed = time.perf_counter()
        try:
            vectors = embedder.embed([contextual_text(c.text, c.metadata) for c in chunks])
        except Exception as exc:
            embed_ms = round((time.perf_counter() - t_embed) * 1000, 2)
            _logger.error(
                "ingest_pipeline_failed stage=embed docs=%d chunks=%d embedder=%s elapsed_ms=%.2f error=%s",
                len(documents),
                len(chunks),
                embedder_name,
                embed_ms,
                type(exc).__name__,
            )
            raise
        embed_ms = round((time.perf_counter() - t_embed) * 1000, 2)
        _logger.info(
            "ingest_store_insert_started docs=%d chunks=%d embed_ms=%.2f",
            len(documents),
            len(chunks),
            embed_ms,
        )
        t_store = time.perf_counter()
        try:
            store.add(chunks, vectors)
        except Exception as exc:
            store_add_ms = round((time.perf_counter() - t_store) * 1000, 2)
            _logger.error(
                "ingest_pipeline_failed stage=store_add docs=%d chunks=%d elapsed_ms=%.2f error=%s",
                len(documents),
                len(chunks),
                store_add_ms,
                type(exc).__name__,
            )
            raise
        store_add_ms = round((time.perf_counter() - t_store) * 1000, 2)
    _logger.info(
        "ingest_pipeline_timings docs=%d chunks=%d chunk_ms=%.2f embed_ms=%.2f store_add_ms=%.2f",
        len(documents),
        len(chunks),
        chunk_ms,
        embed_ms,
        store_add_ms,
    )
    return store


def ingest_paths(paths: list[str | Path], **kwargs) -> Store:
    """Ingest files from disk. Supports .txt, .md, .pdf, .docx, .html, .htm."""
    docs = [load_file(p) for p in paths]
    return ingest_documents(docs, **kwargs)
