"""A tiny, persistable in-memory vector store with exact cosine search.

Deliberately not a full vector DB — the point is to make the retrieval maths
visible and dependency-free. Vectors are L2-normalised on insert, so cosine
similarity is a single matrix-vector dot product. Swap this module for
pgvector/Qdrant/Chroma without touching the retriever.
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from .config import settings


@dataclass
class Chunk:
    id: str
    text: str
    doc_id: str
    metadata: dict


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float


class Store(Protocol):
    """What the engine, retriever and ingestion pipeline need from a vector store.

    ``VectorStore`` (in-memory, exact cosine) and ``PgVectorStore`` (Postgres +
    pgvector) both implement it. Scores are cosine similarities in [-1, 1] for
    L2-normalised vectors, higher is better, so retrieval code is backend-agnostic.
    """

    dim: int

    def __len__(self) -> int: ...

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        """Append chunks with their (n, dim) vectors."""

    def search(self, query_vec: np.ndarray, k: int = 5) -> list[ScoredChunk]:
        """Exact top-k by cosine similarity, best first."""

    def chunks(self) -> list[Chunk]:
        """Every stored chunk in insertion order (the sparse BM25 index is built from these)."""

    def save(self, directory: str | Path) -> None:
        """Persist to ``directory``. A no-op for backends that persist themselves."""


class VectorStore:
    def __init__(self, dim: int) -> None:
        self.dim = dim
        self._lock = threading.RLock()
        self._vectors = np.zeros((0, dim), dtype=np.float32)
        self._chunks: list[Chunk] = []

    def __len__(self) -> int:
        with self._lock:
            return len(self._chunks)

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if vectors.shape[0] != len(chunks):
            raise ValueError("chunks and vectors length mismatch")
        if vectors.shape[1] != self.dim:
            raise ValueError(f"expected dim {self.dim}, got {vectors.shape[1]}")
        vec_f32 = vectors.astype(np.float32)
        with self._lock:
            self._vectors = np.vstack([self._vectors, vec_f32])
            self._chunks.extend(chunks)

    def chunks(self) -> list[Chunk]:
        with self._lock:
            return list(self._chunks)

    def search(self, query_vec: np.ndarray, k: int = 5) -> list[ScoredChunk]:
        with self._lock:
            chunks_snapshot = list(self._chunks)
            vectors_snapshot = self._vectors
        if not chunks_snapshot:
            return []
        scores = vectors_snapshot @ query_vec.reshape(-1)  # cosine (already normalised)
        k = min(k, len(chunks_snapshot))
        # argpartition for top-k, then sort just those.
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [ScoredChunk(chunks_snapshot[i], float(scores[i])) for i in top]

    # --- persistence -------------------------------------------------------
    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        with self._lock:
            vectors_snapshot = self._vectors
            chunks_snapshot = list(self._chunks)
        # A request serialises writers at the API layer; atomic replacements make
        # a process interruption unable to leave either individual file truncated.
        with tempfile.NamedTemporaryFile(dir=d, suffix=".npy", delete=False) as vector_tmp:
            np.save(vector_tmp, vectors_snapshot)
            vector_name = vector_tmp.name
        try:
            os.replace(vector_name, d / "vectors.npy")
        finally:
            Path(vector_name).unlink(missing_ok=True)
        chunks_path = d / "chunks.json"
        with tempfile.NamedTemporaryFile(dir=d, suffix=".json", mode="w", encoding="utf-8", delete=False) as chunks_tmp:
            json.dump([asdict(c) for c in chunks_snapshot], chunks_tmp, ensure_ascii=False)
            chunks_name = chunks_tmp.name
        try:
            os.replace(chunks_name, chunks_path)
        finally:
            Path(chunks_name).unlink(missing_ok=True)

    @classmethod
    def load(cls, directory: str | Path) -> VectorStore:
        d = Path(directory)
        vectors = np.load(d / "vectors.npy")
        store = cls(dim=int(vectors.shape[1]) if vectors.ndim == 2 else 0)
        store._vectors = vectors.astype(np.float32)
        store._chunks = [Chunk(**c) for c in json.loads((d / "chunks.json").read_text(encoding="utf-8"))]
        return store


def get_store(dim: int) -> Store:
    """Build the store selected by ``LUMEN_STORE`` (``memory`` or ``pgvector``)."""
    kind = settings.store.lower()
    if kind == "memory":
        return VectorStore(dim=dim)
    if kind == "pgvector":
        from .pgvector_store import PgVectorStore

        if not settings.pg_dsn:
            raise RuntimeError("LUMEN_STORE=pgvector needs LUMEN_PG_DSN (a postgresql:// connection string)")
        return PgVectorStore(
            settings.pg_dsn, dim=dim, namespace=settings.namespace, table=settings.pg_table
        )
    raise ValueError(f"unknown LUMEN_STORE {settings.store!r}; use 'memory' or 'pgvector'")
