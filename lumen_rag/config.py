"""Central configuration, loaded from environment with sensible offline defaults."""
from __future__ import annotations

import os
from pathlib import Path
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass
class Settings:
    app_env: str = (os.getenv("APP_ENV") or "development").strip().lower()
    # Groq exposes an OpenAI-compatible chat-completions API. These are kept
    # separate from the optional OpenAI embedding settings: Groq is never used
    # for embeddings.
    groq_api_key: str = os.getenv("GROQ_API_KEY", "").strip()
    groq_base_url: str = (os.getenv("GROQ_BASE_URL") or "https://api.groq.com/openai/v1").strip().rstrip("/")
    groq_chat_model: str = os.getenv("GROQ_CHAT_MODEL", "").strip()
    # Retained only for the explicit `LUMEN_EMBEDDER=openai` compatibility mode.
    # It does not enable answer generation.
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "").strip()
    openai_base_url: str | None = os.getenv("OPENAI_BASE_URL") or None
    embed_model: str = os.getenv("EMBED_MODEL") or "text-embedding-3-small"
    # Embedding backend: "auto" (OpenAI when a key is set, else hashing), "hashing",
    # "fastembed" (local ONNX, needs the [embed] extra) or "openai".
    embedder: str = (os.getenv("LUMEN_EMBEDDER") or "auto").strip()
    fastembed_model: str = (os.getenv("LUMEN_FASTEMBED_MODEL") or "BAAI/bge-small-en-v1.5").strip()
    # Refuse to answer when retrieval confidence is below this value (see
    # Retriever.retrieve_with_confidence). Empty disables abstention.
    abstain_threshold: float | None = (
        float(os.environ["LUMEN_ABSTAIN_THRESHOLD"]) if os.getenv("LUMEN_ABSTAIN_THRESHOLD") else None
    )
    # Extractive reader (SQuAD 2.0 model, ONNX) that checks whether the retrieved
    # passages contain an answer; e.g. "onnx-community/tinyroberta-squad2-ONNX".
    # Empty disables it (needs the [reader] extra when set).
    reader_model: str = os.getenv("LUMEN_READER", "").strip()
    reader_file: str = os.getenv("LUMEN_READER_FILE") or "onnx/model_quantized.onnx"
    # Refuse when the reader's answerability (best span minus no-answer score) is below this.
    reader_threshold: float = float(os.getenv("LUMEN_READER_THRESHOLD") or "0")
    # "1" answers offline with the sentence holding the reader's span instead of the
    # top passages: more precise, but wrong on multi-hop questions (see README).
    reader_answers: bool = os.getenv("LUMEN_READER_ANSWERS", "") == "1"
    # "1" splits compound questions into sub-queries and fuses their results (RRF).
    decompose: bool = os.getenv("LUMEN_DECOMPOSE", "") == "1"
    # "1" prepends "Document: <title>. Section: <headings>." to each chunk for embedding
    # and BM25 (contextual retrieval, built offline). Re-ingest after changing it.
    contextual: bool = os.getenv("LUMEN_CONTEXTUAL", "") == "1"
    index_dir: str = (os.getenv("LUMEN_INDEX_DIR") or str(Path((os.getenv("APP_DATA_DIR") or "data").strip()) / "index")).strip()
    data_dir: str = (os.getenv("APP_DATA_DIR") or "data").strip()
    # Guards /ingest, /ingest/upload, /ingest/sample and /reset (X-Admin-Key header).
    admin_key: str = os.getenv("ADMIN_KEY", "")
    # Public deployments must never leave ingestion/reset open by accident.
    # SPACE_ID remains for backwards compatibility with the former HF demo.
    hosted: bool = bool(os.getenv("SPACE_ID")) or bool(os.getenv("RENDER")) or os.getenv(
        "APP_ENV", "development"
    ).lower() == "production"
    # "1" loads the bundled sample corpus at startup when the index is empty; on by default when hosted.
    seed_sample: bool = os.getenv("LUMEN_SEED_SAMPLE", "1" if os.getenv("SPACE_ID") else "") == "1"
    # Ingestion bounds: bytes per uploaded file, files per upload, chunk size in words.
    max_upload_bytes: int = int(os.getenv("LUMEN_MAX_UPLOAD_BYTES") or str(10 * 1024 * 1024))
    max_upload_files: int = int(os.getenv("LUMEN_MAX_UPLOAD_FILES") or "20")
    min_chunk_size: int = int(os.getenv("LUMEN_MIN_CHUNK_SIZE") or "20")
    max_chunk_size: int = int(os.getenv("LUMEN_MAX_CHUNK_SIZE") or "1000")
    # Cross-encoder model for second-stage reranking, e.g. "BAAI/bge-reranker-base".
    # Empty disables reranking (requires the [rerank] extra when set).
    reranker_model: str = os.getenv("LUMEN_RERANKER", "").strip()
    # Candidate pool size multiplier fed to the reranker (pool = k * this).
    rerank_pool_factor: int = int(os.getenv("LUMEN_RERANK_POOL") or "4")
    # "1" routes PDF/DOCX/PPTX/HTML through Docling (requires the [docling] extra).
    use_docling: bool = os.getenv("LUMEN_DOCLING", "") == "1"
    # OpenTelemetry tracing: "" (off), "console" or "otlp" (needs the [tracing] extra).
    tracing: str = os.getenv("LUMEN_TRACING", "").strip()
    # "1" also records question and answer text on spans; off by default (lengths only).
    trace_content: bool = os.getenv("LUMEN_TRACE_CONTENT", "") == "1"
    # Vector store backend: "memory" (default, persisted to index_dir) or "pgvector"
    # (requires the [pgvector] extra and LUMEN_PG_DSN).
    store: str = (os.getenv("LUMEN_STORE") or "memory").strip()
    pg_dsn: str = os.getenv("LUMEN_PG_DSN", "").strip()
    pg_table: str = os.getenv("LUMEN_PG_TABLE") or "lumen_chunks"
    # Isolates document collections per user/team on a shared backend (pgvector).
    namespace: str = os.getenv("LUMEN_NAMESPACE") or "default"

    @property
    def offline(self) -> bool:
        """True when Groq generation is not safely configured."""
        return not self.llm_enabled

    @property
    def llm_enabled(self) -> bool:
        """Groq calls require both a non-empty key and an explicit model."""
        return bool(self.groq_api_key and self.groq_chat_model)

    @property
    def uploads_dir(self) -> Path:
        return Path(self.data_dir) / "uploads"


settings = Settings()
