# Evidence-Grounded Document Intelligence System

**Evidence Intelligence** — A FastAPI-based Retrieval-Augmented Generation (RAG) engine and retrieval evaluation harness built for evidence-grounded answering, verifiable source citations, confidence-gated abstention, and measurable retrieval quality (`Recall@K`, `Precision@K`, `MRR`, `nDCG@K`, `Hit Rate`).

![Python 3.11 | 3.12](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)
![Embeddings](https://img.shields.io/badge/Embeddings-BAAI%2Fbge--small--en--v1.5-4B5563)
![LLM](https://img.shields.io/badge/LLM-Groq%20OpenAI--Compatible-F55036)


- **Repository:** [github.com/DhrithiHH/Evidence-Grounded-Document-Intelligence-System](https://github.com/DhrithiHH/Evidence-Grounded-Document-Intelligence-System)
- **Hosted Demo URL:** Not configured in the repository (`render.yaml` Blueprint is included for native Render Web Service deployment; live service URL depends on the deployer's Render account).

Core value proposition: instead of generating fluent answers from arbitrary top-$k$ snippets, the engine separates **retrieval**, **abstention gating**, **bounded LLM synthesis**, and **deterministic citation construction** — and ships an offline + CI-enforced evaluation harness to measure retrieval and abstention behavior quantitatively.

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Complete Technical Workflow](#complete-technical-workflow)
- [Technology Stack](#technology-stack)
- [Project Directory Structure](#project-directory-structure)
- [API Documentation](#api-documentation)
- [Retrieval and RAG Design](#retrieval-and-rag-design)
- [Evaluation and Testing](#evaluation-and-testing)
- [Error Handling and Reliability](#error-handling-and-reliability)
- [Local Setup](#local-setup)
- [Environment Variables](#environment-variables)
- [Deployment](#deployment)
- [Architectural Decisions and Trade-offs](#architectural-decisions-and-trade-offs)
- [Limitations and Future Improvements](#limitations-and-future-improvements)
- [Screenshots and Demo](#screenshots-and-demo)
- [Engineering Concepts Demonstrated](#engineering-concepts-demonstrated)
- [Conclusion](#conclusion)

---

## Overview

### The Problem with Naive Document Q&A

Conventional RAG tutorials wire a vector store to a chat completion endpoint and return the model's text. That breaks down in real document workflows for three reasons:

1. **Top-$k$ similarity does not imply answerability.** When a user asks a near-miss question (for example, asking for a Frankfurt office street address when the corpus contains a Frankfurt office policy that omits the address), vector similarity still returns high-scoring chunks, tempting the LLM to extrapolate.
2. **Citations generated freely by an LLM are untrustworthy.** Asking a model to output filenames or page numbers from memory frequently produces plausible-looking but wrong attributions.
3. **Unmeasured pipelines degrade silently.** Changing chunking, embeddings, or fusion weights without a labelled benchmark and regression gate makes retrieval quality guesswork.

### How This System Addresses Those Challenges

- **Evidence traceability by construction:** `evidence_grounded_doc_rag/llm.py` builds the `citations` array directly from the retrieved `ScoredChunk` objects (`doc_id`, `source`, `page`, `context`, `snippet`, `score`), not from free-form text parsed out of the LLM response.
- **Two-stage optional abstention:** Before calling Groq, `RagEngine.retrieve()` can enforce a dense/cross-encoder similarity threshold (`LUMEN_ABSTAIN_THRESHOLD`) and an ONNX SQuAD 2.0 extractive answerability reader (`LUMEN_READER`) to refuse unsupported or near-miss queries without invoking generation.
- **Hybrid retrieval and measurable evaluation:** Dense cosine search, sparse BM25, Reciprocal Rank Fusion (RRF), and optional cross-encoder reranking are paired with `evidence_grounded_doc_rag/eval/` (`Recall@K`, `MRR`, `nDCG@K`, claim-level failure attribution, and abstention AUROC calibration).

---

## Key Features

### Document Ingestion
- Multi-format file upload (`POST /ingest/upload`), JSON document ingestion (`POST /ingest`), bundled sample corpus seeding (`POST /ingest/sample`), and CLI directory ingestion (`evidence-intelligence ingest`).
- Streaming upload size enforcement (`_read_bounded`, default 10 MB per file, max 20 files per request) and extension allowlist (`_LOADERS`: `.txt`, `.md`, `.html`, `.htm`, `.pdf`, `.docx`, `.pptx`).
- SHA-256 content + chunking-parameter deduplication (`ingest_fingerprint`) on `/ingest/upload` to skip exact re-uploads without clobbering modified files of the same name.
- Atomic persistence of accepted upload files to `APP_DATA_DIR/uploads`, with public file uploads (`POST /ingest/upload`) and idempotent sample seeding (`POST /ingest/sample`) enabled for demo visitors while keeping destructive index resets (`POST /reset`) and raw JSON bulk ingestion (`POST /ingest`) protected by `ADMIN_KEY`.

### Document Processing
- Pure-Python loaders: stdlib `html.parser` for HTML, `pypdf` (`[pdf]`) with per-page text extraction (`metadata["pages"]`), `python-docx` (`[docx]`), and optional layout-aware `docling` (`LUMEN_DOCLING=1`, `[docling]`).
- Sentence-aware overlapping chunker (`chunk_text` in `ingestion/chunker.py`) with bounded slicing for long punctuation-less spans (such as PDF tables or bullet lists).
- Optional deterministic contextual headers (`LUMEN_CONTEXTUAL=1` in `ingestion/context.py`) encoding document title and active Markdown/numbered/appendix section paths into embeddings and BM25 without altering displayed chunk text.

### Embedding and Retrieval
- Three pluggable embedding backends behind the `Embedder` protocol (`embeddings.py`):
  - `FastEmbedEmbedder`: local ONNX inference (`BAAI/bge-small-en-v1.5`, 384 dimensions, `[embed]`), cached per process via `@lru_cache`.
  - `HashingEmbedder`: deterministic 512-dimensional offline bag-of-words feature hasher (CI/test default).
  - `OpenAIEmbedder`: optional hosted embeddings (`[openai]`, explicit `LUMEN_EMBEDDER=openai`).
- Two storage backends implementing the `Store` protocol (`store.py`, `pgvector_store.py`):
  - `VectorStore`: thread-safe (`threading.RLock`) in-memory float32 NumPy cosine matrix persisted atomically (`vectors.npy`, `chunks.json`, `manifest.json`).
  - `PgVectorStore`: optional PostgreSQL + `pgvector` backend (`[pgvector]`) with namespace isolation (`LUMEN_NAMESPACE`), upsert on `(namespace, id)`, and exact or HNSW cosine scan.
- Three retrieval modes in `Retriever`: `vector` (with optional lexical overlap blend), `bm25` (`BM25Index` with `k1=1.5`, `b=0.75`), and `hybrid` (Reciprocal Rank Fusion with `RRF_K=60`).
- Optional cross-encoder second-stage reranking (`CrossEncoderReranker` via `fastembed`, `[rerank]`) and opt-in rule-based query decomposition (`LUMEN_DECOMPOSE=1`).

### LLM-Based Answer Generation
- OpenAI-compatible **Groq** chat completion integration (`llm.py`) using pooled sync (`OpenAI`) and async (`AsyncOpenAI`) clients (`timeout=30.0`, `max_retries=2`), `GROQ_API_KEY`, `GROQ_BASE_URL`, and `GROQ_CHAT_MODEL`.
- Deterministic **offline extractive fallback** when Groq is unconfigured, returning cited sentences directly from top retrieved chunks without network calls.
- Fails loudly with `LLMProviderError` (`503` / SSE error payload) if Groq configuration is partial (key without model or vice versa) or if the provider rejects/rate-limits/times out.

### Evidence and Citations
- Strict grounding system prompt instructing Groq to cite `[1]`, `[2]` strictly from numbered context passages and explicitly report partial or missing evidence.
- Server-built citation objects (`_citations()`) containing citation index `n`, `doc_id`, `source`, `page`, optional `context`, `snippet`, and retrieval `score`.
- Two optional pre-generation abstention gates (`LUMEN_ABSTAIN_THRESHOLD` and SQuAD 2.0 ONNX `ExtractiveReader` via `LUMEN_READER`).

### Evaluation
- Retrieval scorecard (`Recall@K`, `Precision@K`, `MRR`, `nDCG@K`, `Hit Rate`, plus per-category breakdown and `n_unanswerable` count) via CLI, `GET /eval`, and `scripts/benchmark.py`.
- Evaluation guard (`scripts/check_eval.py`) and dataset validator (`scripts/validate_eval_set.py`) run in CI.
- Stratified abstention threshold calibrator (`eval/abstention.py`), offline claim-level failure attribution (`evidence-intelligence eval-answers --claims` in `eval/claims.py`), single-document evidence span grading (`eval/evidence.py`), and optional DeepEval answer judging (`eval/answer_quality.py`).

### API, Frontend, and Deployment
- FastAPI service (`evidence_grounded_doc_rag/api/app.py`) with async non-blocking LLM/SSE streaming (`POST /query/stream`), OpenAPI/Swagger UI at `/docs`, single-page interactive demo UI served at `/demo/` (`api/static/index.html`), and optional OpenTelemetry spans (`tracing.py`).
- Native Python execution on Windows/Linux (no Docker required) and Render Web Service Blueprint (`render.yaml`).

### Planned vs. Implemented Functionality
- **Implemented:** Single-instance local file persistence, optional `pgvector` multi-namespace store, Groq chat + SSE streaming, FastEmbed local embeddings, offline hashing/extractive mode, full retrieval/abstention/claim evaluation.
- **Partial / Optional:** `PgVectorStore` persists chunks and embeddings in Postgres, while `/ingest/upload` still copies raw uploaded files to local `APP_DATA_DIR/uploads`; BM25 builds its sparse index in app memory from `store.chunks()`.
- **Not Implemented (Future Work):** Background job queue for large corpora, distributed/Redis rate limiting, OCR for scanned image-only PDFs, authentication/session isolation in the demo UI.

---

## System Architecture

### 1. High-Level System Architecture

```mermaid
flowchart TD
    User["User / Client"] --> UI["Static Demo UI (/demo/) or API Client"]
    UI --> API["FastAPI App (evidence_grounded_doc_rag/api/app.py)"]

    subgraph Ingestion Pipeline
        API --> Guard["Admin Auth + Rate Limit + Size/Ext Check"]
        Guard --> Loaders["Document Loaders (pypdf / python-docx / html / docling)"]
        Loaders --> Chunker["Sentence Chunker + Contextual Headers"]
        Chunker --> Emb1["Embedder (FastEmbed bge-small / Hashing / OpenAI)"]
        Emb1 --> Store["Store (VectorStore or PgVectorStore)"]
        Store --> Disk["Atomic Disk Persistence (vectors.npy, chunks.json, uploads/)"]
    end

    subgraph Query and Grounding Pipeline
        API --> Eng["RagEngine.aquery / retrieve"]
        Eng --> Ret["Retriever (Vector / BM25 / Hybrid RRF / Optional Reranker)"]
        Store --> Ret
        Ret --> Gate["Optional Abstention & SQuAD 2.0 ONNX Reader Gates"]
        Gate -->|Abstained| Refusal["ABSTAIN_TEXT + citations=[]"]
        Gate -->|Grounded Context| LLM["Groq Chat Completions API / Offline Extractive Fallback"]
        LLM --> Cite["Deterministic Citation Builder (_citations)"]
        Cite --> Resp["JSON Response or SSE Stream"]
    end
```

### 2. Document Ingestion Sequence

```mermaid
sequenceDiagram
    participant Client
    participant FastAPI as FastAPI (/ingest/upload)
    participant Worker as ThreadPool (_load_upload / _index_documents)
    participant Embedder as FastEmbed / Hashing
    participant Store as VectorStore (RLock + Disk)

    Client->>FastAPI: POST /ingest/upload (multipart files, X-Admin-Key)
    FastAPI->>FastAPI: require_admin, enforce rate limit, check_chunking, _read_bounded
    FastAPI->>Worker: asyncio.to_thread(_load_upload)
    Worker-->>FastAPI: Extracted text + pages metadata + content_sha256
    FastAPI->>FastAPI: Acquire index_lock & await active worker if any
    FastAPI->>FastAPI: Deduplicate via ingest_fingerprint
    FastAPI->>Worker: Shielded thread (_index_worker_lock) -> ingest_documents
    Worker->>Worker: chunk_text() + optional chunk_headers()
    Worker->>Embedder: embed(contextual_text per chunk)
    Embedder-->>Worker: L2-normalized float32 vectors (N x 384 or 512)
    Worker->>Store: store.add(chunks, vectors) + store.save() + manifest.json
    Store-->>FastAPI: Updated chunk count (lock held until thread completes even on cancel)
    FastAPI->>Worker: _persist_upload (atomic copy to APP_DATA_DIR/uploads)
    FastAPI-->>Client: 200 OK {files_indexed, skipped_duplicates, chunks_indexed}
```

### 3. Question-Answering Sequence

```mermaid
sequenceDiagram
    participant Client
    participant FastAPI as FastAPI (/query or /query/stream)
    participant Engine as RagEngine
    participant Retriever as Retriever + VectorStore/BM25
    participant Gates as Abstention / ONNX Reader
    participant Groq as Groq API (or Offline Fallback)

    Client->>FastAPI: POST /query {question, k, mode}
    FastAPI->>Engine: await engine.aquery(question, k, mode)
    Engine->>Retriever: to_thread(retrieve): embed_query -> dense/BM25/RRF -> optional rerank
    Retriever-->>Engine: Top-k ScoredChunks (+ confidence score)
    Engine->>Gates: Check LUMEN_ABSTAIN_THRESHOLD & optional LUMEN_READER
    alt Below confidence or answerability threshold
        Gates-->>FastAPI: Retrieval(abstained=True)
        FastAPI-->>Client: 200 OK {answer: ABSTAIN_TEXT, citations: [], abstained: true}
    else Sufficient evidence
        Engine->>Groq: await AsyncOpenAI chat.completions.create (SYSTEM_PROMPT + [1]..[k])
        Groq-->>Engine: Grounded answer text (or LLMProviderError -> HTTP 503)
        Engine-->>FastAPI: Answer + deterministic _citations(chunks)
        FastAPI-->>Client: 200 OK {answer, citations, abstained: false, confidence, answerability}
    end
```

### 4. Deployment Architecture (Local Windows vs. Render)

```mermaid
flowchart LR
    subgraph Local Windows Development
        LUser["Local Browser (/demo/)"] --> LUvicorn["Uvicorn (1 worker, localhost:8000)"]
        LUvicorn --> LF["FastEmbed ONNX (local CPU) + ./data/index & ./data/uploads"]
        LUvicorn -->|HTTPS| LGroq["Groq API"]
    end

    subgraph Render Native Python Web Service
        RUser["Browser / API Client"] --> RUvicorn["Uvicorn (--host 0.0.0.0 --port $PORT)"]
        RUvicorn --> RF["FastEmbed ONNX (CPU) + MemoryStore"]
        RF -.->|Ephemeral FS unless Disk attached| RDisk["Optional Render Persistent Disk (/var/data)"]
        RF -.->|Optional LUMEN_STORE=pgvector| RPG["Managed PostgreSQL + pgvector"]
        RUvicorn -->|HTTPS| RGroq["Groq API"]
    end
```

---

## Complete Technical Workflow

1. **Document Upload (`api/app.py: ingest_upload`)**: `require_admin` checks `X-Admin-Key`, `ratelimit.enforce` bounds requests (`10/60s` per client IP), `check_chunking` checks `chunk_size`/`overlap`, and `_read_bounded` streams files in 64 KB chunks rejecting any file above `LUMEN_MAX_UPLOAD_BYTES` (`10 MB` default) with `413`.
2. **File Validation & Extraction (`api/app.py: _load_upload`, `ingestion/loaders.py`)**: Each file's extension is checked against `_LOADERS`. In `asyncio.to_thread`, bytes are written to a temporary file, parsed via `load_file` (`load_pdf` opens PDFs with `with path.open("rb") as fh` and extracts text page-by-page), truncated to `_MAX_EXTRACTED_CHARS` (`2,000,000`), hashed with SHA-256, and cleaned up. Files with empty/whitespace-only extracted text fail with HTTP `400`.
3. **Deduplication & Thread-Safe Locking (`api/app.py: _acquire_index_lock`, `_run_worker_shielded`)**: `ingest_upload` acquires `index_lock` (`asyncio.Lock`), awaits any in-flight shielded worker (`_active_index_future`), and skips documents whose `ingest_fingerprint` (`doc_id:sha256:chunk_size:overlap:contextual`) already exists in `engine.store.chunks()`. All index-mutating worker threads also acquire `_index_worker_lock` (`threading.RLock`), and client cancellation inside `asyncio.shield` keeps `index_lock` held until the worker thread exits.
4. **Chunking & Contextual Headers (`ingestion/pipeline.py`, `chunker.py`, `context.py`)**: `ingest_documents` normalizes whitespace and runs `chunk_text(page_text, chunk_size, overlap)` per non-empty PDF page (preserving `metadata["page"]`). Sentences pack up to `chunk_size` words carrying `overlap` words across boundaries; spans longer than `max(chunk_size, 32)` words (e.g. unpunctuated tables) are sliced into `chunk_size`-word windows with `overlap`. If `LUMEN_CONTEXTUAL=1`, `chunk_headers` attaches `Document: ... Section: ...` in `metadata["context"]`.
5. **Embedding Generation (`embeddings.py: FastEmbedEmbedder / HashingEmbedder`)**: `embedder.embed([contextual_text(...) for c in chunks])` encodes chunks into L2-normalized `float32` vectors (`384`-dim with `BAAI/bge-small-en-v1.5`, `512`-dim with `HashingEmbedder`).
6. **Vector Storage & Atomic Persistence (`store.py`, `engine.py`)**: `VectorStore.add()` atomically updates `_vectors` (`np.vstack`) and `_chunks` under `VectorStore._lock`, invalidates `retriever._bm25`, and `RagEngine.save()` writes `vectors.npy`, `chunks.json`, and `manifest.json` via temp files + `os.replace`. Accepted upload originals are persisted to `APP_DATA_DIR/uploads`.
7. **Question Processing (`api/app.py: query / query_stream`, `engine.py`)**: `QueryRequest` validates `question` (min length 1), `k` (`1..20`), and `mode` (`vector | bm25 | hybrid`). Non-empty store state is checked (`409` if empty).
8. **Similarity Retrieval & Ranking (`retrieval/retriever.py`, `bm25.py`, `rerank.py`)**: `Retriever.retrieve_with_confidence()` embeds the query via `embed_query()` (using `query_embed` for asymmetric BGE models). `vector` computes `vectors @ query_vec` (plus optional lexical overlap blend); `bm25` scores tokenized `contextual_text`; `hybrid` fetches `k * 3` from each and merges via RRF (`1 / (60 + rank)`). If `LUMEN_RERANKER` is set, `k * LUMEN_RERANK_POOL` candidates are re-scored by `CrossEncoderReranker`.
9. **Abstention Gates & Context Construction (`engine.py`, `reader.py`, `llm.py`)**: If `confidence < LUMEN_ABSTAIN_THRESHOLD`, or if `LUMEN_READER` reports `answerability < LUMEN_READER_THRESHOLD`, `RagEngine` returns `ABSTAIN_TEXT` and `citations=[]` without calling Groq. Otherwise `_format_context(chunks)` formats passages as `[1] ...`, `[2] ...` inside `_messages()`.
10. **LLM Generation (`llm.py: answer_async / answer_stream_async`)**: Uses a cached `AsyncOpenAI` client pointing at `GROQ_BASE_URL` with `GROQ_CHAT_MODEL` (`temperature=0.1`, `timeout=30.0`). In offline mode (`GROQ_API_KEY` and `GROQ_CHAT_MODEL` both unset), `_offline_text()` selects the highest-overlap sentences (or reader span sentence) deterministically.
11. **Evidence & Citation Validation (`llm.py: _citations`)**: Citations are constructed directly from the retrieved `ScoredChunk` list (`n`, `doc_id`, `source`, `page`, `context`, `snippet`, `score`), guaranteeing every citation references an actual indexed chunk.
12. **Final Response (`api/app.py`)**: `/query` returns JSON (`answer`, `citations`, `abstained`, `confidence`, `answerability`); `/query/stream` emits Server-Sent Events (`{"token": "..."}` chunks followed by a final `{"done": true, "citations": [...], "abstained": ..., "confidence": ..., "answerability": ...}` frame).

---

## Technology Stack

| Layer | Technology | Responsibility | Why It Is Used |
|---|---|---|---|
| **Web Framework** | FastAPI + Starlette + Uvicorn | HTTP API, OpenAPI docs (`/docs`), static UI serving, SSE streaming | Native `async def` support keeps LLM I/O non-blocking while offloading CPU parsing/embeddings to `asyncio.to_thread`. |
| **Validation & Config** | Pydantic v2 + `python-dotenv` | Request schema validation, `.env` loading, environment settings | Enforces bounds (`k`, `chunk_size`, `overlap`) at the API boundary and provides a single `Settings` dataclass. |
| **LLM Provider** | Groq API via `openai` SDK | Chat answer generation (sync, async, and streaming) | Exposes an OpenAI-compatible endpoint with low-latency inference; pooled `AsyncOpenAI` avoids per-request TLS handshakes. |
| **Embeddings & Reranking** | `fastembed` (`BAAI/bge-small-en-v1.5`) + NumPy | Local CPU ONNX embeddings (384-dim) and optional cross-encoder reranking | Produces high semantic recall without PyTorch, GPU, or paid embedding API keys. |
| **Sparse Retrieval** | Custom `BM25Index` + RRF (`bm25.py`) | Exact keyword scoring and Reciprocal Rank Fusion | Dependency-free lexical retrieval for IDs, codes, and exact phrases; merges cleanly with dense search. |
| **Document Loaders** | `pypdf`, `python-docx`, stdlib `html.parser`, optional `docling` | Text & page-level metadata extraction | Lightweight parsers by default (`.txt`/`.md`/`.html` built in; `.pdf`/`.docx` optional extras); optional Docling for complex layouts. |
| **Storage** | Custom `VectorStore` (`vectors.npy` + `chunks.json`) / optional `psycopg` + `pgvector` | Vector + chunk persistence | Zero-dependency local persistence with `threading.RLock` + atomic temp-file replacement; optional Postgres for durable multi-namespace storage. |
| **Abstention Gate (Optional)** | `onnxruntime` + `tokenizers` + `huggingface-hub` | Extractive SQuAD 2.0 answerability check (`reader.py`) | Detects near-miss unanswerable queries that pass vector similarity without requiring PyTorch. |
| **CLI & Quality Tooling** | Typer, `pytest`, `pytest-asyncio`, `ruff`, optional `opentelemetry-sdk` | CLI (`evidence-intelligence` / `lumen`), offline testing, linting, OTLP tracing | Unified developer workflow and CI regression checks. |

---

## Project Directory Structure

```text
.
├── .env.example                          # Environment variable template (placeholders only)
├── .github/workflows/ci.yml              # GitHub Actions CI (Python 3.11 & 3.12 + pgvector job)
├── CHANGELOG.md                          # Project changelog
├── DEPLOYMENT.md                         # Render native Python deployment guide
├── Makefile                              # Shortcut targets (install, test, lint, demo, serve)
├── pyproject.toml                        # Package metadata, extras, CLI entry points, Ruff/pytest config
├── render.yaml                           # Render Blueprint (Python runtime, build/start commands)
├── benchmark_results_v2.json             # Recorded v2 benchmark output (hashing embedder)
├── benchmark_results_v2_fastembed.json   # Recorded v2 benchmark output (FastEmbed bge-small)
├── data/
│   ├── docs/                             # 7 bundled sample policy Markdown files
│   ├── eval.jsonl                        # 19-question smoke evaluation set (v1)
│   ├── eval_v2/                          # 120 docs + 216 labelled questions (5 categories)
│   └── nist_rmf/                         # 22 evidence-span questions for NIST AI RMF 1.0 PDF
├── docs/
│   ├── abstention.md                     # Abstention threshold calibration & SQuAD 2.0 reader analysis
│   ├── architecture.md                   # Component, storage, async, and OpenTelemetry notes
│   ├── benchmarks.md                     # Detailed retrieval & contextual header measurements
│   └── configuration.md                  # Full environment variable reference
├── evidence_grounded_doc_rag/
│   ├── __init__.py
│   ├── cli.py                            # Typer CLI: ingest, ask, eval, eval-answers, reindex, serve
│   ├── config.py                         # Centralized Settings dataclass from env/.env
│   ├── embeddings.py                     # Embedder protocol, HashingEmbedder, FastEmbedEmbedder, OpenAIEmbedder
│   ├── engine.py                         # RagEngine facade (add_documents, retrieve, aquery, save/load)
│   ├── llm.py                            # Groq sync/async/stream client, offline extractive fallback, citations
│   ├── pgvector_store.py                 # Optional Postgres + pgvector backend with namespaces
│   ├── reader.py                         # Optional ONNX SQuAD 2.0 answerability gate
│   ├── store.py                          # Thread-safe in-memory VectorStore + atomic file persistence
│   ├── tracing.py                        # Optional OpenTelemetry spans (console / OTLP)
│   ├── api/
│   │   ├── __init__.py
│   │   ├── app.py                        # FastAPI routes, lifespan, cancellation-safe locking, logging
│   │   ├── ratelimit.py                  # Single-process in-memory sliding-window rate limiter
│   │   └── static/index.html             # Single-page interactive demo UI served at /demo/
│   ├── eval/
│   │   ├── abstention.py                 # Stratified split, AUROC, Youden/conservative calibration
│   │   ├── answer_quality.py             # Optional DeepEval answer scoring
│   │   ├── claims.py                     # Offline claim extraction & retrieval-vs-generation attribution
│   │   ├── evidence.py                   # Evidence-span hit/MRR scoring for single long documents
│   │   ├── harness.py                    # Retrieval evaluation runner & EvalReport
│   │   ├── metrics.py                    # recall@k, precision@k, mrr, ndcg@k, hit_rate
│   │   └── validate.py                   # Label/document/span consistency validator
│   └── ingestion/
│       ├── chunker.py                    # Sentence-aware chunker with bounded long-span slicing
│       ├── context.py                    # Deterministic Document/Section contextual headers
│       ├── loaders.py                    # TXT, MD, HTML, PDF, DOCX, and optional Docling loaders
│       └── pipeline.py                   # Document -> chunks -> embeddings -> store pipeline
├── scripts/
│   ├── benchmark.py                      # Run v1/v2 benchmarks across embedders, modes, rerank, gates
│   ├── check_eval.py                     # CI threshold regression guard
│   ├── eval_report.py                    # PR retrieval comparison helper
│   ├── loadtest.py                       # Concurrent async vs blocking FastAPI load test
│   ├── real_pdf_check.py                 # Spot check against the 48-page NIST AI RMF 1.0 PDF
│   └── validate_eval_set.py              # CLI wrapper for eval dataset validation
└── tests/                                # Automated offline, API, store, concurrency, and pgvector tests
```

---

## API Documentation

Interactive Swagger documentation is available at `/docs` (`openapi.json`).

### Endpoints Summary

| Method | Path | Auth | Rate Limit (per IP) | Purpose |
|---|---|---|---|---|
| `GET` | `/` | Public | — | Redirects (`307`) to `/demo/` |
| `GET` | `/health` | Public | — | Service health, embedder, Groq state, chunk count, lock status |
| `GET` | `/stats` | Public | — | Current `chunks_indexed` and `embedding_dim` |
| `POST` | `/ingest` | Admin* | `10 / 60s` | Ingest JSON documents (`IngestRequest`) |
| `POST` | `/ingest/upload` | Public | `10 / 60s` | Upload multipart files (`.txt`, `.md`, `.html`, `.pdf`, `.docx`, `.pptx`) |
| `POST` | `/ingest/sample` | Public | `10 / 60s` | Idempotently index the 7 bundled sample docs under `data/docs/` |
| `POST` | `/reset` | Admin* | `5 / 60s` | Clear the active index and persist an empty store |
| `POST` | `/query` | Public | `30 / 60s` | Retrieve evidence and return grounded answer + citations |
| `POST` | `/query/stream` | Public | `30 / 60s` | Stream answer tokens + final citations over SSE |
| `GET` | `/eval` | Public | `30 / 60s` | Run retrieval evaluation on a JSONL file under `data/` |

*\*Admin auth (`require_admin`):* When `ADMIN_KEY` is set, callers must pass `X-Admin-Key: <ADMIN_KEY>` (`401` on mismatch, throttled at 5 failures/60s with `429`). When `ADMIN_KEY` is unset, mutating routes are open in local development and return `403` when hosted (`APP_ENV=production`, `RENDER`, or `SPACE_ID`).

### Request & Response Formats

#### `GET /health`
```json
{
  "status": "ok",
  "offline_mode": false,
  "llm_enabled": true,
  "llm_provider": "groq",
  "embedder": "FastEmbedEmbedder",
  "embedding_model": "BAAI/bge-small-en-v1.5",
  "embedding_dim": 384,
  "storage_backend": "memory",
  "abstain_threshold": null,
  "reader": null,
  "reader_threshold": null,
  "ingest_locked": false,
  "reset_locked": true,
  "public_upload_enabled": true,
  "chunks_indexed": 27
}
```

#### `POST /ingest/upload`
- **Query params:** `chunk_size` (int, default `120`), `overlap` (int, default `20`).
- **Body:** `multipart/form-data` with one or more `files` fields.
- **200 Response:**
  ```json
  { "files_indexed": 1, "skipped_duplicates": 0, "chunks_indexed": 39 }
  ```
- **Errors:** `400` (empty file list, unsupported extension, invalid file header/content, parse failure, no extractable text), `413` (exceeds `LUMEN_MAX_UPLOAD_BYTES` or `LUMEN_MAX_UPLOAD_FILES`), `422` (invalid `chunk_size`/`overlap`), `429` (rate limit).

#### `POST /query`
- **Body:**
  ```json
  { "question": "How long is an on-call rotation?", "k": 5, "mode": "hybrid" }
  ```
- **200 Response:**
  ```json
  {
    "answer": "On-call rotations last one week [1].",
    "citations": [
      {
        "n": 1,
        "doc_id": "oncall-ops",
        "source": "oncall-ops.md",
        "page": null,
        "context": null,
        "snippet": "On-call rotations last one week...",
        "score": 0.0328
      }
    ],
    "abstained": false,
    "confidence": null,
    "answerability": null
  }
  ```
- **Errors:** `409` (index is empty), `422` (empty `question`, `k` outside `1..20`, invalid `mode`), `429` (rate limit), `503` (`LLMProviderError` — e.g. Groq auth, unsupported model, rate limit, or timeout; never leaks API keys).

#### `POST /query/stream`
- **Response (`text/event-stream`):**
  ```text
  data: {"token": "On-call "}

  data: {"done": true, "citations": [...], "abstained": false, "confidence": null, "answerability": null}
  ```
  If Groq fails mid-stream, an SSE frame `{"done": true, "error": "<safe message>", "citations": []}` is emitted cleanly.

#### `GET /eval?dataset=eval.jsonl&k=5`
- Runs `evaluate()` against a file inside `data/` (path-traversal guarded with `.resolve()`).
- Returns `k`, `n_cases`, `recall@k`, `precision@k`, `mrr`, `ndcg@k`, `hit_rate`, `per_case`, plus `ground_truth_coverage`, `missing_expected_docs`, and a `warning` string if user-uploaded documents do not match the dataset's expected `doc_id`s (preventing silent misinterpretation of `0.0` scores).

### Example `curl` Commands

```bash
# Check health
curl http://127.0.0.1:8000/health

# Upload a PDF publicly (no admin key needed)
curl -X POST http://127.0.0.1:8000/ingest/upload \
  -F "files=@/path/to/handbook.pdf"

# Admin-only index reset
curl -X POST http://127.0.0.1:8000/reset \
  -H "X-Admin-Key: <ADMIN_KEY>"

# Query with hybrid retrieval
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question":"What is the retention policy?","k":5,"mode":"hybrid"}'

# Stream answer via SSE
curl -N -X POST http://127.0.0.1:8000/query/stream \
  -H "Content-Type: application/json" \
  -d '{"question":"How long is an on-call rotation?","k":5,"mode":"hybrid"}'
```

---

## Retrieval and RAG Design

- **Chunking Strategy (`ingestion/chunker.py`):** Text is whitespace-normalized and split on sentence boundaries (`(?<=[.!?])\s+`). Sentences are packed into windows up to `chunk_size` words (`120` default, configurable `20..1000` via API) with `overlap` carried words (`20` default). Spans exceeding `max(chunk_size, 32)` words without sentence punctuation (PDF tables, bullet dumps) are sliced cleanly into `chunk_size`-word windows preserving `overlap`. For PDFs (`ingestion/loaders.py`), extraction preserves page numbers (`1`-indexed) and chunks per non-empty page so citations point to exact page numbers.
- **Contextual Headers (`ingestion/context.py`):** Opt-in (`LUMEN_CONTEXTUAL=1`). Prepends `Document: <title>. Section: <heading path>.` into `metadata["context"]`, which is concatenated via `contextual_text()` for embedding and BM25 tokenization while keeping `Chunk.text` unmodified.
- **Embeddings & Storage:** Default local model `BAAI/bge-small-en-v1.5` produces 384-dimensional L2-normalized vectors (`FastEmbedEmbedder`), enabling exact cosine similarity via matrix dot product (`vectors @ query_vec`) in `VectorStore` (`memory`) or cosine distance (`<=>`) in `PgVectorStore` (`pgvector`).
- **Retrieval Modes (`retrieval/retriever.py`):**
  - `vector`: top `k * 3` dense hits re-scored with a `0.25` lexical-overlap blend when `rerank=True` and no cross-encoder is active, else pure cosine similarity.
  - `bm25`: Okapi BM25 (`k1=1.5`, `b=0.75`) over tokenized chunks.
  - `hybrid` (default): fetches `k * 3` from both dense vector search and BM25, then fuses rankings using Reciprocal Rank Fusion (`score = sum(1 / (60 + rank))`).
- **Prompt & Evidence Grounding (`llm.py`):**
  - System prompt (`SYSTEM_PROMPT`): *"You are an evidence-grounded assistant. Answer the question using ONLY the numbered context passages. Cite supporting passages inline as [1], [2]. Do not invent facts or numbers not present in the context. If the context only partially answers the question, state what is supported and explicitly note what is missing. If the context does not contain the answer, say that the indexed documents do not contain sufficient evidence."*
  - Temperature is fixed low (`0.1`) for deterministic adherence to context.
  - **Important guarantee boundary:** Prompting, abstention gates, and server-side citation generation significantly reduce ungrounded outputs, **but do not eliminate hallucinations completely** — an LLM can still misinterpret a retrieved passage that passes the abstention gates.

---

## Evaluation and Testing

### Automated Test Suite (`tests/`)

`tests/conftest.py` forces deterministic offline defaults (`LUMEN_EMBEDDER=auto`, clears `GROQ_API_KEY` / `GROQ_CHAT_MODEL` / `OPENAI_API_KEY`) so the suite runs without network calls or API keys:

| Test File | Coverage |
|---|---|
| `tests/test_engine_e2e.py` | End-to-end offline ingest, query, citations, and eval harness smoke test |
| `tests/test_api_ingest_auth.py` | `X-Admin-Key` auth (`401`/`403`/`429`), upload/chunking bounds (`413`/`422`), write lock serialization, startup seeding |
| `tests/test_api_stream.py` | SSE streaming events and `409` on empty index (isolated `tmp_path` lifespan fixture) |
| `tests/test_upload_concurrency_and_chunking.py` | 20 consecutive uploads, multipage PDF uploads, HTTP cancel keeping `index_lock` until worker finishes, concurrent `/query` & `VectorStore` thread safety, `/reset` synchronization, oversized chunk slicing, Windows PDF handle cleanup |
| `tests/test_groq_and_deployment.py` | Mocked Groq sync/async/stream responses, error sanitization (no leaked keys), manifest mismatch guard, PDF page citations, abstention scenarios, `/eval` ground-truth coverage warnings |
| `tests/test_context.py` | Document title resolution, section/TOC parsing, contextual BM25 retrieval |
| `tests/test_stores.py` | `Store` protocol decoupling, backend selection, `pgvector` input validation |
| `tests/test_pgvector_store.py` | Live PostgreSQL + `pgvector` integration tests (skipped unless `LUMEN_TEST_PG_DSN` is set) |
| `tests/test_abstention.py` | Embedder selection, threshold sweeping, AUROC/calibration math |
| `tests/test_eval_set_v2.py` | Labelled dataset v2 consistency, category difficulty separation, mode differentiation |
| `tests/test_rerank_docling_answer_eval.py` | Mocked cross-encoder reranker, Docling routing, and DeepEval answer-eval harness |

### CI Pipeline (`.github/workflows/ci.yml`)

GitHub Actions runs on Python `3.11` and `3.12`:
1. `pip install -e ".[dev,tracing]"`
2. `ruff check evidence_grounded_doc_rag tests`
3. `pytest -q` (offline)
4. `evidence-intelligence ingest data/docs && python scripts/check_eval.py data/eval.jsonl --k 3 --mode hybrid` (fails if `recall@3 < 0.80`, `hit_rate < 0.80`, or `mrr < 0.70`)
5. `python scripts/validate_eval_set.py`
6. Dedicated `pgvector` job running `pytest tests/test_pgvector_store.py -m pgvector` against `pgvector/pgvector:pg16` (failing if any pgvector test is skipped).

### Recorded Repository Benchmarks (`benchmark_results_v2_fastembed.json`)

Measured on `eval_v2` (153 answerable questions + 63 unanswerable questions, `k=5`, `BAAI/bge-small-en-v1.5`, local CPU) as recorded in [benchmark_results_v2_fastembed.json](benchmark_results_v2_fastembed.json) and [docs/benchmarks.md](docs/benchmarks.md):

| Configuration | Recall@5 | Precision@5 | MRR | nDCG@5 | Hit Rate |
|---|---|---|---|---|---|
| `vector-only` | `0.9739` | `0.2288` | `0.9485` | `0.9426` | `0.9935` |
| `BM25 only` | `0.9020` | `0.2092` | `0.8779` | `0.8668` | `0.9412` |
| `hybrid (BM25 + RRF)` | `0.9706` | `0.2275` | `0.9149` | `0.9138` | `0.9935` |
| `hybrid (BM25 + RRF) + rerank` | `0.9706` | `0.2301` | `0.9597` | `0.9538` | `0.9804` |
| `vector-only + rerank` (`docs/benchmarks.md`) | `0.98` | `0.23` | `0.97` | `0.96` | `0.99` |

*(No post-edit test run counts are claimed here directly; run `pytest -q` and `ruff check` locally to confirm your current environment.)*

### Running Tests and Checks Locally

```powershell
python -m pytest -q
ruff check evidence_grounded_doc_rag tests
python scripts/validate_eval_set.py
```

---

## Error Handling and Reliability

| Failure Case | Verified Handling | Where |
|---|---|---|
| **Unsupported file extension** | Rejected immediately with HTTP `400` (`Unsupported file type`) before parsing or locking index. | `api/app.py: ingest_upload` |
| **Oversize or too many files** | `_read_bounded` aborts streaming at `LUMEN_MAX_UPLOAD_BYTES` with `413`; >`LUMEN_MAX_UPLOAD_FILES` returns `413`. | `api/app.py: _read_bounded`, `ingest_upload` |
| **Corrupt or unparseable upload** | Missing optional loader raises `400` with install hint; parse exceptions return `400` with safe error type; temp file deleted deterministically. | `api/app.py: _load_upload`, `loaders.py` |
| **Empty / image-only document** | Extracted whitespace-only text (e.g., scanned PDF without OCR) is rejected with `400` (`No extractable text found`); nothing indexed or saved to `uploads/`. | `api/app.py: _load_upload` |
| **Embedding / dimension mismatch** | `RagEngine.load()` validates `store.dim == embedder.dim` and `manifest.json` (`embedder`, `embedding_model`), raising an explicit `RuntimeError` pointing to `evidence-intelligence reindex`. | `engine.py: RagEngine.load` |
| **Concurrent writes / disconnects** | `index_lock` + `_index_worker_lock` + `asyncio.shield` prevent cancelled uploads from releasing the lock while a worker thread is still mutating `VectorStore`; `VectorStore._lock` protects concurrent reads/queries. | `api/app.py`, `store.py` |
| **Groq failure / partial config** | Partial config (`GROQ_API_KEY` without `GROQ_CHAT_MODEL` or vice versa) raises `LLMProviderError`; `401`/`403`/`404`/`429`/timeout return sanitized messages (`503` or SSE `error` frame) with zero credentials exposed. | `llm.py: _ensure_groq_ready`, `_provider_error` |
| **Querying an empty index** | `/query`, `/query/stream`, and `/eval` return HTTP `409`. | `api/app.py` |
| **Invalid request payloads** | Pydantic + `check_chunking` reject invalid `k`, `mode`, `chunk_size`, or `overlap` with HTTP `422`. | `api/app.py` |

**Structured logging:** `api/app.py` and `ingestion/pipeline.py` configure `evidence_grounded_doc_rag` at `INFO` level so Uvicorn outputs per-stage durations (`upload_extract_started`, `upload_extracted`, `index_lock_waiting`/`acquired`, `ingest_chunking_complete`, `ingest_embedding_started`, `ingest_pipeline_timings`, `index_save_started`, `index_persisted`, `upload_request_complete`) plus warnings/errors on rejections, cancellations, and failures without logging document text or secrets.

---

## Local Setup

Requires **Python 3.11 or 3.12** (`requires-python = ">=3.11,<3.13"` in `pyproject.toml`).

### 1. Clone the Repository

```bash
git clone https://github.com/DhrithiHH/Evidence-Grounded-Document-Intelligence-System.git
cd Evidence-Grounded-Document-Intelligence-System
```

### 2. Create and Activate Virtual Environment & Install Dependencies

**Windows (CMD):**
```cmd
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -e ".[embed,pdf,dev]"
```

**Windows (PowerShell):**
```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[embed,pdf,dev]"
```

**macOS / Linux:**
```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[embed,pdf,dev]"
```

Optional extras: `[docx]`, `[rerank]`, `[reader]`, `[pgvector]`, `[tracing]`, `[docling]`, `[answer-eval]`.

### 3. Configure `.env`

Copy `.env.example` to `.env` (never commit `.env`):

**Windows CMD:** `copy .env.example .env`
**macOS / Linux:** `cp .env.example .env`

Minimum local `.env` with Groq + FastEmbed:

```env
APP_ENV=development
GROQ_API_KEY=your_groq_api_key_here
GROQ_BASE_URL=https://api.groq.com/openai/v1
GROQ_CHAT_MODEL=openai/gpt-oss-20b

LUMEN_EMBEDDER=fastembed
LUMEN_FASTEMBED_MODEL=BAAI/bge-small-en-v1.5
LUMEN_STORE=memory
APP_DATA_DIR=./data
LUMEN_INDEX_DIR=./data/index
LUMEN_SEED_SAMPLE=1
```

Leave `GROQ_API_KEY` blank to run completely offline in extractive mode.

### 4. Start the Application

```bash
uvicorn evidence_grounded_doc_rag.api.app:app --host 127.0.0.1 --port 8000
```

*(Note: if you pass `--reload` during development, exclude `./data` with `--reload-exclude data` so document uploads writing to `data/index` and `data/uploads` do not trigger a mid-request server reload.)*

### 5. Open Frontend & Docs

- **Live Demo UI:** `http://127.0.0.1:8000/demo/`
- **Swagger UI:** `http://127.0.0.1:8000/docs`
- **Health Check:** `http://127.0.0.1:8000/health`

### 6. CLI Quickstart & Tests

```bash
evidence-intelligence ingest data/docs
evidence-intelligence ask "How many approvals does a billing change need?"
evidence-intelligence eval data/eval.jsonl --k 3
python -m pytest -q
ruff check evidence_grounded_doc_rag tests
```

---

## Environment Variables

All settings are loaded in `evidence_grounded_doc_rag/config.py`.

| Variable | Purpose | Required? | Default / Example |
|---|---|---|---|
| `APP_ENV` | `development` or `production` (`production` locks unauthenticated mutations) | No | `development` |
| `GROQ_API_KEY` | Groq authentication key (paired with `GROQ_CHAT_MODEL`) | For LLM answers | `""` (empty = offline mode) |
| `GROQ_BASE_URL` | OpenAI-compatible Groq API base URL | No | `https://api.groq.com/openai/v1` |
| `GROQ_CHAT_MODEL` | Groq chat completion model ID | With `GROQ_API_KEY` | `openai/gpt-oss-20b` |
| `LUMEN_EMBEDDER` | Embedding backend (`auto`, `hashing`, `fastembed`, `openai`) | No | `auto` (`hashing`) |
| `LUMEN_FASTEMBED_MODEL` | FastEmbed ONNX model ID | No | `BAAI/bge-small-en-v1.5` |
| `OPENAI_API_KEY` | OpenAI key for `LUMEN_EMBEDDER=openai` or DeepEval `eval-answers` | Only for OpenAI extras | `""` |
| `OPENAI_BASE_URL` | Optional OpenAI-compatible base URL for embeddings | No | `None` |
| `EMBED_MODEL` | OpenAI embedding model name | No | `text-embedding-3-small` |
| `LUMEN_STORE` | Vector store backend (`memory` or `pgvector`) | No | `memory` |
| `APP_DATA_DIR` | Root directory for retained uploads (`uploads/`) and default index | No | `data` |
| `LUMEN_INDEX_DIR` | Directory for `vectors.npy`, `chunks.json`, `manifest.json` | No | `<APP_DATA_DIR>/index` |
| `LUMEN_PG_DSN` | PostgreSQL connection URI | When `LUMEN_STORE=pgvector` | `""` |
| `LUMEN_PG_TABLE` | Postgres table name (validated lowercase identifier) | No | `lumen_chunks` |
| `LUMEN_NAMESPACE` | Collection isolation namespace on `pgvector` | No | `default` |
| `ADMIN_KEY` | Shared secret required in `X-Admin-Key` header for ingest/reset routes | Recommended in prod | `""` |
| `LUMEN_SEED_SAMPLE` | `"1"` seeds `data/docs/` at startup when the index is empty | No | `"1"` if `SPACE_ID` else `""` |
| `LUMEN_MAX_UPLOAD_BYTES` | Per-file byte cap on `/ingest/upload` | No | `10485760` (10 MB) |
| `LUMEN_MAX_UPLOAD_FILES` | Max files per `/ingest/upload` request | No | `20` |
| `LUMEN_MIN_CHUNK_SIZE` | Minimum allowed `chunk_size` in words | No | `20` |
| `LUMEN_MAX_CHUNK_SIZE` | Maximum allowed `chunk_size` in words | No | `1000` |
| `LUMEN_ABSTAIN_THRESHOLD` | Minimum similarity/rerank score to answer (refuses below) | No | unset (disabled) |
| `LUMEN_RERANKER` | FastEmbed cross-encoder model ID (e.g. `BAAI/bge-reranker-base`) | No | `""` (disabled) |
| `LUMEN_RERANK_POOL` | First-stage candidate pool multiplier (`k * factor`) | No | `4` |
| `LUMEN_READER` | ONNX SQuAD 2.0 model ID (e.g. `onnx-community/tinyroberta-squad2-ONNX`) | No | `""` (disabled) |
| `LUMEN_READER_FILE` | ONNX file inside reader repo | No | `onnx/model_quantized.onnx` |
| `LUMEN_READER_THRESHOLD` | Minimum `best_span - no_answer` score to answer | No | `0` |
| `LUMEN_READER_ANSWERS` | `"1"` returns reader sentence in offline mode | No | `""` (off) |
| `LUMEN_CONTEXTUAL` | `"1"` prepends document/section headers to indexed chunks | No | `""` (off) |
| `LUMEN_DECOMPOSE` | `"1"` enables rule-based multi-hop question splitting | No | `""` (off) |
| `LUMEN_DOCLING` | `"1"` routes PDF/DOCX/PPTX/HTML through Docling | No | `""` (off) |
| `LUMEN_TRACING` | OpenTelemetry export (`console` or `otlp`) | No | `""` (off) |
| `LUMEN_TRACE_CONTENT` | `"1"` attaches question/answer text to spans | No | `""` (off) |

---

## Deployment

`render.yaml` configures a native **Python Web Service on Render** (no Docker):

- **Runtime:** `python` (set `PYTHON_VERSION=3.11.11` or `3.12.x` in Render Dashboard to match `requires-python = ">=3.11,<3.13"`).
- **Build Command:** `pip install -e ".[embed,pdf]"`
- **Start Command:** `uvicorn evidence_grounded_doc_rag.api.app:app --host 0.0.0.0 --port $PORT`
- **Health Check Path:** `/health`

### Required Render Environment Variables
- Set `APP_ENV=production`, `LUMEN_EMBEDDER=fastembed`, `LUMEN_STORE=memory` (or `pgvector`), `LUMEN_SEED_SAMPLE=1`, `GROQ_BASE_URL=https://api.groq.com/openai/v1`.
- Enter manually in Render Dashboard (`sync: false` in `render.yaml`): `GROQ_API_KEY`, `GROQ_CHAT_MODEL`, and `ADMIN_KEY` (if `ADMIN_KEY` is omitted in production, mutating endpoints lock automatically with `403`).

### Storage Behavior & Deployment Limitations
- **Shared public index:** All visitors querying or uploading through the public demo share a single index (`engine.store`). Documents uploaded by one visitor can be retrieved by another visitor and influence answers alongside any loaded sample documents. Uploaded files in this mode are not private or user-isolated.
- **Render without a Persistent Disk (Ephemeral Filesystem):** Uploaded files and `./data/index` **do not survive redeploys or instance restarts**. With `LUMEN_SEED_SAMPLE=1`, restarts re-seed the 7 bundled policy documents cleanly.
- **Render Persistent Disk (Single Instance):** Mount a disk at `/var/data` and set `APP_DATA_DIR=/var/data` and `LUMEN_INDEX_DIR=/var/data/index`. Only run **one** Uvicorn worker/instance (`--workers 1`), because `VectorStore` and `ratelimit.py` live in process memory.
- **Managed PostgreSQL (`pgvector`):** Install `.[embed,pdf,pgvector]`, enable `CREATE EXTENSION IF NOT EXISTS vector;`, and set `LUMEN_STORE=pgvector` + `LUMEN_PG_DSN`. Note that `PgVectorStore` persists chunks/vectors durably in Postgres, but `ratelimit.py` remains per-process and uploaded file copies still target `APP_DATA_DIR/uploads`.

See [DEPLOYMENT.md](DEPLOYMENT.md) for the full step-by-step Render checklist.

---

## Architectural Decisions and Trade-offs

| Area | Problem | Chosen Approach | Why & Advantages | Limitations & Alternatives |
|---|---|---|---|---|
| **Local vs. Hosted Embeddings** | Hosted embedding APIs add cost/latency and block offline testing; PyTorch adds >1 GB image bloat. | `FastEmbedEmbedder` (`BAAI/bge-small-en-v1.5` via ONNX Runtime) + `HashingEmbedder` for tests. | Zero torch dependency, runs locally on CPU, deterministic CI without API keys. | Slower cold start / CPU batching on large PDFs compared to GPU or hosted APIs (`OpenAIEmbedder` supported via env var). |
| **Vector Storage** | Full vector DB infrastructure (Qdrant/Chroma/Docker) is overkill for local dev and free-tier Render. | File-backed NumPy `VectorStore` (`vectors.npy` + `chunks.json`) behind a 5-method `Store` protocol + optional `PgVectorStore`. | Inspectable exact cosine math, zero external DB required locally, atomic `os.replace` writes, clean swap to Postgres. | Single-process only (`VectorStore` rewrites full files on save); multi-instance scaling requires `pgvector` or external vector DB. |
| **Chunking Strategy** | Word-count fixed splitting breaks sentences; naive sentence splitting creates huge chunks on PDF tables/lists. | Sentence-boundary packing (`chunk_text`) + bounded slicing (`split_limit = max(chunk_size, 32)`) + `overlap`. | Preserves intact sentences and clauses while bounding token/batch sizes for ONNX inference. | Fixed word windows don't respect visual table structure unless optional `LUMEN_DOCLING=1` is enabled. |
| **Groq OpenAI-Compatible Abstraction** | Vendor-specific SDKs fragment answer logic and break offline fallback testing. | Standard `openai` `OpenAI` / `AsyncOpenAI` clients pointed at `GROQ_BASE_URL` with safe error mapping and extractive fallback. | Minimal code, connection-pooled async HTTP, instant offline mode without keys. | Assumes OpenAI-compatible chat completions semantics; token usage is not recorded in OpenTelemetry for streamed responses. |
| **Server-Built Citations vs. LLM Citations** | LLMs hallucinate filenames, page numbers, or nonexistent passage indices when asked to synthesize citation objects. | `llm.py` builds `citations` deterministically from retrieved `ScoredChunk` objects and feeds `[1]..[k]` to Groq. | Every returned citation guarantees a real chunk, document source, and page number in the store. | Cannot guarantee the LLM cited `[1]` on the exact claim inside the answer string (`eval/claims.py` measures this offline). |
| **Concurrency & Cancellation Safety** | `asyncio.to_thread()` keeps running in an OS thread if an HTTP request times out or cancels, which would release `asyncio.Lock` early and corrupt `VectorStore`. | `index_lock` (`asyncio.Lock`) + `asyncio.shield` cleanup wait + `_index_worker_lock` (`threading.RLock`) + `VectorStore` snapshot lock. | Prevents concurrent index corruption during client aborts, refreshes, `/reset`, or simultaneous `/query` calls without external brokers (Redis/Celery). | Long-running indexing still serializes concurrent uploads; heavy multi-user ingestion would eventually warrant a persistent task queue. |

---

## Limitations and Future Improvements

### Current Limitations
- **Single-process in-memory defaults:** `LUMEN_STORE=memory` (`VectorStore`) and `api/ratelimit.py` (`_buckets`) cannot be shared across multiple Uvicorn workers or horizontally scaled Render instances.
- **Ephemeral Render filesystem on free tier:** User-uploaded files and indexes disappear across container restarts unless a Render Persistent Disk or `PgVectorStore` is configured.
- **No OCR for scanned PDFs:** `pypdf` extracts embedded text only; image-only scanned PDFs trigger HTTP `400` (`No extractable text found`).
- **In-memory BM25 rebuilds:** `BM25Index` is built in memory from `store.chunks()`, which suits tens of thousands of chunks rather than multi-million-chunk corpora.
- **Single shared index in demo UI:** The demo UI uses a single shared index (and `ADMIN_KEY` if set); `PgVectorStore` supports `LUMEN_NAMESPACE`, but per-user session auth/tenant routing is not wired into the FastAPI routes or UI.

### Planned / Recommended Next Improvements
- Distributed rate limiting (e.g., Redis) and background task queue for multi-minute multi-PDF ingestion.
- Postgres full-text search (`tsvector`/GIN) to replace in-memory BM25 scanning when using `pgvector`.
- Optional OCR fallback (`pypdf`/Tesseract or Docling OCR) for scanned PDFs.
- Authenticated per-user `LUMEN_NAMESPACE` routing in the API and UI.

---

## Screenshots and Demo

No screenshot image files are currently stored in the repository (`docs/` contains Markdown technical guides only).

Recommended screenshots to capture locally from `http://127.0.0.1:8000/demo/` and `http://127.0.0.1:8000/docs` and place under `docs/images/`:
1. `docs/images/demo-qa-citations.png` — Grounded Groq answer with clickable citation badges and expanded source/page snippet panel.
2. `docs/images/demo-abstention.png` — Refusal response showing retrieval confidence / reader answerability below threshold.
3. `docs/images/demo-eval-metrics.png` — `/eval` retrieval scorecard (`recall@k`, `mrr`, `ndcg@k`) and missing ground-truth warning banner.
4. `docs/images/swagger-docs.png` — FastAPI `/docs` OpenAPI schema.

*Placeholders (add files above before uncommenting):*
- `<!-- ![Grounded Answer and Citations](docs/images/demo-qa-citations.png) -->`
- `<!-- ![Swagger API Documentation](docs/images/swagger-docs.png) -->`

---

## Engineering Concepts Demonstrated

- **REST & Streaming API Design:** Clean validation (`400`/`401`/`403`/`409`/`413`/`422`/`429`/`503`), SSE streaming (`POST /query/stream`), OpenAPI schemas, and constant-time HMAC admin key checking (`hmac.compare_digest`).
- **Concurrency & Thread-Safety Engineering:** Safe bridging of async ASGI request lifecycles (`asyncio.Lock`, `asyncio.CancelledError`, `asyncio.shield`) with blocking CPU threads (`asyncio.to_thread`, `threading.RLock`, snapshot isolation in `VectorStore`) and atomic filesystem replacement (`NamedTemporaryFile` + `os.replace`).
- **End-to-End Document Ingestion Pipelines:** Bounded upload streaming, deterministic Windows-safe file-handle cleanup, SHA-256 content fingerprinting, page-preserving chunking, and structural contextual headers.
- **Hybrid Information Retrieval:** L2-normalized dense cosine search, Okapi BM25, Reciprocal Rank Fusion, and optional cross-encoder reranking behind clean `Store`, `Embedder`, and `Reranker` protocols.
- **Evidence Traceability & Guardrails:** Deterministic server-constructed citations, strict grounding prompts, similarity confidence gates, ONNX SQuAD 2.0 extractive answerability verification, and secret-safe provider error sanitization.
- **Quantitative RAG Evaluation:** Ranked retrieval metrics (`Recall@K`, `MRR`, `nDCG@K`), held-out abstention calibration (AUROC), claim-level failure attribution, and CI regression gates.
- **Observability & Configuration Hygiene:** Environment-driven config (`config.py`), structured stage-level upload timing logs, and privacy-preserving OpenTelemetry spans (`tracing.py`).

### Questions Worth Exploring

1. Why does `asyncio.shield(asyncio.to_thread(...))` alone fail to protect an `asyncio.Lock` on HTTP client disconnection, and how do `_active_index_future` and `_index_worker_lock` close that gap?
2. Why does dense `FastEmbed` retrieval beat `hybrid` (BM25 + RRF) on the `eval_v2` dataset (`MRR 0.9485` vs `0.9149`), while `BM25` dominates when using `HashingEmbedder`?
3. Why does cosine similarity struggle on "near-miss" unanswerable questions (AUROC `0.6917` on `eval_v2`), and how does the SQuAD 2.0 extractive reader address that failure mode?
4. What changes are required to move `VectorStore` and `ratelimit.py` from single-process persistence to a horizontally scaled deployment?
5. Why should citation metadata be assembled server-side from retrieved `Chunk` objects rather than generated by the LLM?

---

## Conclusion

Evidence-Grounded Document Intelligence System demonstrates how to move a RAG application past a prototype by pairing fast hybrid retrieval and Groq synthesis with bounded upload handling, thread-safe index synchronization, server-enforced citations, optional two-stage abstention, and an automated retrieval/abstention evaluation harness.
