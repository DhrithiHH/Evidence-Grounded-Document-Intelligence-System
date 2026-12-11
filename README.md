# Evidence-Grounded Document Intelligence System

**Evidence Intelligence** is a production-ready RAG engine with a built-in evaluation harness — vector search, hybrid retrieval (BM25 + Reciprocal Rank Fusion), cross-encoder reranking, numbered citations, evidence-grounded Groq answers, abstention, and measurable Recall@K, MRR, and nDCG.

---

## 1. Project Overview

Evidence-Grounded Document Intelligence System (short name: **Evidence Intelligence**) ingests `.txt`, `.md`, `.html`/`.htm`, `.pdf`, `.docx`, and optional `.pptx` documents, indexes them with configurable local embeddings (`FastEmbed` BGE-small or deterministic `HashingEmbedder` for offline tests), retrieves top passages via dense vector search, sparse BM25, or hybrid RRF, optionally reranks and checks answerability, and synthesizes evidence-grounded answers through the **Groq OpenAI-compatible API** (or an offline extractive fallback when no Groq key is configured).

The Python package is `evidence_grounded_doc_rag`, the distribution package is `evidence-grounded-document-intelligence`, and the CLI is exposed as both `evidence-intelligence` and `lumen`.

---

## 2. Features

- **Multi-format document ingestion**: `.txt`, `.md`, `.html`/`.htm` (built-in), `.pdf` (`[pdf]`), `.docx` (`[docx]`), and optional layout-aware Docling (`[docling]`).
- **Sentence-aware chunking**: Configurable word window (`chunk_size`) and token carry-over (`overlap`), plus optional deterministic contextual chunk headers (`LUMEN_CONTEXTUAL=1`).
- **Pluggable embeddings**:
  - `fastembed` (`BAAI/bge-small-en-v1.5`, local ONNX on CPU, no API key required)
  - `hashing` (deterministic offline feature hasher for fast tests and CI)
  - `openai` (optional explicit compatibility mode)
- **Three retrieval modes**: `vector`, `bm25`, and `hybrid` (Reciprocal Rank Fusion).
- **Optional cross-encoder reranking**: ONNX `fastembed` cross-encoder (`LUMEN_RERANKER`).
- **Groq answer generation + offline extractive fallback**: Uses `GROQ_API_KEY`, `GROQ_BASE_URL`, and `GROQ_CHAT_MODEL` via the OpenAI-compatible SDK, with safe fallback to extractive passage synthesis when unconfigured.
- **Evidence-grounded citations**: Citations (`[1]`, `[2]`, ...) are built directly from retrieved chunks (`doc_id`, `source`, optional `context`, `score`), never fabricated by the LLM.
- **Two-stage abstention**: Similarity confidence gate (`LUMEN_ABSTAIN_THRESHOLD`) and optional SQuAD 2.0 ONNX extractive reader gate (`LUMEN_READER`).
- **Streaming responses**: Server-Sent Events (`POST /query/stream`) using async non-blocking clients.
- **Built-in evaluation harness**: `Recall@K`, `Precision@K`, `MRR`, `nDCG@K`, `Hit Rate`, abstention calibration (`evidence_grounded_doc_rag.eval.abstention`), claim-level failure attribution (`--claims`), and optional DeepEval answer judging (`eval-answers`).
- **Interactive web demo & OpenAPI docs**: Served directly by FastAPI at `/demo/` and `/docs`.
- **Native Python execution**: Runs directly on Windows and deploys cleanly to Render without Docker.

---

## 3. Architecture

```mermaid
flowchart TD
    subgraph Ingest
        U[Upload / Local Docs] --> LD[Document Loaders]
        LD --> C[Sentence Chunker + Optional Contextual Headers]
        C --> E1[Embedder: FastEmbed / Hashing]
        E1 --> VS[(VectorStore / Optional pgvector)]
        C --> BM25[(BM25 Sparse Index)]
    end
    subgraph Query
        Q[Question] --> E2[Query Embedder]
        E2 --> DS[Dense Cosine Search]
        VS --> DS
        Q --> SS[BM25 Search]
        BM25 --> SS
        DS --> RRF[Hybrid RRF / Optional Cross-Encoder Rerank]
        SS --> RRF
        RRF --> AB{Abstention & Reader Gates}
        AB -->|Insufficient evidence| REF[Refuse without guessing]
        AB -->|Grounded evidence| LLM[Groq Chat Completions / Offline Extractive Fallback]
        LLM --> ANS[Answer + Verified Citations]
    end
```

See [docs/architecture.md](docs/architecture.md) for module-level layout and OpenTelemetry tracing details.

---

## 4. Tech Stack

- **Backend**: Python 3.11 / 3.12, FastAPI, Starlette, Uvicorn, Pydantic
- **LLM Generation**: Groq API (`https://api.groq.com/openai/v1`) via `openai` Python SDK (sync + async)
- **Embeddings & Reranking**: `fastembed` (ONNX Runtime, `BAAI/bge-small-en-v1.5`), NumPy cosine similarity, pure-Python BM25 + RRF
- **Parsing**: stdlib `html.parser`, `pypdf`, `python-docx`, optional `docling`
- **Storage**: Atomic file-backed `VectorStore` (`vectors.npy` + `chunks.json` + retained uploads) or optional PostgreSQL + `pgvector`
- **CLI & Testing**: Typer, pytest, pytest-asyncio, ruff
- **Hosting**: Render native Python Web Service

---

## 5. RAG Pipeline

1. **Document Upload / Ingestion**: Files are validated for extension and size (`LUMEN_MAX_UPLOAD_BYTES`, `LUMEN_MAX_UPLOAD_FILES`), parsed in worker threads, and original uploads are atomically saved under `APP_DATA_DIR/uploads`.
2. **Chunking**: Text is split on sentence boundaries into overlapping windows (`chunk_size`, `overlap`, bounded by `LUMEN_MIN_CHUNK_SIZE`..`LUMEN_MAX_CHUNK_SIZE`).
3. **Embedding**: Chunks (with optional `Document` / `Section` contextual headers) are L2-normalized and embedded.
4. **Indexing**: Vectors and chunk metadata are stored in `VectorStore` and atomically persisted to `LUMEN_INDEX_DIR` (`vectors.npy` and `chunks.json`).
5. **Retrieval**: Queries run in `vector`, `bm25`, or `hybrid` mode.
6. **Hybrid Ranking & Optional Reranking**: Hybrid mode fuses dense and sparse lists with Reciprocal Rank Fusion (`RRF_K=60`). When `LUMEN_RERANKER` is set, `k * LUMEN_RERANK_POOL` candidates are re-scored by the ONNX cross-encoder.
7. **Abstention Gates**: If `LUMEN_ABSTAIN_THRESHOLD` or `LUMEN_READER` rejects the retrieved evidence, the engine returns `ABSTAIN_TEXT` without calling Groq.
8. **Evidence-Grounded Generation & Citations**: Retrieved chunks are formatted as `[1]`, `[2]`, ... and sent to Groq with a strict grounding prompt (or stitched offline). Citation metadata is derived directly from retrieved chunks.

---

## 6. Retrieval Strategies

- **`vector`**: Dense cosine similarity over L2-normalized embeddings (plus optional lightweight lexical overlap blend when no cross-encoder is active). Best for semantic and paraphrased queries with `fastembed`.
- **`bm25`**: Exact keyword matching with term frequency saturation and document length normalization (`k1=1.5`, `b=0.75`). Strong on identifiers, codes, and exact phrases.
- **`hybrid`** *(default)*: Combines `vector` and `bm25` using Reciprocal Rank Fusion (`sum(1 / (60 + rank))`).

---

## 7. Hybrid Retrieval and Reranking

On the bundled `v2` evaluation set (120 documents, 153 answerable questions, `k=5`), measured results recorded in [docs/benchmarks.md](docs/benchmarks.md) show:

- **With `BAAI/bge-small-en-v1.5` (`fastembed`)**:
  - `vector-only`: Recall@5 `0.97`, MRR `0.95`, nDCG@5 `0.94`
  - `BM25 only`: Recall@5 `0.90`, MRR `0.88`, nDCG@5 `0.87`
  - `hybrid (BM25 + RRF)`: Recall@5 `0.97`, MRR `0.91`, nDCG@5 `0.91`
  - `vector-only + rerank` (`Xenova/ms-marco-MiniLM-L-6-v2`): Recall@5 `0.98`, MRR `0.97`, nDCG@5 `0.96`
- **With offline `HashingEmbedder`**:
  - `BM25 only` leads (`Recall@5 0.90`, `MRR 0.88`), making offline CI deterministic without model downloads.

---

## 8. Evidence-Grounded Answering

When `GROQ_API_KEY` and `GROQ_CHAT_MODEL` are configured, `evidence_grounded_doc_rag/llm.py` sends a system prompt instructing the model to answer **only** using the numbered context passages and cite inline as `[1]`, `[2]`, or say it does not know.

When Groq is not configured, the engine stays in offline extractive mode and returns `(offline extractive answer)` grounded directly in the top retrieved passages (or the extractive reader span sentence when `LUMEN_READER_ANSWERS=1`).

---

## 9. Citation Generation

Citations are constructed deterministically from the retrieved `ScoredChunk` list in `evidence_grounded_doc_rag/llm.py` (`_citations()`):

```json
{
  "n": 1,
  "doc_id": "deploys-ops",
  "source": "deploys-ops.md",
  "context": null,
  "score": 0.8421
}
```

Because citation records are populated from stored `Chunk` objects rather than parsed from free-form LLM output, every citation maps to a real indexed document and chunk score.

---

## 10. Abstention

Two optional gates prevent guessing when evidence is weak or missing:

1. **Retrieval confidence gate (`LUMEN_ABSTAIN_THRESHOLD`)**: Compares the top cosine similarity (or cross-encoder sigmoid score) against the threshold. Below threshold, the engine refuses immediately without calling Groq.
2. **Extractive answerability reader (`LUMEN_READER`)**: Runs an ONNX SQuAD 2.0 model to score `best_span - no_answer` against `LUMEN_READER_THRESHOLD`, catching near-miss questions where a document exists on the right topic without containing the answer.

See [docs/abstention.md](docs/abstention.md) for calibrated thresholds and AUROC measurements.

---

## 11. Evaluation Metrics

The built-in harness (`evidence_grounded_doc_rag/eval/`) computes:

- **Retrieval**: `Recall@K`, `Precision@K`, `MRR`, `nDCG@K`, and `Hit Rate` (including per-category breakdowns and unanswerable question counts).
- **Claim Diagnostics (`--claims`)**: Splits answers into claims and labels each as `supported`, `distractor`, or `unsupported`, attributing failures to `retrieval-miss` vs `generation-error`.
- **Abstention Calibration**: Stratified 50/50 split, AUROC (near-miss vs off-topic), Youden's J, and conservative false-refusal operating points.

---

## 12. Groq Integration

Groq is integrated through the existing OpenAI-compatible client in `evidence_grounded_doc_rag/llm.py` for **chat answer generation only** (never for embeddings):

- `GROQ_API_KEY`: Authentication key (never sent if empty; never logged or returned in API errors).
- `GROQ_BASE_URL`: Defaults to `https://api.groq.com/openai/v1`.
- `GROQ_CHAT_MODEL`: Explicit chat model ID (for example, `llama-3.1-8b-instant` or `llama-3.3-70b-versatile`).

Both non-streaming (`/query`) and SSE streaming (`/query/stream`) use pooled async clients with 30s timeouts, safe handling of empty-choice stream chunks, and sanitized `503` / SSE error payloads on authentication, rate-limit, or timeout failures.

---

## 13. Local Installation on Windows

Requires **Python 3.11 or 3.12** (`requires-python = ">=3.11,<3.13"`).

```powershell
cd "D:\Evidence-Grounded Document Intelligence System"
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -e ".[embed,pdf,dev]"
```

Optional extras:
- `[rerank]` — cross-encoder reranking (`fastembed`)
- `[reader]` — SQuAD 2.0 ONNX answerability reader (`onnxruntime`, `tokenizers`, `huggingface-hub`)
- `[pgvector]` — PostgreSQL + pgvector backend (`psycopg[binary]`)
- `[tracing]` — OpenTelemetry export

---

## 14. `.env` Configuration

Copy `.env.example` to `.env` (never commit `.env`):

```env
APP_ENV=development
GROQ_API_KEY=your_groq_api_key_here
GROQ_BASE_URL=https://api.groq.com/openai/v1
GROQ_CHAT_MODEL=llama-3.1-8b-instant

LUMEN_EMBEDDER=fastembed
LUMEN_STORE=memory
APP_DATA_DIR=./data
LUMEN_INDEX_DIR=./data/index

ADMIN_KEY=
LUMEN_SEED_SAMPLE=1
LUMEN_MAX_UPLOAD_BYTES=10485760
```

See [docs/configuration.md](docs/configuration.md) for all optional retrieval, abstention, reader, and tracing settings.

---

## 15. Local Execution Commands

Start the FastAPI server with reload on Windows:

```powershell
uvicorn evidence_grounded_doc_rag.api.app:app --host 127.0.0.1 --port 8000 --reload
```

Open:
- Browser Demo UI: `http://127.0.0.1:8000/demo/`
- Swagger API Docs: `http://127.0.0.1:8000/docs`
- Health Check: `http://127.0.0.1:8000/health`

Or use the CLI:

```powershell
evidence-intelligence ingest data/docs
evidence-intelligence ask "How many approvals does a billing change need?"
evidence-intelligence eval data/eval.jsonl --k 3
```

---

## 16. API Endpoints and Example Requests

| Method | Path | Auth | Description |
|---|---|---|---|
| `GET` | `/` | Public | Redirects to `/demo/` |
| `GET` | `/health` | Public | Engine, embedder, Groq mode, and lock status |
| `GET` | `/stats` | Public | Indexed chunk count and embedding dimension |
| `POST` | `/ingest` | `X-Admin-Key` (if set/hosted) | Ingest JSON documents |
| `POST` | `/ingest/upload` | `X-Admin-Key` (if set/hosted) | Upload and persist files |
| `POST` | `/ingest/sample` | `X-Admin-Key` (if set/hosted) | Index bundled sample corpus (`data/docs`) |
| `POST` | `/reset` | `X-Admin-Key` (if set/hosted) | Clear the active index |
| `POST` | `/query` | Public | Retrieve + generate grounded answer & citations |
| `POST` | `/query/stream` | Public | Server-Sent Events streaming answer & citations |
| `GET` | `/eval` | Public | Run retrieval evaluation on a dataset under `data/` |

Example PowerShell calls:

```powershell
# Health check
curl.exe http://127.0.0.1:8000/health

# Query
curl.exe -X POST http://127.0.0.1:8000/query `
  -H "Content-Type: application/json" `
  -d "{\"question\":\"How long is an on-call rotation?\",\"mode\":\"hybrid\",\"k\":5}"
```

---

## 17. Testing Commands

```powershell
pytest -q
ruff check evidence_grounded_doc_rag tests
python scripts/check_eval.py data/eval.jsonl --k 3
python scripts/validate_eval_set.py
```

Tests run deterministically offline (`tests/conftest.py` clears `GROQ_API_KEY`, `GROQ_CHAT_MODEL`, and `OPENAI_API_KEY`) and test Groq sync/async/streaming/error paths using mocks.

---

## 18. Render Deployment Instructions

A `render.yaml` Blueprint is included for a native Python Web Service (no Docker):

- **Runtime**: `python`
- **Build Command**: `pip install -e ".[embed,pdf]"`
- **Start Command**: `uvicorn evidence_grounded_doc_rag.api.app:app --host 0.0.0.0 --port $PORT`
- **Health Check Path**: `/health`

Set `GROQ_API_KEY`, `GROQ_CHAT_MODEL`, and `ADMIN_KEY` in the Render dashboard environment variables. See [DEPLOYMENT.md](DEPLOYMENT.md) for the complete Render setup guide.

---

## 19. Storage and Persistence Explanation

- **Local (`LUMEN_STORE=memory`)**: `VectorStore` writes `vectors.npy` and `chunks.json` atomically to `LUMEN_INDEX_DIR` (default `./data/index`), and `/ingest/upload` stores original uploaded files under `APP_DATA_DIR/uploads`. An `asyncio.Lock` serializes single-process writes.
- **Render without a persistent disk**: Render's default container filesystem is ephemeral — restarting or redeploying resets `./data/index` and uploaded files. Use `LUMEN_SEED_SAMPLE=1` if you want the sample corpus preloaded at startup, or attach a Render Persistent Disk (`APP_DATA_DIR=/var/data`, `LUMEN_INDEX_DIR=/var/data/index`) on a paid plan.
- **Multi-instance or durable managed persistence**: Use `LUMEN_STORE=pgvector` with a managed PostgreSQL + `pgvector` database (`LUMEN_PG_DSN`, `pip install -e ".[embed,pdf,pgvector]"`). Note that the file-backed `VectorStore` and in-memory rate limiter in `evidence_grounded_doc_rag/api/ratelimit.py` are single-instance only and must not be shared across multiple concurrent Render instances.

---

## 20. Limitations and Future Improvements

- File-backed `VectorStore` (`LUMEN_STORE=memory`) and `ratelimit.py` are single-process/single-instance; multi-worker or multi-instance production scaling requires `LUMEN_STORE=pgvector` and a shared rate-limit store.
- Render Free instances do not include persistent disks; uploaded documents and local indexes do not survive instance redeploys unless a Render Persistent Disk or managed PostgreSQL (`pgvector`) is configured.
- BM25 sparse search currently builds its in-memory index from `store.chunks()`, which scales comfortably to tens of thousands of chunks; very large corpora would benefit from database-native full-text search.
- `eval-answers` DeepEval judging still expects an OpenAI judge key (`OPENAI_API_KEY`) by default unless a custom `Scorer` is supplied; use `eval-answers --claims` for offline claim attribution.
