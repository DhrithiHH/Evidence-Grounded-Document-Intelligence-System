# Render Deployment Guide — Evidence-Grounded Document Intelligence System

This guide explains how to deploy **Evidence-Grounded Document Intelligence System** (**Evidence Intelligence**) as a native Python Web Service on Render without Docker.

---

## 1. Service Configuration (`render.yaml`)

The repository ships with a [`render.yaml`](render.yaml) Blueprint:

- **Runtime**: `python`
- **Python Version**: `3.11` or `3.12` (recommended: set `PYTHON_VERSION=3.11.11` or `3.12.x` in Render if Render's default differs)
- **Build Command**:
  ```bash
  pip install -e ".[embed,pdf]"
  ```
- **Start Command**:
  ```bash
  uvicorn evidence_grounded_doc_rag.api.app:app --host 0.0.0.0 --port $PORT
  ```
- **Health Check Path**: `/health`

---

## 2. Required & Recommended Render Environment Variables

Configure these in the **Render Dashboard → Environment** (do not upload `.env`):

| Variable | Value / Guidance | Required |
|---|---|---|
| `APP_ENV` | `production` | Yes |
| `GROQ_API_KEY` | Your Groq API key (`gsk_...`) | Yes (for LLM answers; omit for offline extractive mode) |
| `GROQ_BASE_URL` | `https://api.groq.com/openai/v1` | Yes |
| `GROQ_CHAT_MODEL` | e.g. `llama-3.1-8b-instant` or `llama-3.3-70b-versatile` | Yes (with `GROQ_API_KEY`) |
| `ADMIN_KEY` | Strong random secret protecting `/reset` and direct JSON `/ingest` | Strongly recommended |
| `LUMEN_EMBEDDER` | `fastembed` | Yes (or `hashing` for minimal memory) |
| `LUMEN_STORE` | `memory` (or `pgvector` with managed Postgres) | Yes |
| `LUMEN_SEED_SAMPLE` | `"1"` to seed the 7 sample docs when empty, or `"0"` to start empty | Optional |
| `APP_DATA_DIR` | `/var/data` (only when a Render Persistent Disk is mounted at `/var/data`) | Optional |
| `LUMEN_INDEX_DIR` | `/var/data/index` (when using a Persistent Disk; otherwise defaults to `data/index`) | Optional |
| `LUMEN_MAX_UPLOAD_BYTES` | `10485760` (10 MB) | Optional |

### Important Security Behavior in Production

When `APP_ENV=production` or `RENDER` is set:
- **Public visitor operations**: `POST /ingest/upload` (file upload), `POST /ingest/sample` (idempotent sample seeding), `POST /query`, `POST /query/stream`, and `GET /eval` are open to public visitors without authentication (guarded by rate limits, file-size/count caps, and content validation). Visitors share a single index—do not treat uploaded documents as private.
- **Protected administrative operations**: `/reset` and direct bulk JSON `/ingest` require the `X-Admin-Key` header when `ADMIN_KEY` is configured (`401` on mismatch, rate-limited after repeated failures), or lock automatically with `403` when `ADMIN_KEY` is left blank in production.

---

## 3. Storage & Persistence Options on Render

Choose the storage option matching your Render plan:

### Option A: Render Ephemeral Filesystem (Free / Starter without Disk)
- Works out of the box with `LUMEN_STORE=memory`.
- **Limitation**: Uploaded documents and `data/index/` are lost on every redeploy or instance restart.
- Recommended for demos with `LUMEN_SEED_SAMPLE=1` so the 7 sample policy documents are available immediately on startup.

### Option B: Render Persistent Disk (Paid Plans)
- Mount a Render Disk at `/var/data`.
- Set `APP_DATA_DIR=/var/data` and `LUMEN_INDEX_DIR=/var/data/index`.
- Uploaded originals (`/var/data/uploads`) and index files (`/var/data/index/vectors.npy`, `/var/data/index/chunks.json`) persist across restarts and single-instance deploys via atomic file replacement.
- **Limitation**: Single-instance only — do not horizontally scale multiple web instances against a file-backed `VectorStore`.

### Option C: Managed PostgreSQL + `pgvector` (Multi-Instance / Durable Storage)
- Update the build command to include the `pgvector` extra:
  ```bash
  pip install -e ".[embed,pdf,pgvector]"
  ```
- Enable the `vector` extension on your managed PostgreSQL instance (`CREATE EXTENSION IF NOT EXISTS vector;`).
- Set `LUMEN_STORE=pgvector` and `LUMEN_PG_DSN=postgresql://...`.
- Note: Original uploaded files are still written to `APP_DATA_DIR/uploads` if local disk is available, while chunk text, metadata, and embeddings live durably in PostgreSQL.

---

## 4. Cold Start & Model Download Notes

- `LUMEN_EMBEDDER=fastembed` downloads `BAAI/bge-small-en-v1.5` (ONNX) on first use and caches it in the process via `@lru_cache`.
- Do **not** run `scripts/benchmark.py` in the Render start command.
- Keep uvicorn running as a single worker (`--workers 1` / default) when using `LUMEN_STORE=memory` so all requests share the same `index_lock` and in-memory `RagEngine` state.
