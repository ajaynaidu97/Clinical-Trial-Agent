## Clinical Trial AI

An end-to-end Retrieval-Augmented Generation (RAG) web app for analyzing clinical trial documents and answering queries. It provides a FastAPI backend, a lightweight frontend, SBERT embeddings, and a persistent ChromaDB vector store. Optional LLM responses are powered via OpenRouter.

### Key Features
- Document upload (.pdf, .csv) with background processing and chunking
- SBERT embeddings stored in ChromaDB (persistent)
- Query processing with intent routing and RAG pipeline
- Optional LLM generation with context via OpenRouter
- Simple, responsive frontend served by the backend

---

## Architecture Overview

- `clinical_trial_ai/backend/main.py`: FastAPI app, mounts static frontend, wires routers, lifecycle.
- `clinical_trial_ai/backend/api/routers/`:
  - `system.py`: health and system status.
  - `documents.py`: upload, list, get, delete, summarize.
  - `queries.py`: query endpoint using RAG.
- `clinical_trial_ai/backend/api/dependencies.py`: App state and initialization of pipeline components.
- `clinical_trial_ai/backend/services/ai_layer/`:
  - `langgraph_flow.py`: Orchestrates upload, search, summarize, RAG query.
  - `llm_service.py`: OpenRouter provider integration (optional).
  - `rag_query_tool.py`: Intent classification, RAG flow, API fallback.
  - `upload_tool.py`, `search_tool.py`, `summary_tool.py`, `reasoning_tool.py`: Core tools.
- `clinical_trial_ai/backend/services/text_processing/`: Cleaning, chunking, preprocessing pipeline.
- `clinical_trial_ai/backend/services/embeddings/sbert_embed.py`: SBERT embedding generation.
- `clinical_trial_ai/backend/services/vector_db/chroma_store.py`: ChromaDB persistent store.
- `clinical_trial_ai/backend/config.py`: Configuration, env handling, LLM/provider settings.
- Frontend: `clinical_trial_ai/frontend/` (`index.html`, `app.js`, `styles.css`).

Data flow (upload to answer):
1) User uploads file → background task writes temp file
2) Upload tool reads, cleans, chunks → SBERT embeddings
3) Embeddings stored in ChromaDB (persistent)
4) User asks a question → intent classification → RAG pipeline
5) Retrieve relevant chunks → optional LLM generates answer with context → response returned

---

## Detailed Architecture and Workflow

### High-level Components

```
+-----------------------+        +-------------------------+
|  Frontend (Static)    |  HTTP  | FastAPI Backend         |
|  index.html/app.js    | <----> | routers, dependencies   |
+-----------------------+        +-----------+-------------+
                                            |
                                            v
                                   +--------+---------+
                                   | LangGraphFlow    |
                                   | (orchestration)  |
                                   +---+----+----+----+
                                       |    |    |
                +----------------------+    |    +-----------------------+
                |                           |                            |
                v                           v                            v
        +-------+--------+        +---------+---------+         +--------+---------+
        | Text Processing|        | Embeddings (SBERT) |         | Vector DB (Chroma)|
        | clean + chunk  |        | all-MiniLM-L6-v2   |         | persistent client |
        +-------+--------+        +---------+---------+         +--------+---------+
                                                |
                                                v
                                       +--------+---------+
                                       | RAG / LLM Service|
                                       | OpenRouter (opt) |
                                       +------------------+
```

### Sequence: Document Upload

```
User -> Frontend -> POST /api/v1/documents/upload (multipart file)
Backend (documents.py):
  - streams file to temp, validates size/type
  - schedules background task process_document_async
process_document_async:
  - LangGraphFlow.upload_tool.process_file(file_path)
    - FileUploadCollector -> extract content + metadata
    - ClinicalTextProcessor -> clean + chunk
    - SBERTEmbedder -> async embeddings
    - ChromaVectorStore.store_embeddings -> persist
  - update in-memory document status (uploaded -> processing -> completed)
  - remove temp file
```

Artifacts created:
- Vector entries in Chroma (ids=chunk ids, documents=chunk text, metadatas)
- No long-term raw file storage; temp files are deleted post-processing

### Sequence: Query Processing (RAG)

```
User -> Frontend -> POST /api/v1/query { query, top_k }
Backend (queries.py):
  - flow.process_query(query, top_k)
LangGraphFlow.rag_query_handler.process_query:
  - classify intent via LLMService (if configured) else fallback
  - decide data source (user_upload vs API fallback)
  - _run_rag_pipeline(query):
      - embed query (SBERTEmbedder)
      - similarity_search (ChromaVectorStore)
      - rank chunks by similarity + keyword overlap
      - generate context (top chunks)
      - if LLM configured: generate_with_context(query, context)
        else: deterministic fallback
      - summary + insights
  - return response, context, chunks, metadata
```

### Component Responsibilities
- `UploadTool`: File collection → text normalization → chunking → embedding → storage
- `SearchTool`: Keyword/text search and doc chunk retrieval from vector store
- `SummaryTool`: Lightweight concatenation summary for previews or fallback
- `LLMService`: OpenRouter provider via OpenAI-compatible API; optional
- `ChromaVectorStore`: Persistent client operations: add, query, get, delete
- `ClinicalTextProcessor` stack: cleaning (`cleaning.py`) + chunking (`chunking.py`)

### Data Model (chunks stored in Chroma)
- id: unique chunk id (e.g., `<doc_id>_chunk_<n>`)
- documents: raw chunk text
- metadatas: JSON with at least `document_id`, `chunk_index`, and any provenance
- embeddings: float vectors generated by SBERT

### Deployment Topology
- Local Dev (Docker Compose): single service exposing `8000` with bind-mounted code + persistent volumes for `data/chroma` and `model_cache`
- Bare metal/venv: same structure; `./data/chroma` used for persistence by default

### Error Handling and Fallbacks
- Upload: rejects unsupported types or >150 MB with HTTP 400/413
- RAG: if no chunks retrieved, tries sample chunks to guide user; if LLM is not configured, falls back to deterministic summaries
- LLM: if provider not configured or call fails, returns explicit error message in response

### Performance Notes
- SBERT encoding runs off-thread (`asyncio.to_thread`), leveraging CPU/GPU/MPS if available
- Chroma persistent client avoids server dependency and reduces operational overhead
- Rank combines similarity and simple keyword overlap; tune `top_k` per use-case

### Security Considerations
- CORS is permissive for development; restrict in production
- Uploaded files are kept in temp storage only during processing and then removed
- No PII/PHI redaction included; add upstream sanitization if ingesting sensitive data

---

## Getting Started

### Prerequisites
- Docker and Docker Compose (recommended), or
- Python 3.11+, `pip`, and system deps (see Dockerfile for hints)

### Environment Variables
Create a `.env` file at `clinical_trial_ai/backend/.env` (you can also generate an example via `Config.create_sample_env_file()`):

```
LLM_PROVIDER=openrouter
OPENROUTER_API_KEY=your_openrouter_key
OPENROUTER_MODEL=anthropic/claude-3.5-sonnet
VECTORDB_HOST=localhost
VECTORDB_PORT=8000
VECTORDB_COLLECTION=clinical_embeddings
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

Notes:
- LLMs are optional. Without an OpenRouter key, the app still works with deterministic fallbacks.
- The backend loads `.env` from `clinical_trial_ai/backend/.env` by default.

### Run with Docker (recommended)

```
docker-compose up --build
```

This will:
- Build the image from `Dockerfile`
- Start FastAPI on `http://localhost:8000`
- Mount the repo into `/app` for live reload
- Persist embeddings and caches via named volumes

### Run locally (without Docker)

1) Install system deps as needed (see Dockerfile `apt-get` lines for guidance).
2) Create and activate a virtualenv, then install Python deps:

```
pip install -r requirements.txt
```

3) Set environment variables (or create `clinical_trial_ai/backend/.env`).
4) Start the server:

```
uvicorn clinical_trial_ai.backend.main:app --host 0.0.0.0 --port 8000 --reload
```

Access the app at `http://localhost:8000`.

---

## Frontend

- Served at `/` by FastAPI (`index.html` + `app.js` + `styles.css`)
- Chat UI supports attaching files (PDF, CSV). The backend enforces a 150 MB limit.
- API base is auto-detected via `window.location.origin` in `app.js`.

---

## API

Interactive API docs: `http://localhost:8000/docs`

Base prefix: `/api/v1`

### Health and System
- `GET /api/v1/health`
- `GET /api/v1/systemstatus`
- `GET /api/v1/system/agents`

### Documents
- `POST /api/v1/documents/upload` (multipart form `file`)
- `GET /api/v1/documents` (list)
- `GET /api/v1/documents/{document_id}` (info)
- `POST /api/v1/documents/{document_id}/summary`
- `DELETE /api/v1/documents/{document_id}`

Example upload:

```
curl -X POST \
  -F "file=@/path/to/file.pdf" \
  http://localhost:8000/api/v1/documents/upload
```

### Queries
- `POST /api/v1/query`

Request body:
```
{
  "query": "What are the primary endpoints?",
  "top_k": 5,
  "session_id": "optional-session-id"
}
```

---

## Storage and Data

- Vector store: ChromaDB persistent client at `./data/chroma` (relative to repo root when running locally; inside container it persists via volume).
- Embeddings: SBERT `sentence-transformers/all-MiniLM-L6-v2` by default.
- Temporary uploaded files are created during background processing and removed after processing.

---

## Configuration

- Centralized in `clinical_trial_ai/backend/config.py`.
- Supports switching LLM providers and models (OpenRouter out of the box).
- You can print a configuration status or create a sample env file by running the module directly.

---

## Development Tips

- Hot reload is enabled with `--reload` (both Docker Compose and local uvicorn example).
- If spaCy or NLTK resources are missing, the code attempts to download them at runtime.
- Frontend only allows PDF/CSV uploads to match backend validation.

---

## Troubleshooting

- LLM not configured: You’ll see warnings; the app still responds with deterministic fallbacks.
- Chroma path/permissions: Ensure `data/chroma/` exists and is writable (Docker volumes handle this automatically).
- Large file errors: Uploads over 150 MB are rejected with HTTP 413.
- CORS: Configured as permissive (`*`) for development; restrict in production.

---

## License

This project is licensed under the terms of the LICENSE file included in the repository.


