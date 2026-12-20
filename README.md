# Sourcewise — RAG AI Chatbot

A local-first document Q&A application. Upload PDFs, Word documents, plain text, Markdown or CSV files, ask questions, and inspect the evidence behind each answer.

**Works immediately without an API key** in extractive mode. Configure a compatible language model to enable Retrieval-Augmented Generation (RAG), and enable dense semantic retrieval via Ollama or Sentence Transformers.

**Live portfolio demo:** [Try Sourcewise online](https://sourcewise-demo.onrender.com/) — free, read-only sample documents with clickable citations. No installation or API key required. The first visit after inactivity may take about a minute.

## Features

- Drag-and-drop PDF, DOCX, TXT, Markdown and CSV ingestion, overlapping chunks, and original PDF page citations.
- Layout-preserving chunking for newly uploaded documents; backward-compatible evidence extraction for previously indexed chunks.
- Document-aware question planning: independent evidence retrieval for common multi-part questions, matched question/answer sections, comparisons, topic-aware follow-ups and extractive overviews.
- Answers can join evidence across adjacent PDF pages, keep citations to their source chunks, and explicitly mark unsupported requested sections. No need to re-upload existing files after upgrading.
- Persistent SQLite knowledge base, duplicate detection and document deletion.
- Evidence-gated BM25 keyword retrieval with short-query term coverage and proximity filters.
- Hybrid retrieval combining lexical ranking with dense cosine similarity (Ollama or Sentence Transformers).
- Persistent, model-specific, workspace-scoped vector caching in SQLite; existing uploaded documents need no re-upload.
- Follow-up questions carry forward the current conversation topic and reset on a new chat or selected-document change.
- Insufficient-evidence responses when sources are unrelated or a model abstains.
- Evidence-grounded LLM generation using a configurable OpenAI-compatible chat-completions endpoint.
- Extractive fallback when generation is disabled, the model is unavailable, or citations are invalid.
- Interactive source references, document selection, adjustable top-K retrieval, responsive web UI, and sample knowledge base.
- FastAPI REST API with interactive documentation at `/docs`.
- Docker support and automated unit/integration tests.

## Quick start (Windows, macOS, Linux)

Python 3.11 or 3.12 recommended. The base environment also uses ordinary Python dependencies and can run on compatible newer interpreters.

```bash
git clone https://github.com/gphbalaji579-hitesh/rag-ai-chatbot.git
cd rag-ai-chatbot
python -m venv .venv
```

Activate the environment:

- Windows Command Prompt: `.venv\Scripts\activate.bat`
- Windows PowerShell: `.venv\Scripts\Activate.ps1`
- macOS/Linux: `source .venv/bin/activate`

```bash
python -m pip install -r requirements.txt
python -m uvicorn rag.main:app --reload
```

Open **http://127.0.0.1:8000**. Click **Add sample knowledge base** or upload your own document, then ask a question. Select only the documents relevant to your question.

Try: **What is hybrid retrieval?** or **What does retrieval evaluation measure?**

For longer questions, try a supported pattern such as `Define [topic] and explain its sources, classification and characteristics.`, `What are the advantages of [topic]?`, `Compare [topic A] and [topic B].`, or `Summarize the selected documents.` The planner looks at the documents themselves, not a hard-coded answer bank. It cites the original paragraphs and can return partial evidence when sources are incomplete.

## Upgrade an existing installation

Stop Uvicorn using **Ctrl+C**. From your existing repository folder, activate the same virtual environment as before and run:

```cmd
git pull origin main
python -m pip install -r requirements.txt
python -m uvicorn rag.main:app --reload
```

The SQLite database is unchanged except for a new, automatically created embedding-cache table. Your documents remain in the same workspace when using the same browser and URL. The stricter keyword retrieval works immediately, without installing any model.

## Enable local generative RAG (recommended)

Install [Ollama for Windows](https://ollama.com/download/windows) or the appropriate [Ollama installer](https://ollama.com/download) for your operating system. Make sure Ollama is running, then open a **separate terminal**:

```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text
ollama list
```

This downloads a local chat model and a local embedding model. Download size, speed, and memory usage depend on the model and machine. If the 3B model is too slow or does not fit in memory, try `ollama pull llama3.2:1b` and set `LLM_MODEL=llama3.2:1b` (the smaller model may give weaker answers).

If you **do not already have a .env file**, enable both local models by copying the preset from the repository root:

```cmd
copy local-ai.env.example .env
```

On macOS/Linux use `cp local-ai.env.example .env`. If you **already have a .env file**, keep your existing database location and edit only the relevant model settings. The preset contains:

```dotenv
LLM_BASE_URL=http://127.0.0.1:11434/v1
LLM_MODEL=llama3.2:3b
LLM_API_KEY=
EMBEDDING_BACKEND=ollama
EMBEDDING_MODEL=nomic-embed-text
OLLAMA_BASE_URL=http://127.0.0.1:11434
SEMANTIC_THRESHOLD=0.53
```

Restart the app from the repository root:

```bash
python -m uvicorn rag.main:app --reload
```

Refresh the UI. The sidebar now identifies configured LLM and hybrid retrieval. Ask a question that is covered by a selected source. The first semantic search may take a while because it embeds the selected chunks in batches. Later searches reuse the persisted vectors. The answer header says **AI-generated** when the LLM actually answered with valid citation identifiers. It says **Extractive answer** if generation fell back, or **No evidence** if there was not enough support. An unavailable embedding model falls back to stricter keyword search with a visible warning.

Local Ollama calls use its [embedding API](https://docs.ollama.com/capabilities/embeddings) and [chat completions API](https://docs.ollama.com/api/openai-chat-completions). No paid API key is needed for the local model. An internet connection is needed to download model files initially.

### Alternative: Sentence Transformers

If you prefer a Python embedding model (instead of Ollama embeddings), install the optional dependencies:

```bash
python -m pip install -r requirements-semantic.txt
```

Set in `.env`:

```dotenv
EMBEDDING_BACKEND=sentence-transformers
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

Restart Uvicorn. The first use downloads the model if not cached. Both backends implement normalized dense embeddings and batched encoding; choose either one. Ollama is the simpler option because you do not need the additional PyTorch/Sentence Transformers dependencies. The embedding threshold is a heuristic, not a calibrated probability; adjust it for your corpus if necessary.

### Optional hosted generation

A compatible hosted chat-completions endpoint can be configured using `LLM_BASE_URL`, `LLM_MODEL` and `LLM_API_KEY`; this is separate from the embedding backend. Hosted providers may charge. Generation sends the question and retrieved excerpts to that provider. An Ollama embedding endpoint receives the selected passage text, so keep its address local for private documents. Keep real API keys in `.env`, never Git.

To use entirely model-free mode, leave `LLM_BASE_URL`, `LLM_MODEL`, and `EMBEDDING_MODEL` empty.

## Architecture

```mermaid
flowchart LR
    U[Browser] -->|Upload document| A[FastAPI]
    A --> P[PDF or text parser]
    P --> C[Overlapping chunks]
    C --> S[(SQLite)]
    U -->|Question and selected document IDs| A
    S --> R[Evidence-gated BM25 or hybrid retrieval]
    S --> E2[(Cached chunk vectors)]
    E2 --> R
    A --> R
    R --> G{LLM configured?}
    G -->|Yes| L[Compatible language model]
    G -->|No or failure| E[Extractive fallback]
    L --> V[Citation ID validation]
    V -->|Valid| Q[Answer and sources]
    V -->|Invalid| E
    E --> Q
    Q --> U
```

### RAG request flow

1. Upload a PDF/DOCX/TXT/MD/CSV document. The parser extracts text, preserving PDF page metadata.
2. Split its text into 160-word chunks with 35-word overlap, preserving paragraph boundaries for newer uploads. Store chunks and metadata in SQLite.
3. On a question, load only chunks from the current workspace and selected documents.
4. Plan explicit multi-part questions, comparisons, broad summaries and matching document question headings; reconstruct adjacent chunks with original source IDs. Carry forward the original topic for explicit follow-ups. Require lexical evidence or a minimum semantic similarity, rank using BM25 and optional cosine similarity, remove redundant/weak chunks, and select up to K. Dense vectors are computed in batches and cached per chunk and model in SQLite.
5. Pass excerpts and source IDs to the configured LLM, or extract matching sentences locally.
6. Allow the model to abstain; in extractive mode, return sectioned excerpts or state which requested details were not found. Validate paragraph-level citation IDs; if invalid or unavailable, apply the conservative extractive fallback. Render citations as clickable source cards. Citation validation checks identifiers and presence, not factual correctness.

## API

All document/chat routes require an `X-Workspace-ID` header containing a 64-character lowercase hexadecimal random workspace identifier. The browser creates and stores it locally. This isolates document sets in this **local demo**; it is not account authentication.

| Method | Route | Purpose |
|---|---|---|
| GET | /api/health | Mode and retrieval status |
| GET | /api/documents | List workspace documents |
| POST | /api/documents | Multipart file upload (field `file`) |
| POST | /api/demo | Index sample document |
| DELETE | /api/documents/{id} | Delete a document and its chunks |
| POST | /api/chat | Ask a question |

Example JSON request to `POST /api/chat`:

```json
{"question":"What is hybrid retrieval?","top_k":5}

```

Omit `document_ids` to search all documents in the workspace, or supply an array of selected IDs. An empty array searches none. Optionally send the previous response's `topic` as `previous_topic` for a follow-up; the response reports whether it applied the topic and which retrieval mode actually ran.

## Repository structure

```text
rag/
  config.py      Server configuration
  documents.py   Parsing and chunking
  store.py       SQLite persistence and workspace scoping
  retrieval.py   Evidence gates, BM25 and hybrid ranking
  embeddings.py  Ollama / Sentence Transformers and cache
  conversation.py Follow-up topic resolution
  study.py       Document layout, multi-part evidence, comparisons and overviews
  generation.py  LLM prompting, citation validation, fallback
  main.py        API routes and web UI
static/          HTML, CSS, JavaScript
examples/        Sample knowledge base
tests/           Unit and integration tests
.env.example     Safe configuration template
local-ai.env.example  Local Ollama preset
Dockerfile       Container build
```

## Testing

```bash
python -m unittest discover -s tests -v
```

Tests cover workspace separation, ingestion, duplicate handling, deletion, persistence, unsupported files, page-aware chunking, data-privacy relevance regression, follow-ups, hybrid ranking, cached embedding reuse and deletion, both mocked embedding backends, mocked LLM generation/abstention/citation fallback, unseen synthetic PDF/DOCX/Markdown/TXT/CSV files, cross-page evidence, comparisons, partial questions, outline/table-of-contents rejection and public demo safeguards. Model quality still needs validation with your actual model and document corpus.

## Docker

```bash
docker build -t sourcewise .
docker run --rm -p 127.0.0.1:8000:8000 -v sourcewise-data:/app/data sourcewise
```

Open http://127.0.0.1:8000. Pass model configuration using `--env-file .env` before the image name if desired; a model server must be reachable from the container.

## Public portfolio demo (Render)

The existing local app is not suitable for direct public exposure. For a free recruiter-friendly deployment, the repository includes a dedicated **read-only public demo mode**, configured by `PUBLIC_DEMO=1`.

- Indexes three original sample documents on launch and exposes their evidence-backed answers without an AI key.
- Uses a separate temporary database, independent of any local documents or configured database path.
- Disables LLM and embedding provider calls, personal file uploads, document deletion, and the interactive API documentation.
- Enforces an 8 KiB JSON question limit, limited concurrent queries, bounded per-client/global rate caps, and same-origin security headers. These are safeguards for a small demo, not a production DDoS defense.
- No visitor questions are stored in the database. Recruiters can select documents, ask questions, follow up, and inspect source citations.
- The public site clearly labels its answers as **extractive**. Full local RAG with generative models and document upload is still available from this repository.

Run the public edition locally to preview it without affecting your private database:

```cmd
set PUBLIC_DEMO=1
python -m uvicorn rag.main:app
```

Stop the server and run `set PUBLIC_DEMO=` to return to the local edition.

`render.yaml` is a ready-to-deploy Render Blueprint. On Render, connect this GitHub repository and select branch `main`. Use the **Free** instance type. If configuring a Web Service manually:

| Setting | Value |
|---|---|
| Runtime | Python |
| Build command | `pip install -r requirements.txt` |
| Start command | `python -m uvicorn rag.main:app --host 0.0.0.0 --port $PORT --no-access-log` |
| Health check | `/api/health` |
| Environment variable | `PUBLIC_DEMO=1` |
| Python version | `3.12.10` |

Use the HTTPS URL returned by Render after deployment. Free service instances can sleep when idle and take a while to wake; sample documents are recreated on each start. No personal files or secrets should be added to GitHub or the public hosting service. See [Render's free service limitations](https://render.com/docs/free).

## Limitations and deployment

- This is a small, local, single-machine portfolio project. Do not expose the demo API publicly without authentication, quota/rate limiting, HTTPS, upload-body limits, and server-side access control. A random workspace ID is only a capability; there is no user account or password system.
- Files are capped at 10 MB, 200 PDF pages, 600 chunks per document, and 25 documents/3,000 chunks per workspace. Scanned/image-only PDFs need OCR first; malformed or encrypted PDFs are rejected. Word support is DOCX body text; CSV support is UTF-8 with a header row, and it supports evidence lookups rather than arbitrary spreadsheet formulas/analytics. Legacy DOC, XLSX, images, and video are not supported. Parsing untrusted PDFs in a public service should be sandboxed.
- BM25 does not understand synonyms; optional embeddings improve semantic coverage. Strict gates and document-layout heuristics can miss valid evidence, especially with complex questions or poorly extracted text. Extractive overviews select representative excerpts, not exhaustive summaries. Even semantic similarity can return tangential results. Retrieval scores are ranking scores, not confidence probabilities.
- LLM instructions and citation validation reduce some hallucinations but cannot guarantee factual correctness or eliminate prompt injection. Verify sources. Conversation memory tracks a single topical antecedent for explicit follow-ups; it does not retain or trust previous assistant answers and may miss complex references.
- The SQLite database stays outside Git. Deleting a document removes indexed passages and cached vectors from the application, but is not a forensic secure erase. Vector caches are model-name/backend-specific, not weight-version-specific; use a different versioned model tag if replacing weights. First-time indexing is synchronous and can take time with many documents.
- No live hosted deployment is included. Model quality, download size, latency and provider costs depend on your chosen model.

## License

MIT — see [LICENSE](LICENSE).
