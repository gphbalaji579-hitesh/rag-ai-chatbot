# Sourcewise — RAG AI Chatbot

A local-first document Q&A application. Upload PDFs, plain text or Markdown, ask questions, and inspect the evidence behind each answer.

**Works immediately without an API key** in extractive mode. Configure a compatible language model to enable Retrieval-Augmented Generation (RAG), and optionally install a sentence-transformer for dense semantic retrieval.

## Features

- Drag-and-drop PDF, TXT and Markdown ingestion, overlapping chunks, and original PDF page citations.
- Persistent SQLite knowledge base, duplicate detection and document deletion.
- BM25 keyword retrieval; optional hybrid BM25 + sentence-transformer cosine ranking.
- Evidence-grounded LLM generation using a configurable OpenAI-compatible chat-completions endpoint.
- Extractive fallback when generation is disabled, the model is unavailable, or citations are invalid.
- Interactive source references, document selection, adjustable top-K retrieval, responsive web UI, and sample knowledge base.
- FastAPI REST API with interactive documentation at `/docs`.
- Docker support and automated unit/integration tests.

## Quick start (Windows, macOS, Linux)

Python 3.11 or 3.12 recommended.

```bash
git clone https://github.com/gphbalaji579-hitesh/rag-ai-chatbot.git
cd rag-ai-chatbot
python -m venv .venv
```

Activate the environment:

- Windows PowerShell: `.venv\Scripts\Activate.ps1`
- macOS/Linux: `source .venv/bin/activate`

```bash
python -m pip install -r requirements.txt
python -m uvicorn rag.main:app --reload
```

Open **http://127.0.0.1:8000**. Click **Add sample knowledge base** or upload your own document, then ask a question.

Try: **What is hybrid retrieval?** or **How do you evaluate RAG systems?**

## Enable real generative RAG

The default offline mode retrieves and quotes relevant sentences. It does not synthesize prose with an LLM.

To enable generation, copy `.env.example` to `.env` in the repository root and configure an OpenAI-compatible chat-completions server:

```dotenv
LLM_BASE_URL=http://127.0.0.1:11434/v1
LLM_MODEL=llama3.2
LLM_API_KEY=
```

This example assumes a locally running Ollama server with the specified model installed (e.g. `ollama pull llama3.2`). Substitute a model available on your machine. The app sends requests to `LLM_BASE_URL/chat/completions`. For a hosted compatible provider, use its base URL, model ID, and API key. Provider access and charges are separate from this application. Restart Uvicorn after changing the environment.

**Privacy:** When enabled, generation sends the question and retrieved document excerpts to the configured provider. Use a local model for private documents. API keys stay on the server and must never be committed.

### Optional dense embeddings

```bash
python -m pip install -r requirements-semantic.txt
```

Set in `.env`:

```dotenv
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

Restart the server. The first use can download model weights; dense retrieval encodes the selected passages and query on each request. This is intentionally a simple small-corpus implementation, not a production vector database. Set the variable to empty to return to BM25.

## Architecture

```mermaid
flowchart LR
    U[Browser] -->|Upload document| A[FastAPI]
    A --> P[PDF or text parser]
    P --> C[Overlapping chunks]
    C --> S[(SQLite)]
    U -->|Question and selected document IDs| A
    S --> R[BM25 or hybrid retrieval]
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

1. Upload a PDF/TXT/MD document. The parser extracts text, preserving PDF page metadata.
2. Split its text into 160-word chunks with 35-word overlap. Store chunks and metadata in SQLite.
3. On a question, load only chunks from the current workspace and selected documents.
4. Rank by BM25; optionally combine with normalized dense cosine similarity, remove redundant adjacent chunks, and select top K.
5. Pass excerpts and source IDs to the configured LLM, or extract matching sentences locally.
6. Validate that the generated citation numbers refer to returned excerpts. Render citations as clickable source cards. Citation validation checks identifiers, not factual correctness.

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

Omit `document_ids` to search all documents in the workspace, or supply an array of selected IDs. An empty array searches none.

## Repository structure

```text
rag/
  config.py      Server configuration
  documents.py   Parsing and chunking
  store.py       SQLite persistence and workspace scoping
  retrieval.py   BM25 and optional dense retrieval
  generation.py  LLM prompting, citation validation, fallback
  main.py        API routes and web UI
static/          HTML, CSS, JavaScript
examples/        Sample knowledge base
tests/           Unit and integration tests
.env.example     Safe configuration template
Dockerfile       Container build
```

## Testing

```bash
python -m unittest discover -s tests -v
```

Tests cover workspace separation, retrieval, ingestion, duplicate handling, deletion, persistence, unsupported files, page-aware chunking, no-evidence answers, and mocked LLM generation/citation fallback.

## Docker

```bash
docker build -t sourcewise .
docker run --rm -p 127.0.0.1:8000:8000 -v sourcewise-data:/app/data sourcewise
```

Open http://127.0.0.1:8000. Pass model configuration using `--env-file .env` before the image name if desired; a model server must be reachable from the container.

## Limitations and deployment

- This is a small, local, single-machine portfolio project. Do not expose the demo API publicly without authentication, quota/rate limiting, HTTPS, upload-body limits, and server-side access control. A random workspace ID is only a capability; there is no user account or password system.
- Files are capped at 10 MB, 200 PDF pages, 600 chunks per document, and 25 documents/3,000 chunks per workspace. Scanned/image-only PDFs need OCR first; malformed or encrypted PDFs are rejected. Parsing untrusted PDFs in a public service should be sandboxed.
- BM25 does not understand synonyms; optional embeddings improve semantic coverage. Retrieval scores are relative ranking scores, not confidence probabilities. Lexical overlap may still return irrelevant passages.
- LLM instructions and citation validation reduce some hallucinations but cannot guarantee factual correctness or eliminate prompt injection. Verify sources. Questions are retrieved independently, not rewritten from conversation history.
- The SQLite database stays outside Git. Deleting a document removes indexed passages from the application, but is not a forensic secure erase.
- No live hosted deployment is included. Model quality, download size, latency and provider costs depend on your chosen model.

## License

MIT — see [LICENSE](LICENSE).
