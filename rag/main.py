"""FastAPI entry point. Run with: python -m uvicorn rag.main:app"""
import re
from typing import Annotated
from fastapi import FastAPI, File, Header, HTTPException, UploadFile, Depends
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from .config import Settings, ROOT
from .documents import DocumentError, MAX_BYTES
from .store import Store
from .retrieval import retrieve
from .generation import generate


def workspace_id(x_workspace_id: Annotated[str | None, Header()] = None):
    if not x_workspace_id or not re.fullmatch(r"[a-f0-9]{64}", x_workspace_id):
        raise HTTPException(400, "A valid workspace ID is required.")
    return x_workspace_id


class Question(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    document_ids: list[str] | None = Field(default=None, max_length=25)
    top_k: int = Field(default=5, ge=1, le=8)


def create_app(settings=None):
    settings = settings or Settings.from_env()
    store = Store(settings.database)
    app = FastAPI(title="Sourcewise RAG API", version="1.0.0",
                  description="Document retrieval and cited answers for a local-first workspace.")

    @app.get("/api/health")
    def health():
        return {"status": "ok", "generation": "llm" if settings.generation_enabled else "extractive",
                "retrieval": "hybrid" if settings.embedding_model else "bm25"}

    @app.get("/api/documents")
    def documents(workspace=Depends(workspace_id)):
        return store.list_documents(workspace)

    @app.post("/api/documents", status_code=201)
    def upload(file: Annotated[UploadFile, File()], workspace=Depends(workspace_id)):
        try:
            data = file.file.read(MAX_BYTES + 1)
            document, duplicate = store.ingest(workspace, file.filename or "document", data)
            return {"document": document, "duplicate": duplicate}
        except DocumentError as e:
            raise HTTPException(400, str(e)) from None
        finally:
            file.file.close()

    @app.post("/api/demo", status_code=201)
    def demo(workspace=Depends(workspace_id)):
        try:
            document, duplicate = store.ingest(workspace, "rag-field-guide.md",
                (ROOT / "examples" / "rag-field-guide.md").read_bytes())
            return {"document": document, "duplicate": duplicate}
        except DocumentError as e:
            raise HTTPException(400, str(e)) from None

    @app.delete("/api/documents/{document_id}")
    def delete(document_id: str, workspace=Depends(workspace_id)):
        if not store.delete(workspace, document_id):
            raise HTTPException(404, "Document not found.")
        return {"deleted": True}

    @app.post("/api/chat")
    def chat(body: Question, workspace=Depends(workspace_id)):
        question = body.question.strip()
        if len(question) < 2:
            raise HTTPException(400, "Enter a question.")
        chunks = store.chunks(workspace, body.document_ids)
        try:
            sources = retrieve(question, chunks, body.top_k, settings.embedding_model)
        except (ImportError, OSError, RuntimeError, ValueError):
            raise HTTPException(503, "Embedding model unavailable. Check server configuration or disable EMBEDDING_MODEL.") from None
        answer, mode, warning = generate(question, sources, settings)
        return {"answer": answer, "mode": mode, "warning": warning,
                "sources": [{"id": i, **{k: s[k] for k in ("document_id", "name", "page", "ordinal", "text", "score")}}
                            for i, s in enumerate(sources, 1)]}

    @app.get("/")
    def index():
        return FileResponse(ROOT / "static" / "index.html")

    app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
    return app


app = create_app()
