"""FastAPI entry point. Run with: python -m uvicorn rag.main:app"""
import re
import logging
import tempfile
from dataclasses import replace
from pathlib import Path
import httpx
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
from .embeddings import EmbeddingIndex
from .conversation import resolve_question
from .study import plan_answer, followup_facet
from .public_demo import DemoGuard, DEMO_WORKSPACE, DEMO_FILES


def workspace_id(x_workspace_id: Annotated[str | None, Header()] = None):
    if not x_workspace_id or not re.fullmatch(r"[a-f0-9]{64}", x_workspace_id):
        raise HTTPException(400, "A valid workspace ID is required.")
    return x_workspace_id


class Question(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    document_ids: list[str] | None = Field(default=None, max_length=25)
    top_k: int = Field(default=5, ge=1, le=8)
    previous_topic: str | None = Field(default=None, max_length=1000)


def create_app(settings=None):
    settings = settings or Settings.from_env()
    demo_directory = None
    if settings.public_demo:
        # Never open a local user database or contact external model providers in the free demo.
        demo_directory = tempfile.TemporaryDirectory(prefix="sourcewise-public-")
        settings = replace(settings, database=Path(demo_directory.name) / "knowledge.db",
                           llm_base_url="", llm_model="", llm_api_key="", embedding_model="")
    store = Store(settings.database)
    if settings.public_demo:
        for filename in DEMO_FILES:
            store.ingest(DEMO_WORKSPACE, filename, (ROOT / "examples" / filename).read_bytes())
    embedding_index = EmbeddingIndex(store, settings) if settings.embedding_model else None
    app = FastAPI(title="Sourcewise RAG API", version="2.2.0",
                  description="Document retrieval and cited answers for a local-first workspace.",
                  docs_url=None if settings.public_demo else "/docs",
                  redoc_url=None if settings.public_demo else "/redoc",
                  openapi_url=None if settings.public_demo else "/openapi.json")
    if settings.public_demo:
        app.state.demo_directory = demo_directory
        app.add_middleware(DemoGuard)

    def current_workspace(x_workspace_id: Annotated[str | None, Header()] = None):
        return DEMO_WORKSPACE if settings.public_demo else workspace_id(x_workspace_id)

    @app.get("/api/health")
    def health():
        return {"status": "ok", "generation": "llm" if settings.generation_enabled else "extractive",
                "retrieval": "hybrid" if embedding_index else "bm25",
                "embedding_backend": settings.embedding_backend if embedding_index else None,
                "conversation": True, "public_demo": settings.public_demo}

    @app.get("/api/documents")
    def documents(workspace=Depends(current_workspace)):
        return store.list_documents(workspace)

    @app.post("/api/documents", status_code=201)
    def upload(file: Annotated[UploadFile, File()], workspace=Depends(current_workspace)):
        if settings.public_demo:
            raise HTTPException(403, "Uploads are disabled in the public demo.")
        try:
            data = file.file.read(MAX_BYTES + 1)
            document, duplicate = store.ingest(workspace, file.filename or "document", data)
            return {"document": document, "duplicate": duplicate}
        except DocumentError as e:
            raise HTTPException(400, str(e)) from None
        finally:
            file.file.close()

    @app.post("/api/demo", status_code=201)
    def demo(workspace=Depends(current_workspace)):
        if settings.public_demo:
            raise HTTPException(403, "The public knowledge base is preloaded.")
        try:
            document, duplicate = store.ingest(workspace, "rag-field-guide.md",
                (ROOT / "examples" / "rag-field-guide.md").read_bytes())
            return {"document": document, "duplicate": duplicate}
        except DocumentError as e:
            raise HTTPException(400, str(e)) from None

    @app.delete("/api/documents/{document_id}")
    def delete(document_id: str, workspace=Depends(current_workspace)):
        if settings.public_demo:
            raise HTTPException(403, "Deletion is disabled in the public demo.")
        if not store.delete(workspace, document_id):
            raise HTTPException(404, "Document not found.")
        return {"deleted": True}

    @app.post("/api/chat")
    def chat(body: Question, workspace=Depends(current_workspace)):
        question = body.question.strip()
        if len(question) < 2:
            raise HTTPException(400, "Enter a question.")
        retrieval_query, model_question, topic, followup = resolve_question(question, body.previous_topic)
        chunks = store.chunks(workspace, body.document_ids)
        # Structured document evidence is extracted from the original adjacent
        # chunks. Follow-ups use the existing contextual retrieval path.
        planner_question = followup_facet(question, body.previous_topic) if followup else question
        plan = plan_answer(planner_question, chunks, body.top_k) if chunks and planner_question else None
        similarities, retrieval_warning = None, None
        if embedding_index and chunks:
            try:
                similarities = embedding_index.similarities(workspace, retrieval_query, chunks)
            except (ImportError, OSError, RuntimeError, ValueError, TypeError, KeyError, httpx.HTTPError):
                # Provider failures should not prevent local retrieval or leak credentials/text.
                logging.getLogger(__name__).warning("Semantic embedding unavailable; using lexical retrieval")
                retrieval_warning = "Semantic model unavailable; using stricter keyword search."
        ranked = retrieve(retrieval_query, chunks, body.top_k,
                          similarities=similarities, semantic_threshold=settings.semantic_threshold)
        strategy = plan["strategy"] if plan else "hybrid" if similarities is not None else "keyword"
        if plan and not settings.generation_enabled:
            answer, mode, generation_warning = plan["answer"], "extractive", plan["warning"]
            sources = plan["sources"]
        else:
            sources = list(plan["sources"]) if plan else []
            known = {src["id"] for src in sources}
            sources.extend(src for src in ranked if src["id"] not in known)
            sources = sources[:16]
            answer, mode, generation_warning = generate(model_question, sources, settings,
                                                          retrieval_question=retrieval_query)
            if plan and (mode == "extractive" or (mode == "no-evidence" and generation_warning)):
                answer, mode, generation_warning = plan["answer"], "extractive", " ".join(w for w in (generation_warning,plan["warning"]) if w) or None
                sources = plan["sources"]
        warning = " ".join(w for w in (retrieval_warning, generation_warning) if w) or None
        if mode == "no-evidence":
            sources = []
        return {"answer": answer, "mode": mode, "warning": warning, "strategy": strategy,
                "retrieval": "hybrid" if similarities is not None else "bm25",
                "topic": topic, "followup": followup,
                "sources": [{"id": i, **{k: src[k] for k in ("document_id", "name", "page", "ordinal", "text", "score")}}
                            for i, src in enumerate(sources, 1)]}

    @app.get("/")
    def index():
        return FileResponse(ROOT / "static" / "index.html")

    app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
    return app


app = create_app()
