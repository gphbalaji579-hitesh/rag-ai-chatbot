"""Server-side configuration. Credentials are never exposed to the browser."""
import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    database: Path
    llm_base_url: str = ""
    llm_model: str = ""
    llm_api_key: str = ""
    embedding_model: str = ""
    embedding_backend: str = "sentence-transformers"
    ollama_base_url: str = "http://127.0.0.1:11434"
    semantic_threshold: float = .53
    public_demo: bool = False

    @classmethod
    def from_env(cls):
        return cls(
            database=Path(os.getenv("RAG_DATABASE", str(ROOT / "data" / "knowledge.db"))),
            llm_base_url=os.getenv("LLM_BASE_URL", "").strip().rstrip("/"),
            llm_model=os.getenv("LLM_MODEL", "").strip(),
            llm_api_key=os.getenv("LLM_API_KEY", "").strip(),
            embedding_model=os.getenv("EMBEDDING_MODEL", "").strip(),
            embedding_backend=os.getenv("EMBEDDING_BACKEND", "sentence-transformers").strip(),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").strip().rstrip("/"),
            semantic_threshold=float(os.getenv("SEMANTIC_THRESHOLD", "0.53")),
            public_demo=os.getenv("PUBLIC_DEMO", "").strip().lower() in {"1", "true", "yes"},
        )

    def __post_init__(self):
        if self.embedding_backend not in {"ollama", "sentence-transformers"}:
            raise ValueError("EMBEDDING_BACKEND must be ollama or sentence-transformers")
        if not 0.0 < self.semantic_threshold < 1.0:
            raise ValueError("SEMANTIC_THRESHOLD must be between 0 and 1")

    @property
    def generation_enabled(self):
        return bool(self.llm_base_url and self.llm_model)
