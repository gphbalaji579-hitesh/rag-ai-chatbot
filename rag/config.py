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

    @classmethod
    def from_env(cls):
        return cls(
            database=Path(os.getenv("RAG_DATABASE", str(ROOT / "data" / "knowledge.db"))),
            llm_base_url=os.getenv("LLM_BASE_URL", "").strip().rstrip("/"),
            llm_model=os.getenv("LLM_MODEL", "").strip(),
            llm_api_key=os.getenv("LLM_API_KEY", "").strip(),
            embedding_model=os.getenv("EMBEDDING_MODEL", "").strip(),
        )

    @property
    def generation_enabled(self):
        return bool(self.llm_base_url and self.llm_model)
