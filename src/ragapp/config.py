"""Central configuration, loaded from environment / .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


def _get_bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # Embeddings
    embedding_mode: str = "tfidf"  # tfidf | openai
    openai_api_key: str | None = None
    openai_embedding_model: str = "text-embedding-3-small"
    openai_chat_model: str = "gpt-4o-mini"

    # Answering LLM
    llm_provider: str = "auto"  # auto | ollama | openai | extractive
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"

    # Retrieval
    relevance_threshold: float = 0.08
    top_k: int = 5
    mmr_lambda: float = 0.7

    # Chunking
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # Storage
    vector_store_dir: Path = PROJECT_ROOT / "data" / "vector_store"

    @classmethod
    def from_env(cls) -> "Settings":
        store_dir = Path(os.getenv("VECTOR_STORE_DIR", "data/vector_store"))
        if not store_dir.is_absolute():
            store_dir = PROJECT_ROOT / store_dir
        return cls(
            embedding_mode=os.getenv("EMBEDDING_MODE", "tfidf").strip().lower(),
            openai_api_key=os.getenv("OPENAI_API_KEY") or None,
            openai_embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
            openai_chat_model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
            llm_provider=os.getenv("LLM_PROVIDER", "auto").strip().lower(),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
            ollama_model=os.getenv("OLLAMA_MODEL", "llama3.2"),
            relevance_threshold=float(os.getenv("RELEVANCE_THRESHOLD", "0.08")),
            top_k=int(os.getenv("TOP_K", "5")),
            mmr_lambda=float(os.getenv("MMR_LAMBDA", "0.7")),
            chunk_size=int(os.getenv("CHUNK_SIZE", "1000")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "200")),
            vector_store_dir=store_dir,
        )


def get_settings() -> Settings:
    return Settings.from_env()
