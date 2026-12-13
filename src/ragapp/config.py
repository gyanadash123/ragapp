"""Central configuration, loaded from environment / .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

MIN_CHUNK_SIZE = 300
MAX_CHUNK_SIZE = 3000
MAX_CHUNK_OVERLAP = 500
MAX_TOP_K = 10
MAX_RELEVANCE_THRESHOLD = 0.5


class SettingsConfigurationError(ValueError):
    """Raised when required environment configuration is missing or invalid."""


@dataclass(frozen=True)
class Settings:
    # Embeddings
    embedding_mode: str

    # Answering LLM
    llm_provider: str
    openrouter_api_key: str | None
    openrouter_base_url: str
    openrouter_model: str

    # Retrieval
    relevance_threshold: float
    top_k: int
    mmr_lambda: float

    # Chunking
    chunking_strategy: str
    chunk_size: int
    chunk_overlap: int

    # Storage
    vector_store_dir: Path
    user_settings_file: Path

    @classmethod
    def from_env(cls) -> "Settings":
        embedding_mode = _required_env("EMBEDDING_MODE").lower()
        if embedding_mode != "tfidf":
            raise SettingsConfigurationError("EMBEDDING_MODE must be 'tfidf'.")

        provider = _required_env("LLM_PROVIDER").lower()
        if provider not in {"openrouter", "extractive"}:
            raise SettingsConfigurationError(
                "LLM_PROVIDER must be 'openrouter' or 'extractive'."
            )

        chunking_strategy = _required_env("CHUNKING_STRATEGY").lower()
        if chunking_strategy in {"sentence", "paragraph"}:
            chunking_strategy = "sentence_paragraph"
        if chunking_strategy not in {
            "fixed",
            "recursive",
            "structure",
            "sentence_paragraph",
            "semantic",
            "context_enriched",
            "sliding_window",
        }:
            raise SettingsConfigurationError(
                f"Unsupported CHUNKING_STRATEGY: {chunking_strategy}"
            )

        base_url = _required_env("OPENROUTER_BASE_URL").rstrip("/")
        if urlsplit(base_url).scheme != "https" or not urlsplit(base_url).netloc:
            raise SettingsConfigurationError(
                "OPENROUTER_BASE_URL must be an absolute HTTPS URL."
            )
        relevance_threshold = _required_float("RELEVANCE_THRESHOLD")
        top_k = _required_int("TOP_K")
        mmr_lambda = _required_float("MMR_LAMBDA")
        chunk_size = _required_int("CHUNK_SIZE")
        chunk_overlap = _required_int("CHUNK_OVERLAP")
        if not 0 <= relevance_threshold <= MAX_RELEVANCE_THRESHOLD:
            raise SettingsConfigurationError(
                f"RELEVANCE_THRESHOLD must be between 0 and {MAX_RELEVANCE_THRESHOLD}."
            )
        if not 1 <= top_k <= MAX_TOP_K:
            raise SettingsConfigurationError(f"TOP_K must be between 1 and {MAX_TOP_K}.")
        if not 0 <= mmr_lambda <= 1:
            raise SettingsConfigurationError("MMR_LAMBDA must be between 0 and 1.")
        if not MIN_CHUNK_SIZE <= chunk_size <= MAX_CHUNK_SIZE:
            raise SettingsConfigurationError(
                f"CHUNK_SIZE must be between {MIN_CHUNK_SIZE} and {MAX_CHUNK_SIZE}."
            )
        if not 0 <= chunk_overlap <= min(MAX_CHUNK_OVERLAP, chunk_size - 1):
            raise SettingsConfigurationError(
                "CHUNK_OVERLAP is outside the supported range for CHUNK_SIZE."
            )

        store_dir = Path(_required_env("VECTOR_STORE_DIR"))
        if not store_dir.is_absolute():
            store_dir = PROJECT_ROOT / store_dir
        user_settings_file = Path(_required_env("USER_SETTINGS_FILE"))
        if not user_settings_file.is_absolute():
            user_settings_file = PROJECT_ROOT / user_settings_file

        return cls(
            embedding_mode=embedding_mode,
            llm_provider=provider,
            openrouter_api_key=os.getenv("OPENROUTER_API_KEY") or None,
            openrouter_base_url=base_url,
            openrouter_model=_required_env("OPENROUTER_MODEL"),
            relevance_threshold=relevance_threshold,
            top_k=top_k,
            mmr_lambda=mmr_lambda,
            chunking_strategy=chunking_strategy,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            vector_store_dir=store_dir,
            user_settings_file=user_settings_file,
        )


def get_settings() -> Settings:
    return Settings.from_env()


def _required_env(name: str) -> str:
    value = os.getenv(name)
    if value is None or not value.strip():
        raise SettingsConfigurationError(
            f"{name} must be set in the environment or .env file."
        )
    return value.strip()


def _required_int(name: str) -> int:
    value = _required_env(name)
    try:
        return int(value)
    except ValueError as exc:
        raise SettingsConfigurationError(f"{name} must be an integer.") from exc


def _required_float(name: str) -> float:
    value = _required_env(name)
    try:
        return float(value)
    except ValueError as exc:
        raise SettingsConfigurationError(f"{name} must be a number.") from exc
