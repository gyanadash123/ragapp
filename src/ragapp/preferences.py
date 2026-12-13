"""Persistence for non-secret, user-adjustable application preferences."""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any

from ragapp.config import (
    MAX_CHUNK_OVERLAP,
    MAX_CHUNK_SIZE,
    MAX_RELEVANCE_THRESHOLD,
    MAX_TOP_K,
    MIN_CHUNK_SIZE,
    Settings,
)

_SCHEMA_VERSION = 1
_PREFERENCE_FIELDS = (
    "llm_provider",
    "openrouter_model",
    "chunking_strategy",
    "chunk_size",
    "chunk_overlap",
    "top_k",
    "relevance_threshold",
    "mmr_lambda",
)
_VALID_PROVIDERS = {"openrouter", "extractive"}
_VALID_CHUNKING_STRATEGIES = {
    "fixed",
    "recursive",
    "structure",
    "sentence_paragraph",
    "semantic",
    "context_enriched",
    "sliding_window",
}


class PreferencesFileError(RuntimeError):
    """Raised when persisted preferences cannot be read or written."""


def load_preferences(settings: Settings) -> Settings:
    path = settings.user_settings_file
    if not path.exists():
        return settings

    try:
        payload: Any = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PreferencesFileError(f"Could not read settings file {path}: {exc}") from exc

    if not isinstance(payload, dict) or payload.get("schema_version") != _SCHEMA_VERSION:
        raise PreferencesFileError(
            f"Settings file {path} has an unsupported or invalid format."
        )
    values = payload.get("preferences")
    if not isinstance(values, dict):
        raise PreferencesFileError(f"Settings file {path} has no preferences object.")

    updates = {name: values[name] for name in _PREFERENCE_FIELDS if name in values}
    _validate_preferences(updates, path)
    return replace(settings, **updates)


def save_preferences(settings: Settings) -> None:
    path = settings.user_settings_file
    payload = {
        "schema_version": _SCHEMA_VERSION,
        "preferences": {
            name: getattr(settings, name)
            for name in _PREFERENCE_FIELDS
        },
    }

    temporary_path: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            json.dump(payload, temporary_file, indent=2)
            temporary_file.write("\n")
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_path, path)
    except OSError as exc:
        raise PreferencesFileError(f"Could not save settings file {path}: {exc}") from exc
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _validate_preferences(values: dict[str, Any], path: Path) -> None:
    string_fields = {"llm_provider", "openrouter_model", "chunking_strategy"}
    integer_fields = {"chunk_size", "chunk_overlap", "top_k"}
    numeric_fields = {"relevance_threshold", "mmr_lambda"}

    for name in string_fields & values.keys():
        if not isinstance(values[name], str):
            raise PreferencesFileError(
                f"Invalid {name!r} in settings file {path}; expected text."
            )
    for name in integer_fields & values.keys():
        if type(values[name]) is not int:
            raise PreferencesFileError(
                f"Invalid {name!r} in settings file {path}; expected an integer."
            )
    for name in numeric_fields & values.keys():
        value = values[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise PreferencesFileError(
                f"Invalid {name!r} in settings file {path}; expected a number."
            )

    if values.get("llm_provider", "openrouter") not in _VALID_PROVIDERS:
        raise PreferencesFileError(
            f"Invalid answer provider in settings file {path}."
        )
    if values.get("chunking_strategy", "sentence_paragraph") not in _VALID_CHUNKING_STRATEGIES:
        raise PreferencesFileError(
            f"Invalid chunking strategy in settings file {path}."
        )
    chunk_size = values.get("chunk_size")
    if chunk_size is not None and not MIN_CHUNK_SIZE <= chunk_size <= MAX_CHUNK_SIZE:
        raise PreferencesFileError(f"Invalid chunk size in settings file {path}.")
    overlap = values.get("chunk_overlap")
    if overlap is not None and (
        overlap < 0
        or (chunk_size is not None and overlap > min(MAX_CHUNK_OVERLAP, chunk_size - 1))
    ):
        raise PreferencesFileError(f"Invalid chunk overlap in settings file {path}.")
    top_k = values.get("top_k")
    if top_k is not None and not 1 <= top_k <= MAX_TOP_K:
        raise PreferencesFileError(f"Invalid top-k value in settings file {path}.")
    threshold = values.get("relevance_threshold")
    if threshold is not None and not 0 <= threshold <= MAX_RELEVANCE_THRESHOLD:
        raise PreferencesFileError(f"Invalid relevance threshold in settings file {path}.")
    mmr_lambda = values.get("mmr_lambda")
    if mmr_lambda is not None and not 0 <= mmr_lambda <= 1:
        raise PreferencesFileError(f"Invalid MMR value in settings file {path}.")
    for name in numeric_fields & values.keys():
        if not math.isfinite(values[name]):
            raise PreferencesFileError(
                f"Invalid {name!r} in settings file {path}; expected a finite number."
            )
