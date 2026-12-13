"""Shared data models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class Chunk:
    id: str
    text: str
    source: str
    page: Optional[int] = None
    chunk_index: int = 0

    def citation(self) -> str:
        return f"{self.source} (page {self.page})" if self.page else self.source


@dataclass
class SearchHit:
    chunk: Chunk
    score: float  # cosine similarity to the query, 0..1
