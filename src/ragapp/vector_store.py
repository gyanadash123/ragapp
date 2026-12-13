"""Persistent NumPy-backed vector store (cosine similarity)."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import numpy as np

from ragapp.embeddings import make_embedder
from ragapp.models import Chunk


class VectorStore:
    def __init__(
        self,
        store_dir: Path | str,
        embedding_mode: str,
    ):
        self.store_dir = Path(store_dir)
        self.embedding_mode = embedding_mode
        self.embedder = make_embedder(embedding_mode)
        self.chunks: list[Chunk] = []
        self.embeddings: Optional[np.ndarray] = None  # L2-normalized rows
        self.load()

    # -- mutation ----------------------------------------------------------- #
    def add_chunks(self, new_chunks: list[Chunk]) -> int:
        if not new_chunks:
            return 0
        base = len(self.chunks)
        for i, c in enumerate(new_chunks):
            c.id = f"{c.source}#{base + i}"
            c.chunk_index = base + i
        self.chunks.extend(new_chunks)
        self._reembed()
        self.save()
        return len(new_chunks)

    def replace_source(self, source: str, new_chunks: list[Chunk]) -> int:
        """Replace one document's chunks while preserving every other source."""
        if not new_chunks:
            return 0
        if any(chunk.source != source for chunk in new_chunks):
            raise ValueError("All replacement chunks must belong to the requested source.")

        retained = [chunk for chunk in self.chunks if chunk.source != source]
        candidate_chunks = retained + list(new_chunks)
        for index, chunk in enumerate(candidate_chunks):
            chunk.id = f"{chunk.source}#{index}"
            chunk.chunk_index = index

        candidate_embedder = make_embedder(self.embedding_mode)
        candidate_embeddings = candidate_embedder.fit(
            [chunk.text for chunk in candidate_chunks]
        )

        self.chunks = candidate_chunks
        self.embeddings = candidate_embeddings
        self.embedder = candidate_embedder
        self.save()
        return len(new_chunks)

    def delete_source(self, source: str) -> int:
        before = len(self.chunks)
        self.chunks = [c for c in self.chunks if c.source != source]
        self._reembed()
        self.save()
        return before - len(self.chunks)

    def clear(self) -> None:
        self.chunks, self.embeddings = [], None
        self.save()

    def _reembed(self) -> None:
        if not self.chunks:
            self.embeddings = None
            return
        self.embeddings = self.embedder.fit([c.text for c in self.chunks])

    # -- search ------------------------------------------------------------- #
    def search_raw(self, query: str, top_k: int = 20) -> list[tuple[int, float]]:
        """Return [(chunk_index, cosine_score), ...] sorted desc, unfiltered."""
        if not self.chunks or self.embeddings is None:
            return []
        q = self.embedder.transform([query])[0]
        scores = self.embeddings @ q
        idx = np.argsort(-scores)[:top_k]
        return [(int(i), float(scores[i])) for i in idx]

    # -- stats / persistence -------------------------------------------------- #
    def stats(self) -> dict:
        per_source: dict[str, int] = {}
        for c in self.chunks:
            per_source[c.source] = per_source.get(c.source, 0) + 1
        return {
            "total_chunks": len(self.chunks),
            "embedding_mode": self.embedding_mode,
            "dimension": int(self.embeddings.shape[1]) if self.embeddings is not None else 0,
            "documents": per_source,
        }

    def save(self) -> None:
        self.store_dir.mkdir(parents=True, exist_ok=True)
        meta = {"embedding_mode": self.embedding_mode, "chunks": [asdict(c) for c in self.chunks]}
        (self.store_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        emb = self.store_dir / "embeddings.npy"
        if self.embeddings is not None:
            np.save(emb, self.embeddings)
        elif emb.exists():
            emb.unlink()
        vec = self.store_dir / "vectorizer.pkl"
        if self.embedding_mode == "tfidf" and self.chunks:
            self.embedder.save(vec)
        elif vec.exists():
            vec.unlink()

    def load(self) -> None:
        meta_path = self.store_dir / "meta.json"
        if not meta_path.exists():
            return
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        stored_embedding_mode = meta.get("embedding_mode", "tfidf")
        self.embedding_mode = "tfidf"
        self.chunks = [Chunk(**c) for c in meta.get("chunks", [])]
        if self.chunks and stored_embedding_mode != "tfidf":
            self.embeddings = self.embedder.fit([chunk.text for chunk in self.chunks])
            self.save()
            return
        emb_path = self.store_dir / "embeddings.npy"
        if self.chunks and emb_path.exists():
            vec_path = self.store_dir / "vectorizer.pkl"
            if self.embedding_mode == "tfidf" and vec_path.exists():
                self.embedder.load(vec_path)
                self.embeddings = np.load(emb_path)
            else:
                self.embeddings = self.embedder.fit([chunk.text for chunk in self.chunks])
                self.save()
