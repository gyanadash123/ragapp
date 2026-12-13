"""Tests for ingestion, vector store persistence, and retrieval relevance."""

from pathlib import Path

import pytest

from ragapp.config import Settings
from ragapp.ingestion import chunk_document, chunk_text
from ragapp.retrieval import retrieve
from ragapp.vector_store import VectorStore

EIFFEL = (
    "The Eiffel Tower is a wrought-iron lattice tower in Paris, France. "
    "It was designed by Gustave Eiffel and completed in 1889 for the World's Fair. "
    "The tower is 330 metres tall and was the tallest man-made structure in the world for 41 years."
)
PHOTOSYNTHESIS = (
    "Photosynthesis is the process by which green plants convert sunlight, water and "
    "carbon dioxide into oxygen and glucose. It takes place primarily in the leaves, "
    "inside chloroplasts."
)
COOKING = (
    "To bake sourdough bread, mix flour and water, add the starter, and let the dough "
    "rise for four hours before shaping and baking in a hot oven."
)


@pytest.fixture()
def store(tmp_path: Path) -> VectorStore:
    s = VectorStore(store_dir=tmp_path / "vs")
    s.add_chunks(chunk_document(EIFFEL.encode(), "eiffel.txt", chunk_size=300, overlap=50))
    s.add_chunks(chunk_document(PHOTOSYNTHESIS.encode(), "plants.txt", chunk_size=300, overlap=50))
    s.add_chunks(chunk_document(COOKING.encode(), "cooking.txt", chunk_size=300, overlap=50))
    return s


def test_chunk_text_short_and_long():
    assert chunk_text("hello world", chunk_size=1000) == ["hello world"]
    long_text = " ".join(f"Sentence number {i} is here." for i in range(100))
    chunks = chunk_text(long_text, chunk_size=200, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 400 for c in chunks)


def test_persistence_roundtrip(store: VectorStore, tmp_path: Path):
    reloaded = VectorStore(store_dir=tmp_path / "vs")
    assert reloaded.stats()["total_chunks"] == store.stats()["total_chunks"] > 0
    assert set(reloaded.stats()["documents"]) == {"eiffel.txt", "plants.txt", "cooking.txt"}


def test_relevant_query_ranks_correct_doc_first(store: VectorStore):
    hits = retrieve(store, "How tall is the Eiffel Tower?", top_k=2, relevance_threshold=0.08)
    assert hits, "expected at least one hit"
    assert "Eiffel" in hits[0].chunk.text


def test_irrelevant_query_returns_nothing(store: VectorStore):
    """Regression test: unrelated queries must NOT return the same chunks."""
    hits = retrieve(
        store,
        "What is the stock price of quantum entanglement widgets?",
        top_k=5,
        relevance_threshold=0.08,
    )
    assert hits == []


def test_different_queries_return_different_results(store: VectorStore):
    a = retrieve(store, "How tall is the Eiffel Tower?", top_k=3, relevance_threshold=0.05)
    b = retrieve(store, "How do plants make food from sunlight?", top_k=3, relevance_threshold=0.05)
    assert a and b
    assert a[0].chunk.source != b[0].chunk.source


def test_delete_and_clear(store: VectorStore):
    n = store.stats()["documents"]["eiffel.txt"]
    assert store.delete_source("eiffel.txt") == n
    assert "eiffel.txt" not in store.stats()["documents"]
    store.clear()
    assert store.stats()["total_chunks"] == 0


def test_settings_from_env_defaults():
    s = Settings.from_env()
    assert s.embedding_mode in {"tfidf", "openai"}
    assert 0.0 <= s.relevance_threshold <= 1.0
    assert s.top_k >= 1
