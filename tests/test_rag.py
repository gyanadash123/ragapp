"""Tests for ingestion, vector store persistence, and retrieval relevance."""

from io import BytesIO
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from docx import Document

from ragapp.config import Settings, SettingsConfigurationError
from ragapp.ingestion import chunk_document, chunk_text
from ragapp.openrouter import OpenRouterError, chat_completion
from ragapp.retrieval import retrieve
from ragapp.vector_store import VectorStore
from ragapp.answering import SYSTEM_PROMPT, answer_question, build_prompt, extractive_answer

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
    s = VectorStore(store_dir=tmp_path / "vs", embedding_mode="tfidf")
    s.add_chunks(make_chunks(EIFFEL.encode(), "eiffel.txt", chunk_size=300, overlap=50))
    s.add_chunks(make_chunks(PHOTOSYNTHESIS.encode(), "plants.txt", chunk_size=300, overlap=50))
    s.add_chunks(make_chunks(COOKING.encode(), "cooking.txt", chunk_size=300, overlap=50))
    return s


def make_chunks(file_bytes: bytes, filename: str, **overrides):
    settings = Settings.from_env()
    options = {
        "chunk_size": settings.chunk_size,
        "overlap": settings.chunk_overlap,
        "strategy": settings.chunking_strategy,
        "openrouter_api_key": settings.openrouter_api_key,
        "openrouter_model": settings.openrouter_model,
        "openrouter_base_url": settings.openrouter_base_url,
    }
    options.update(overrides)
    return chunk_document(file_bytes, filename, **options)


def test_chunk_text_short_and_long():
    assert chunk_text(
        "hello world", chunk_size=1000, overlap=0, strategy="sentence_paragraph"
    ) == ["hello world"]
    long_text = " ".join(f"Sentence number {i} is here." for i in range(100))
    chunks = chunk_text(
        long_text, chunk_size=200, overlap=50, strategy="sentence_paragraph"
    )
    assert len(chunks) > 1
    assert all(len(c) <= 400 for c in chunks)


def test_fixed_chunking_uses_character_windows():
    assert chunk_text("abcdefghij", chunk_size=4, overlap=1, strategy="fixed") == [
        "abcd", "defg", "ghij",
    ]


def test_recursive_chunking_prefers_document_boundaries():
    text = "First paragraph has several words.\n\nSecond paragraph has more words."
    chunks = chunk_text(text, chunk_size=24, overlap=3, strategy="recursive")
    assert len(chunks) > 1
    assert all(len(chunk) <= 24 for chunk in chunks)
    assert "First paragraph" in " ".join(chunks)
    assert "Second paragraph" in " ".join(chunks)


def test_recursive_chunking_handles_maximum_overlap():
    chunks = chunk_text("abcdef", chunk_size=3, overlap=2, strategy="recursive")
    assert chunks
    assert all(len(chunk) <= 3 for chunk in chunks)


def test_paragraph_chunking_keeps_paragraph_boundaries():
    text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph."
    chunks = chunk_text(text, chunk_size=40, overlap=0, strategy="paragraph")
    assert chunks == ["First paragraph.\n\nSecond paragraph.", "Third paragraph."]


def test_chunk_document_passes_selected_strategy():
    text = b"First paragraph.\n\nSecond paragraph.\n\nThird paragraph."
    chunks = make_chunks(
        text, "paragraphs.txt", chunk_size=40, overlap=0, strategy="paragraph"
    )
    assert [chunk.text for chunk in chunks] == [
        "First paragraph.\n\nSecond paragraph.", "Third paragraph.",
    ]


def test_structure_chunking_keeps_headings_with_content():
    text = "# Fruit\n\nApples grow on trees.\n\n# Space\n\nSatellites orbit Earth."
    chunks = chunk_text(text, chunk_size=50, overlap=0, strategy="structure")
    assert any("# Fruit" in chunk and "Apples" in chunk for chunk in chunks)
    assert any("# Space" in chunk and "Satellites" in chunk for chunk in chunks)


def test_structure_chunking_extracts_html_headings():
    chunks = make_chunks(
        b"<h1>Plan</h1><p>First item.</p>",
        "plan.html",
        chunk_size=50,
        overlap=0,
        strategy="structure",
    )
    assert len(chunks) == 1
    assert "# Plan" in chunks[0].text
    assert "First item." in chunks[0].text


def test_structure_chunking_extracts_docx_heading_styles():
    document = Document()
    document.add_heading("Section One", level=1)
    document.add_paragraph("The first section contains this text.")
    buffer = BytesIO()
    document.save(buffer)
    chunks = make_chunks(
        buffer.getvalue(),
        "sections.docx",
        chunk_size=100,
        overlap=0,
        strategy="structure",
    )
    assert len(chunks) == 1
    assert "# Section One" in chunks[0].text
    assert "first section" in chunks[0].text


def test_semantic_chunking_uses_local_sentence_similarity():
    text = (
        "Apples grow on fruit trees. Pears and apples are sweet fruit. "
        "Satellites orbit Earth around planets. Satellites orbit planets in space."
    )
    chunks = chunk_text(text, chunk_size=100, overlap=0, strategy="semantic")
    assert len(chunks) == 2
    assert "Apples" in chunks[0] and "Satellites" not in chunks[0]
    assert "Satellites" in chunks[1]


def test_sliding_window_overlaps_sentence_windows():
    text = "Alpha beta gamma. Delta epsilon zeta. Eta theta iota."
    chunks = chunk_text(text, chunk_size=30, overlap=8, strategy="sliding_window")
    assert len(chunks) > 1
    assert all(len(chunk) <= 30 for chunk in chunks)
    assert chunks[0][-8:] in chunks[1]


def test_context_enrichment_uses_openrouter_model(monkeypatch):
    calls = []

    def fake_chat_completion(messages, api_key, model, base_url):
        calls.append((messages, api_key, model, base_url))
        return "This chunk describes a test document."

    monkeypatch.setattr("ragapp.ingestion.chat_completion", fake_chat_completion)
    chunks = make_chunks(
        b"A short document chunk.",
        "test.txt",
        strategy="context_enriched",
        openrouter_api_key="test-key",
        openrouter_model="provider/custom-model:free",
        openrouter_base_url="https://router.example/api/v1",
    )
    assert calls[0][1:] == (
        "test-key",
        "provider/custom-model:free",
        "https://router.example/api/v1",
    )
    assert "A short document chunk." in calls[0][0][1]["content"]
    assert chunks[0].text.startswith("Context: This chunk describes")
    assert "A short document chunk." in chunks[0].text


def test_context_enrichment_requires_openrouter_key():
    with pytest.raises(RuntimeError, match="Set OPENROUTER_API_KEY"):
        make_chunks(
            b"Do not send this externally.",
            "private.txt",
            strategy="context_enriched",
        )


def test_chunking_rejects_invalid_strategy_and_overlap():
    with pytest.raises(ValueError, match="Unknown chunking strategy"):
        chunk_text("text", chunk_size=100, overlap=0, strategy="unknown")
    with pytest.raises(ValueError, match="overlap"):
        chunk_text("text", chunk_size=10, overlap=10, strategy="fixed")
    with pytest.raises(ValueError, match="requires chunk_document and OpenRouter"):
        chunk_text("text", chunk_size=100, overlap=0, strategy="context_enriched")


def test_persistence_roundtrip(store: VectorStore, tmp_path: Path):
    reloaded = VectorStore(store_dir=tmp_path / "vs", embedding_mode="tfidf")
    assert reloaded.stats()["total_chunks"] == store.stats()["total_chunks"] > 0
    assert set(reloaded.stats()["documents"]) == {"eiffel.txt", "plants.txt", "cooking.txt"}


def test_legacy_openai_vector_store_is_rebuilt_with_tfidf(tmp_path: Path):
    store_dir = tmp_path / "legacy"
    store_dir.mkdir()
    (store_dir / "meta.json").write_text(
        json.dumps(
            {
                "embedding_mode": "openai",
                "chunks": [
                    {
                        "id": "legacy.txt#0",
                        "text": "Legacy document text for TF-IDF migration.",
                        "source": "legacy.txt",
                        "page": None,
                        "chunk_index": 0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    np.save(store_dir / "embeddings.npy", np.ones((1, 3), dtype=np.float32))

    migrated = VectorStore(store_dir=store_dir, embedding_mode="tfidf")

    assert migrated.embedding_mode == "tfidf"
    assert migrated.embeddings is not None
    assert migrated.embeddings.shape[1] != 3
    assert json.loads((store_dir / "meta.json").read_text(encoding="utf-8"))[
        "embedding_mode"
    ] == "tfidf"


def test_replace_source_overwrites_only_matching_document(store: VectorStore):
    original_total = store.stats()["total_chunks"]
    original_eiffel_count = store.stats()["documents"]["eiffel.txt"]
    replacement = make_chunks(
        b"The Eiffel Tower has a new indexed description.",
        "eiffel.txt",
        chunk_size=300,
        overlap=0,
    )

    assert store.replace_source("eiffel.txt", replacement) == 1
    stats = store.stats()
    assert stats["total_chunks"] == original_total - original_eiffel_count + 1
    assert stats["documents"]["eiffel.txt"] == 1
    assert stats["documents"]["plants.txt"] > 0
    assert [chunk.text for chunk in store.chunks if chunk.source == "eiffel.txt"] == [
        "The Eiffel Tower has a new indexed description."
    ]

    store.replace_source("eiffel.txt", replacement)
    assert store.stats()["total_chunks"] == original_total - original_eiffel_count + 1
    reloaded = VectorStore(store_dir=store.store_dir, embedding_mode="tfidf")
    assert reloaded.stats()["total_chunks"] == store.stats()["total_chunks"]
    assert [chunk.text for chunk in reloaded.chunks if chunk.source == "eiffel.txt"] == [
        "The Eiffel Tower has a new indexed description."
    ]


def test_empty_source_replacement_preserves_existing_document(store: VectorStore):
    before = store.stats()
    assert store.replace_source("eiffel.txt", []) == 0
    assert store.stats() == before


def test_relevant_query_ranks_correct_doc_first(store: VectorStore):
    hits = retrieve(store, "How tall is the Eiffel Tower?", top_k=2, relevance_threshold=0.08)
    assert hits, "expected at least one hit"
    assert "Eiffel" in hits[0].chunk.text
    assert [hit.score for hit in hits] == sorted(
        (hit.score for hit in hits), reverse=True
    )


def test_irrelevant_query_returns_nothing(store: VectorStore):
    """Regression test: unrelated queries must NOT return the same chunks."""
    hits = retrieve(
        store,
        "What is the stock price of quantum entanglement widgets?",
        top_k=5,
        relevance_threshold=0.08,
    )
    assert hits == []


def test_missing_information_uses_polite_response(store: VectorStore):
    answer, hits, provider = answer_question(
        store,
        "What is the stock price of quantum entanglement widgets?",
        Settings.from_env(),
        provider="extractive",
    )
    assert answer.startswith("Sorry,")
    assert not hits
    assert provider == "none"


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
    assert s.embedding_mode == "tfidf"
    assert s.llm_provider in {"openrouter", "extractive"}
    assert s.chunking_strategy in {
        "fixed", "recursive", "structure", "sentence_paragraph",
        "semantic", "context_enriched", "sliding_window",
    }
    assert 0.0 <= s.relevance_threshold <= 1.0
    assert s.top_k >= 1


def test_settings_require_environment_configuration(monkeypatch):
    monkeypatch.delenv("OPENROUTER_MODEL")
    with pytest.raises(SettingsConfigurationError, match="OPENROUTER_MODEL"):
        Settings.from_env()


def test_settings_migrates_legacy_chunking_strategy(monkeypatch):
    monkeypatch.setenv("CHUNKING_STRATEGY", "sentence")
    assert Settings.from_env().chunking_strategy == "sentence_paragraph"


def test_system_prompt_requests_human_answer_and_separate_sources(store):
    hits = retrieve(store, "How tall is the Eiffel Tower?", top_k=1, relevance_threshold=0.05)
    prompt = build_prompt("How tall is the Eiffel Tower?", hits)
    assert "product specialist" in SYSTEM_PROMPT
    assert "ONLY the provided context" in SYSTEM_PROMPT
    assert "Place citations like [1] naturally before the period" in SYSTEM_PROMPT
    assert "Context:" in prompt
    assert "Question: How tall is the Eiffel Tower?" in prompt
    assert prompt.endswith("Good Answer:")
    assert "[1]" in prompt


def test_openrouter_sends_selected_model_id(monkeypatch):
    calls = []

    class FakeResponse:
        status_code = 200
        ok = True

        def json(self):
            return {"choices": [{"message": {"content": "A generated answer."}}]}

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return FakeResponse()

    monkeypatch.setattr("ragapp.openrouter.requests.post", fake_post)

    answer = chat_completion(
        [{"role": "user", "content": "Question"}],
        "test-key",
        "provider/custom-model:free",
        "https://router.example/api/v1",
    )

    assert answer == "A generated answer."
    assert calls[0][0] == "https://router.example/api/v1/chat/completions"
    assert calls[0][1]["headers"]["Authorization"] == "Bearer test-key"
    assert calls[0][1]["json"]["model"] == "provider/custom-model:free"


def test_openrouter_requires_api_key():
    with pytest.raises(OpenRouterError, match="OPENROUTER_API_KEY"):
        chat_completion(
            [{"role": "user", "content": "Question"}],
            None,
            "provider/model",
            "https://router.example/api/v1",
        )


def test_answer_question_uses_configured_openrouter_model(store, monkeypatch):
    calls = []

    def fake_chat_completion(messages, api_key, model, base_url):
        calls.append((messages, api_key, model, base_url))
        return "The Eiffel Tower is 330 metres tall [1]."

    monkeypatch.setattr("ragapp.answering.chat_completion", fake_chat_completion)
    settings = replace(
        Settings.from_env(),
        openrouter_api_key="test-key",
        openrouter_model="provider/custom-model",
        openrouter_base_url="https://router.example/api/v1",
    )

    answer, hits, provider = answer_question(
        store, "How tall is the Eiffel Tower?", settings
    )

    assert "330 metres tall" in answer
    assert hits
    assert provider == "openrouter"
    assert calls[0][1:] == (
        "test-key",
        "provider/custom-model",
        "https://router.example/api/v1",
    )


def test_answer_question_falls_back_to_offline_without_openrouter_key(store, monkeypatch):
    def unexpected_openrouter_call(*_args, **_kwargs):
        raise AssertionError("OpenRouter must not be called without an API key")

    monkeypatch.setattr("ragapp.answering.chat_completion", unexpected_openrouter_call)
    settings = replace(
        Settings.from_env(),
        llm_provider="openrouter",
        openrouter_api_key=None,
    )

    answer, hits, provider = answer_question(
        store, "How tall is the Eiffel Tower?", settings
    )

    assert hits
    assert "330 metres tall" in answer
    assert provider == "extractive"


def test_extractive_answer_does_not_duplicate_source_passages(store):
    hits = retrieve(store, "How tall is the Eiffel Tower?", top_k=1, relevance_threshold=0.05)
    answer = extractive_answer(hits, "How tall is the Eiffel Tower?")
    assert "330 metres tall" in answer
    assert "[1]" in answer
