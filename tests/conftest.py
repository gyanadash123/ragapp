import pytest


@pytest.fixture(autouse=True)
def application_environment(monkeypatch, tmp_path):
    settings = {
        "EMBEDDING_MODE": "tfidf",
        "LLM_PROVIDER": "openrouter",
        "OPENROUTER_API_KEY": "",
        "OPENROUTER_BASE_URL": "https://openrouter.ai/api/v1",
        "OPENROUTER_MODEL": "provider/test-default",
        "RELEVANCE_THRESHOLD": "0.08",
        "TOP_K": "5",
        "MMR_LAMBDA": "0.7",
        "CHUNKING_STRATEGY": "sentence_paragraph",
        "CHUNK_SIZE": "1000",
        "CHUNK_OVERLAP": "200",
        "VECTOR_STORE_DIR": str(tmp_path / "vector_store"),
        "USER_SETTINGS_FILE": str(tmp_path / "settings.json"),
    }
    for name, value in settings.items():
        monkeypatch.setenv(name, value)
