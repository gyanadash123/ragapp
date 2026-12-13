# RAG App (Streamlit)

Upload documents → chunk + embed → persistent vector DB → ask questions with cited sources.

Managed with [uv](https://docs.astral.sh/uv/): dependencies live in
[pyproject.toml](pyproject.toml), the virtual environment is `.venv/`, and
configuration lives in `.env` (see [.env.example](.env.example)).

## Quick start

```powershell
uv sync --extra dev          # create .venv and install everything from pyproject.toml
Copy-Item .env.example .env  # optional: edit keys/models/thresholds
uv run streamlit run app.py  # or: uv run ragapp
```

Then open the URL Streamlit prints (usually http://localhost:8501), upload files, click
**Process & index**, and ask questions in the chat box.

No API key is required: by default it uses offline TF-IDF embeddings and extractive
answers (most relevant passages). For generated answers, run [Ollama](https://ollama.com)
locally (`ollama pull llama3.2`) or set `OPENAI_API_KEY` in `.env`.

## Supported files

PDF, DOCX, TXT, MD, CSV, JSON, HTML, LOG — plus pasting raw text in the UI.

## How it works

| Stage | Implementation |
|---|---|
| Extraction | `pypdf` (PDF, per-page), `python-docx` (paragraphs + tables), plain-text decode for the rest — `src/ragapp/ingestion.py` |
| Chunking | Paragraph/sentence-aware splitter with configurable size/overlap |
| Embeddings | TF-IDF (offline default, sublinear + `min_df`) or OpenAI `text-embedding-3-small` — `src/ragapp/embeddings.py` |
| Vector DB | NumPy cosine-similarity store persisted to `data/vector_store/`; survives restarts, per-document delete + full clear in the sidebar — `src/ragapp/vector_store.py` |
| Retrieval | Relevance threshold + MMR re-ranking (diversity) — `src/ragapp/retrieval.py` |
| Answering | Ollama (local) → OpenAI (`gpt-4o-mini`) → extractive fallback; sources shown with relevance scores — `src/ragapp/answering.py` |

### Why unrelated questions used to return the same chunks

The old search always returned the top-k chunks by cosine score, with no
relevance floor. For a query that matched nothing, it still returned the
"least irrelevant" passages — and with few chunks indexed, top-5 was the
whole corpus every time. Retrieval now drops chunks below
`RELEVANCE_THRESHOLD` (default 0.08) and MMR-diversifies the survivors, so
irrelevant questions correctly answer "nothing found".

## Configuration

All settings are in `.env` (loaded by `src/ragapp/config.py`) and can be
overridden per-session in the Streamlit sidebar: embedding mode, OpenAI key,
LLM provider/model, chunk size/overlap, top-k, relevance threshold, MMR λ.

## Project layout

```
app.py                  # root entry point -> ragapp.app:main
pyproject.toml          # dependencies, scripts, pytest config (uv)
.env / .env.example     # local configuration
src/ragapp/
  config.py             # Settings dataclass, .env loading
  models.py             # Chunk, SearchHit
  ingestion.py          # extraction + chunking
  embeddings.py         # TF-IDF / OpenAI embedders
  vector_store.py       # persistent NumPy vector DB
  retrieval.py          # threshold + MMR retrieval
  answering.py          # Ollama/OpenAI/extractive answering
  app.py                # Streamlit UI
tests/test_rag.py       # pytest suite (incl. retrieval regression tests)
data/vector_store/      # created on first indexing; safe to delete to reset
```

## Tests

```powershell
uv run pytest -q
```

## Extending

Swap the NumPy store for Chroma/FAISS or TF-IDF for `sentence-transformers` by
replacing the embedder/store classes — the UI and answering layer only depend
on `add_chunks`, `search_raw`, `delete_source`, `clear`, `stats`.
