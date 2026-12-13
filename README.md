# RAG App (Streamlit)

Upload documents → chunk + embed → persistent vector DB → ask questions with cited sources.

Managed with [uv](https://docs.astral.sh/uv/): dependencies live in
[pyproject.toml](pyproject.toml), the virtual environment is `.venv/`, and
configuration lives in `.env` (see [.env.example](.env.example)).

## Quick start

```powershell
uv sync --extra dev          # create .venv and install everything from pyproject.toml
Copy-Item .env.example .env  # configure the model, key, and application defaults
uv run streamlit run app.py  # or: uv run ragapp
```

Then open the URL Streamlit prints (usually http://localhost:8501), upload files, click
**Process & index**, and ask questions in the chat box.

Indexing the same filename again replaces its existing chunks; a different filename
is added as a new document. After indexing, the app refreshes automatically so the
chat is ready without an extra click.

Embeddings use local TF-IDF. For generated answers, set `OPENROUTER_API_KEY` and
choose any available OpenRouter model ID in the sidebar (or set `OPENROUTER_MODEL`
in `.env`). Without a key, select the offline extractive answer mode. Non-secret
sidebar settings are saved automatically to `data/settings.json`; the API key is
never written there.

## Supported files

PDF, DOCX, TXT, MD, CSV, JSON, HTML, and LOG.

## How it works

| Stage | Implementation |
|---|---|
| Extraction | `pypdf` (PDF, per-page), `python-docx` (paragraphs + tables), plain-text decode for the rest — `src/ragapp/ingestion.py` |
| Chunking | Seven selectable strategies: fixed-size, recursive, structure-aware, sentence/paragraph, local semantic, OpenRouter context-enriched, and sliding-window |
| Embeddings | Local TF-IDF (sublinear + `min_df`) — `src/ragapp/embeddings.py` |
| Vector DB | NumPy cosine-similarity store persisted to `data/vector_store/`; survives restarts, per-document delete + full clear in the sidebar — `src/ragapp/vector_store.py` |
| Retrieval | Relevance threshold + MMR selection, with results and source citations ordered by descending relevance — `src/ragapp/retrieval.py` |
| Answering | Any selected OpenRouter model; optional offline extractive mode; sources shown with relevance scores — `src/ragapp/answering.py` |

### Why unrelated questions used to return the same chunks

The old search always returned the top-k chunks by cosine score, with no
relevance floor. For a query that matched nothing, it still returned the
"least irrelevant" passages — and with few chunks indexed, top-5 was the
whole corpus every time. Retrieval now drops chunks below
`RELEVANCE_THRESHOLD` (default 0.08) and MMR-diversifies the survivors, so
irrelevant questions correctly answer "nothing found".

## Configuration

Environment settings in `.env` (loaded by `src/ragapp/config.py`) provide the
initial defaults. Saved sidebar preferences in `data/settings.json` are loaded
on startup and override those defaults; delete that file to reset preferences.
The OpenRouter API key is read from `.env` or the current browser session and
is excluded from the preferences file. The editable preferences include the
OpenRouter model, answering mode, chunking method, chunk size/overlap, top-k,
relevance threshold, and MMR λ. The sentence/paragraph method is the default. Semantic
chunking uses local TF-IDF sentence similarity. Context-enriched chunking sends
document text to OpenRouter using the selected model and reports an error if
the request fails. Structure-based
chunking preserves PDF pages and recognizes DOCX/HTML/Markdown headings.
Sliding-window chunking overlaps sentence-aligned windows during indexing.
Changing the method affects new indexing only; clear and re-index documents to
rebuild existing chunks. `CHUNKING_STRATEGY` accepts `fixed`, `recursive`,
`structure`, `sentence_paragraph`, `semantic`, `context_enriched`, or
`sliding_window`.

## Project layout

```
app.py                  # root entry point -> ragapp.app:main
pyproject.toml          # dependencies, scripts, pytest config (uv)
.env / .env.example     # local configuration
src/ragapp/
  config.py             # Settings dataclass, .env loading
  preferences.py        # validated, non-secret settings persistence
  models.py             # Chunk, SearchHit
  ingestion.py          # extraction + chunking
  embeddings.py         # local TF-IDF embedder
  openrouter.py         # shared OpenRouter chat-completions client
  vector_store.py       # persistent NumPy vector DB
  retrieval.py          # threshold + MMR retrieval
  answering.py          # OpenRouter/extractive answering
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
