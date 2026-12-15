# Document Assistant

A local-first Streamlit application for indexing documents and asking questions
with concise answers, inline citations, and expandable source passages.

<img width="1207" height="660" alt="image" src="https://github.com/user-attachments/assets/0c89adf8-75c4-4d78-a401-9fca1a753360" />

## Features

- Supports PDF, DOCX, TXT, MD, CSV, JSON, HTML, and LOG files.
- Offers seven chunking methods: fixed-size with overlap, recursive,
  structure/document-based, sentence/paragraph, semantic, context-enriched, and
  sliding-window.
- Uses local TF-IDF retrieval with relevance filtering and diversity selection.
- Adds or replaces indexed documents by filename and keeps the index on disk.
- Runs offline with extractive answers, or optionally uses OpenRouter for
  generated answers.

For component responsibilities, data flows, persistence, and privacy boundaries,
see the [system design](docs/system-design.md).

## Quick start

Requirements: Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

From the project root, install dependencies and create `.env` from the supplied
template:

```powershell
uv sync --extra dev
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

On macOS or Linux, use `[ -f .env ] || cp .env.example .env` instead of the
PowerShell command. These commands preserve an existing `.env`. Edit `.env` if
needed, then start the app:

```powershell
uv run streamlit run app.py
```

Open the local URL printed by Streamlit, usually <http://localhost:8501>.
The template defaults to local TF-IDF retrieval and extractive answers; no
OpenRouter key is needed to get started.

To use OpenRouter, select **OpenRouter** under **Answer generation**. The
sidebar then displays fields for the API key and model ID/name. The key can come
from `OPENROUTER_API_KEY` in `.env` or be entered in the sidebar. If the
OpenRouter option is selected without a key, answers fall back to local
extractive answering. The key is not written to the preferences file.

Upload documents and select **Process & index**. Re-uploading a document with
the same filename replaces its indexed chunks; a new filename is added as a
separate document. Ask questions in the chat and expand **Sources** to inspect
the retrieved passages.

## Supported documents and chunking

PDF text is extracted page-by-page, and page numbers are retained for
citations. Scanned PDFs without an embedded text layer are not OCR-processed.
DOCX paragraphs and table rows are extracted. Other supported formats are read
as decoded text; structure-aware chunking also recognizes supported headings.

Available methods:

1. Fixed-Size (with Overlap)
2. Recursive Chunking
3. Structure / Document-Based Chunking
4. Sentence or Paragraph Chunking
5. Semantic Chunking (uses local TF-IDF similarity)
6. LLM / Agentic or Context-Enriched Chunking (requires OpenRouter)
7. Sliding Window / Chunk Expansion

Chunking settings apply to new indexing. Clear and re-index documents to rebuild
existing chunks with different settings.

## Configuration and persistence

The complete environment template is [.env.example](.env.example). Required
application values are loaded from `.env` or process environment variables;
process environment values take precedence. The API key is optional.

| Variable | Purpose |
|---|---|
| `EMBEDDING_MODE` | Currently supports `tfidf`. |
| `LLM_PROVIDER` | Startup default: `openrouter` or local `extractive` mode. |
| `OPENROUTER_API_KEY` | Optional secret; required for OpenRouter generation and context-enriched chunking. |
| `OPENROUTER_BASE_URL` | HTTPS OpenRouter-compatible API base URL. |
| `OPENROUTER_MODEL` | Default model ID; may be changed in the sidebar. |
| `RELEVANCE_THRESHOLD` | Drops retrieved chunks below this cosine relevance score. |
| `TOP_K` | Maximum number of source chunks used for an answer. |
| `MMR_LAMBDA` | Relevance/diversity balance for retrieval selection. |
| `CHUNKING_STRATEGY` | Default chunking strategy. |
| `CHUNK_SIZE`, `CHUNK_OVERLAP` | Default chunk dimensions. |
| `VECTOR_STORE_DIR` | Persistent document index location. |
| `USER_SETTINGS_FILE` | Path to saved non-secret UI preferences. |

Sidebar choices are saved to `data/settings.json` (or the configured
`USER_SETTINGS_FILE`) and override environment defaults on subsequent loads.
The API key is excluded from that file; a key entered in the sidebar is kept
only in the current Streamlit session. Delete the preferences file to restore
the environment defaults.

The vector store persists extracted chunk text and metadata in
`data/vector_store/`; the original uploaded files are not retained by the
application. Chat messages remain in Streamlit session state. The vectorizer is
stored as a Python pickle, so only load vector-store directories you trust.

## Privacy and deployment

TF-IDF retrieval and extractive answering run locally. When OpenRouter is used
with a key, the question and retrieved passages are sent to the configured
endpoint. Context-enriched chunking also sends document chunk text and nearby
text to OpenRouter and requires a key. Choose local-only chunking and
extractive answering when document contents must remain on the machine.

The application has no authentication or per-user data isolation. Use it on a
trusted machine/network, or place it behind an authenticated gateway before
exposing it to others. Keep `.env`, `data/`, and private documents out of public
commits; check staged files before publishing.

## Feedback and contributions

Bug reports and feature ideas are welcome. Use the hosting repository's issue
or discussion tracker and include:

- Operating system and Python version.
- Steps to reproduce and the behavior you expected versus observed.
- Relevant sanitized error output.

Do not post API keys, private documents, or vector-store data. Contributions
should include focused tests for behavior changes; run `uv run pytest -q`
before submitting a pull request. See the [contribution guide](CONTRIBUTING.md)
for the development workflow and contribution license terms.

## Development

```powershell
uv sync --extra dev
uv run pytest -q
```

Main entry points:

```text
app.py                    Streamlit launcher
src/ragapp/app.py         UI and application orchestration
src/ragapp/config.py      Environment-backed configuration
src/ragapp/preferences.py Non-secret preference persistence
src/ragapp/ingestion.py   Document extraction and chunking
src/ragapp/embeddings.py  Local TF-IDF embeddings
src/ragapp/vector_store.py Persistent NumPy vector store
src/ragapp/retrieval.py   Threshold filtering and MMR selection
src/ragapp/answering.py   Context prompt and answer generation
src/ragapp/openrouter.py  OpenRouter API client
tests/                    Unit and regression tests
docs/system-design.md     Architecture and design notes
```

## License

This project is distributed under the [MIT License](LICENSE). Contributions are
welcome and are made available under the same license; see
[CONTRIBUTING.md](CONTRIBUTING.md).
