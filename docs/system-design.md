# System Design

## 1. Purpose and scope

The application implements a local, single-instance retrieval-augmented
generation (RAG) workflow:

1. Extract text from user-uploaded files.
2. Split the text into configurable chunks and build a local TF-IDF index.
3. Retrieve relevant chunks for a question.
4. Generate a context-grounded answer through OpenRouter when selected and
   configured, or use local extractive answering.
5. Present inline citations and the ranked source passages in Streamlit.

The browser UI and application orchestration are provided by Streamlit. There is
no separate REST API, authentication service, external vector database, or
per-user preference store.

## 2. Component architecture

```mermaid
flowchart LR
    U[User / browser] --> UI[Streamlit UI<br/>ragapp.app]
    UI --> CFG[Environment settings<br/>ragapp.config]
    UI --> PREF[Preference JSON<br/>ragapp.preferences]
    UI --> ING[Extraction and chunking<br/>ragapp.ingestion]
    ING -->|Context-enriched mode only| OR[OpenRouter client<br/>ragapp.openrouter]
    ING --> VS[Vector store<br/>ragapp.vector_store]
    VS --> EMB[TF-IDF embedder<br/>ragapp.embeddings]
    UI --> ANS[Answer orchestration<br/>ragapp.answering]
    ANS --> RET[Retrieval / MMR<br/>ragapp.retrieval]
    RET --> VS
    ANS -->|OpenRouter selected and key present| OR
    OR --> API[OpenRouter API]
    ANS -->|Extractive mode or key missing| EX[Local sentence selection]
    VS --> FS[(data/vector_store)]
    PREF --> PF[(data/settings.json)]
```

### Responsibilities

| Component | Responsibility |
|---|---|
| `app.py` | Root Streamlit entry point. |
| `ragapp.app` | Settings UI, conditional OpenRouter credentials/model fields, upload/index flow, chat history, answer/source rendering. |
| `ragapp.config` | Loads and validates required environment configuration and paths. |
| `ragapp.preferences` | Validates and atomically saves/loads allowed non-secret UI preferences. |
| `ragapp.ingestion` | Extracts supported file formats and implements the seven chunking strategies. |
| `ragapp.embeddings` | Fits and applies the local scikit-learn TF-IDF vectorizer. |
| `ragapp.vector_store` | Stores chunks and normalized vectors; supports search, replacement, deletion, and persistence. |
| `ragapp.retrieval` | Applies cosine relevance filtering and maximal marginal relevance selection. |
| `ragapp.answering` | Builds the cited context prompt, generates an answer, or selects extractive sentences. |
| `ragapp.openrouter` | Sends chat-completions requests and normalizes response/error handling. |

## 3. Indexing flow

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit UI
    participant ING as Ingestion
    participant OR as OpenRouter (optional)
    participant VS as VectorStore
    participant EMB as TF-IDF Embedder
    participant Disk as data/vector_store

    User->>UI: Upload files and select Process & index
    UI->>ING: Bytes, filename, chunk settings
    ING->>ING: Extract pages/text and split into chunks
    opt Context-enriched strategy
        ING->>OR: Chunk plus nearby document text
        OR-->>ING: Context sentence
    end
    ING-->>UI: Chunk records with source/page metadata
    UI->>VS: replace_source(filename, chunks)
    VS->>EMB: Refit over retained and replacement chunks
    EMB-->>VS: Normalized TF-IDF matrix
    VS->>Disk: Save metadata, vectors, fitted vectorizer
    VS-->>UI: Updated counts
    UI-->>User: Refresh UI and enable chat
```

### Extraction and chunking

- **PDF:** `pypdf` extracts text page-by-page, retaining page numbers for
  citations.
- **DOCX:** `python-docx` extracts paragraphs and table rows. In structure mode,
  title and heading styles are retained.
- **HTML:** structure mode extracts text and headings with a small standard
  library parser. Other text-like formats are decoded as text.
- **Chunking strategies:** fixed-size with overlap; recursive; structure /
  document-based; sentence or paragraph; semantic; context-enriched; and
  sliding-window.
- **Semantic chunking** uses local TF-IDF sentence similarity; it does not call
  an embedding API.
- **Context-enriched chunking** makes an OpenRouter request for each chunk,
  including the neighboring text used to establish context.

Each chunk has an ID, text, source filename, optional page, and chunk index.
The source filename is also the replacement key: a later upload with that
filename replaces the previous indexed version.

## 4. Question and answer flow

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit UI
    participant ANS as Answering
    participant RET as Retrieval
    participant VS as VectorStore
    participant OR as OpenRouter (optional)

    User->>UI: Ask question
    UI->>ANS: Question, settings, vector store
    ANS->>RET: Query, top-k, threshold, MMR λ
    RET->>VS: Search query vector
    VS-->>RET: Candidate indices and cosine scores
    RET->>RET: Threshold filter, MMR diversify, relevance sort
    RET-->>ANS: Ranked SearchHit records
    alt No relevant hits
        ANS-->>UI: Polite not-found response and no sources
    else Extractive mode
        ANS->>ANS: Select relevant sentences and add citations
        ANS-->>UI: Extractive answer and source hits
    else OpenRouter selected without API key
        ANS->>ANS: Select relevant sentences locally
        ANS-->>UI: Offline extractive answer and source hits
    else OpenRouter mode
        ANS->>OR: System prompt, question, ranked context
        OR-->>ANS: Generated answer with inline citations
        ANS-->>UI: Answer and source hits
    end
    UI-->>User: Answer, then expandable sources
```

The answer prompt labels each context passage `[1]`, `[2]`, etc. The returned
hits are sorted by descending query relevance after MMR selection, so citation
numbers correspond to the visible source order. If retrieval produces no hits,
the application returns its not-found response without calling the LLM.

## 5. Retrieval and embedding design

The vector store uses local TF-IDF features with English stop-word removal,
unigrams and bigrams, sublinear term frequency, and a 50,000-feature ceiling.
`min_df` is 2 for corpora of at least 20 chunks and 1 for smaller corpora.
Vectors are converted to `float32` and L2-normalized; query similarity is a
cosine dot product.

Retrieval obtains a candidate pool, drops chunks below `RELEVANCE_THRESHOLD`,
uses MMR to trade off query relevance against similarity to already selected
chunks, then sorts selected results by query relevance for citation ordering.
No separate dense embedding model is used.

## 6. Persistence and configuration

### Persistent data

| Path | Contents |
|---|---|
| `data/vector_store/meta.json` | Embedding mode and serialized chunk records. |
| `data/vector_store/embeddings.npy` | Normalized TF-IDF document vectors. |
| `data/vector_store/vectorizer.pkl` | Fitted scikit-learn vectorizer. |
| `data/settings.json` | Versioned non-secret sidebar preferences. |
| Streamlit session state | Current chat messages; not persisted with the vector store. |

The vector-store files are saved separately. A multi-file write is not a
transaction, so an abrupt process or disk failure during a save may require
re-indexing. Existing stores with a non-TF-IDF embedding mode are rebuilt from
their stored chunk text using TF-IDF when loaded.

### Configuration precedence

1. Process environment variables override values from the project `.env` file.
2. `.env` provides required startup values; `.env.example` documents the
   expected variables.
3. The saved preferences file overrides environment defaults for editable
   sidebar settings when present.
4. The OpenRouter key comes from the environment or current Streamlit session
   and is deliberately excluded from `data/settings.json`. If OpenRouter is
   selected without a key, answer generation falls back to local extractive
   answering.

The sidebar only displays the OpenRouter API key and model ID/name fields while
OpenRouter is selected. A key entered in the UI is retained in Streamlit
session state when switching providers; the model selection is part of the
non-secret saved preferences.

The preferences file has a schema version and an explicit allowlist. Writes use
a temporary file followed by replacement. To reset preferences, remove the
configured preferences file; `.env` values will then seed the UI again.

## 7. Security and privacy boundaries

- The application has no sign-in, authorization, tenant separation, or
  per-user settings. A shared deployment uses the same vector store and
  preferences file for all connected sessions.
- The original uploaded file bytes are processed in memory; extracted chunk
  text and metadata are persisted in the local vector store.
- The default UI is intended for local/trusted use. Put an authenticated
  gateway in front of it before exposing it to an untrusted network.
- Keep `.env`, `data/`, and uploaded document contents private. The OpenRouter
  key is sent as a bearer token over HTTPS and is not written to the preference
  file.
- In OpenRouter answer mode with a key, the question and retrieved passages are
  sent to the configured endpoint. Context-enriched indexing sends document
  chunks and neighboring text and requires a key. Without a key, answering
  falls back to local extraction. Choose local-only chunking when document
  text must not leave the machine.
- `vectorizer.pkl` is a Python pickle. Only load vector-store directories
  created by this application or otherwise trusted; do not load an untrusted
  pickle.
- The OpenRouter model ID is free-form, but available models may differ in
  capabilities, access, cost, rate limits, and response format.

## 8. Failure handling

- Required or invalid environment settings stop startup with a configuration
  message.
- Invalid/unreadable preferences are reported in the sidebar; the app does not
  silently overwrite that file.
- OpenRouter request, HTTP, invalid-response, and empty-response errors are
  shown in the chat. Context-enrichment failures are reported against the
  affected document during indexing.
- Empty or irrelevant retrieval results produce a polite not-found answer and
  do not call OpenRouter.
- Empty document extraction does not replace an already indexed version of the
  same filename.

## 9. Current limitations and extension points

- TF-IDF is lexical, not a semantic dense embedding model; paraphrases may
  retrieve less reliably than with a domain-appropriate embedding model.
- The NumPy vector matrix is dense and the vectorizer is refit on the full
  corpus after a source replacement or deletion. Large corpora may require a
  sparse or external vector database.
- Filename-only source identity means two different uploads with the same
  filename share replacement identity.
- The application currently has no API-call retries, streaming responses,
  answer cache, model capability discovery, or per-user data isolation.
- To introduce a different embedder or vector database, keep the responsibilities
  separated at `embeddings.py` and `vector_store.py`; retrieval and UI use the
  store interface rather than a specific external database.
