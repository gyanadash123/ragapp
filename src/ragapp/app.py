"""Streamlit UI: upload -> index -> chat with cited sources.

Run with:  uv run streamlit run app.py        (from project root)
       or:  uv run ragapp
"""

from __future__ import annotations

from dataclasses import replace

import streamlit as st

from ragapp.answering import answer_question
from ragapp.config import (
    MAX_CHUNK_OVERLAP,
    MAX_CHUNK_SIZE,
    MAX_RELEVANCE_THRESHOLD,
    MAX_TOP_K,
    MIN_CHUNK_SIZE,
    Settings,
    SettingsConfigurationError,
    get_settings,
)
from ragapp.ingestion import SUPPORTED_EXTENSIONS, chunk_document
from ragapp.models import SearchHit
from ragapp.openrouter import OpenRouterError
from ragapp.preferences import PreferencesFileError, load_preferences, save_preferences
from ragapp.vector_store import VectorStore


def _get_store(settings: Settings) -> VectorStore:
    sig = (settings.embedding_mode, str(settings.vector_store_dir))
    if "store" not in st.session_state or st.session_state.get("store_sig") != sig:
        st.session_state["store"] = VectorStore(
            store_dir=settings.vector_store_dir,
            embedding_mode=settings.embedding_mode,
        )
        st.session_state["store_sig"] = sig
    return st.session_state["store"]


def render_sources(hits: list[SearchHit]) -> None:
    if not hits:
        return
    with st.expander(f"Sources ({len(hits)})", expanded=False):
        for i, hit in enumerate(hits, 1):
            st.markdown(f"**[{i}] {hit.chunk.citation()}** · relevance `{hit.score:.2f}`")
            st.write(hit.chunk.text)
            if i < len(hits):
                st.divider()


def main() -> None:
    st.set_page_config(page_title="Document Assistant", page_icon="📚", layout="wide")
    st.markdown(
        """
        <style>
        [data-testid="stMainBlockContainer"] {
            padding-top: 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    try:
        environment_settings = get_settings()
    except SettingsConfigurationError as exc:
        st.error(f"Application configuration error: {exc}")
        st.info("Copy .env.example to .env and provide the required configuration values.")
        st.stop()
    preferences_error = None
    try:
        base = load_preferences(environment_settings)
    except PreferencesFileError as exc:
        base = environment_settings
        preferences_error = str(exc)
    if "openrouter_api_key_value" not in st.session_state:
        st.session_state["openrouter_api_key_value"] = base.openrouter_api_key or ""

    # ------------------------------------------------------------------ #
    # Sidebar: settings (defaults from .env, overridable per session)
    # ------------------------------------------------------------------ #
    with st.sidebar:
        st.header("Settings")
        provider = st.selectbox(
            "Answer generation",
            ["openrouter", "extractive"],
            index=["openrouter", "extractive"].index(base.llm_provider),
            format_func=lambda value: (
                "OpenRouter" if value == "openrouter" else "Extractive (offline)"
            ),
            help="OpenRouter generates answers with your selected model. Extractive is local.",
        )
        if provider == "openrouter":
            if "openrouter_api_key_widget" not in st.session_state:
                st.session_state["openrouter_api_key_widget"] = (
                    st.session_state["openrouter_api_key_value"]
                )
            openrouter_key = st.text_input(
                "OpenRouter API Key",
                type="password",
                key="openrouter_api_key_widget",
                help=(
                    "Enter your OpenRouter key here or set OPENROUTER_API_KEY in .env. "
                    "It is never saved to settings.json."
                ),
            )
            st.session_state["openrouter_api_key_value"] = openrouter_key
            openrouter_model = st.text_input(
                "OpenRouter Model ID or Name",
                value=base.openrouter_model,
                help="Enter any model ID available on OpenRouter, such as provider/model-name.",
            )
        else:
            openrouter_key = st.session_state["openrouter_api_key_value"]
            openrouter_model = base.openrouter_model

        st.divider()
        st.header("Chunking & retrieval")
        chunking_options = {
            "Fixed-Size (with Overlap)": "fixed",
            "Recursive Chunking": "recursive",
            "Structure / Document-Based Chunking": "structure",
            "Sentence or Paragraph Chunking": "sentence_paragraph",
            "Semantic Chunking": "semantic",
            "LLM / Agentic or Context-Enriched Chunking": "context_enriched",
            "Sliding Window / Chunk Expansion": "sliding_window",
        }
        strategy_values = list(chunking_options.values())
        chunking_strategy = st.selectbox(
            "Chunking method",
            list(chunking_options),
            index=(
                strategy_values.index(base.chunking_strategy)
                if base.chunking_strategy in strategy_values
                else strategy_values.index("sentence_paragraph")
            ),
            help=(
                "Semantic Chunking uses local TF-IDF similarity. LLM / Context-Enriched "
                "sends document text to OpenRouter using the selected model."
            ),
        )
        if provider == "openrouter" and not openrouter_key.strip():
            st.info(
                "No API key provided. Questions will use local offline retrieval "
                "and extractive answers."
            )
        if (
            chunking_options[chunking_strategy] == "context_enriched"
            and not openrouter_key.strip()
        ):
            st.warning(
                "Context-enriched chunking requires an OpenRouter API key. "
                "Choose another chunking method to index documents offline."
            )
        st.caption(
            "The selected method applies to new indexing only. Clear and re-index existing "
            "documents to rebuild their chunks."
        )
        chunk_size = st.slider(
            "Chunk size (chars)",
            MIN_CHUNK_SIZE,
            MAX_CHUNK_SIZE,
            base.chunk_size,
            step=100,
        )
        overlap_max = min(MAX_CHUNK_OVERLAP, chunk_size - 1)
        overlap = st.slider(
            "Overlap (chars)",
            0,
            overlap_max,
            min(base.chunk_overlap, overlap_max),
            step=50,
        )
        top_k = st.slider("Chunks retrieved (top-k)", 1, MAX_TOP_K, base.top_k)
        threshold = st.slider(
            "Relevance threshold",
            0.0,
            MAX_RELEVANCE_THRESHOLD,
            base.relevance_threshold,
            step=0.01,
            help="Chunks scoring below this cosine similarity are excluded, so unrelated "
                 "questions return 'nothing found' instead of the same old chunks.",
        )
        mmr_lambda = st.slider(
            "MMR diversity (λ)", 0.0, 1.0, base.mmr_lambda, step=0.05,
            help="1.0 = pure relevance, 0.0 = maximum diversity. 0.7 is a good default.",
        )
        if preferences_error:
            st.error(preferences_error)
        else:
            st.caption("Non-secret settings are saved automatically.")

    settings = replace(
        base,
        openrouter_api_key=openrouter_key.strip() or None,
        openrouter_model=openrouter_model.strip(),
        llm_provider=provider,
        chunking_strategy=chunking_options[chunking_strategy],
        top_k=top_k,
        relevance_threshold=threshold,
        mmr_lambda=mmr_lambda,
    )
    if preferences_error is None:
        try:
            save_preferences(settings)
        except PreferencesFileError as exc:
            preferences_error = str(exc)
            with st.sidebar:
                st.error(preferences_error)
    store = _get_store(settings)
    stats = store.stats()

    with st.sidebar:
        st.divider()
        st.header("Vector database")
        st.caption(f"Storage path: `{settings.vector_store_dir}`")
        st.metric("Indexed chunks", stats["total_chunks"])
        st.caption(f"Mode: `{stats['embedding_mode']}` · Dimension: `{stats['dimension']}`")
        if stats["documents"]:
            st.caption("Documents:")
            for source, count in sorted(stats["documents"].items()):
                col1, col2 = st.columns([3, 1])
                col1.write(f"{source} — {count} chunks")
                if col2.button("Remove", key=f"del_{source}", help=f"Remove {source}"):
                    store.delete_source(source)
                    st.rerun()
        if st.button("Clear database", disabled=stats["total_chunks"] == 0):
            store.clear()
            st.session_state["messages"] = []
            st.rerun()

    # ------------------------------------------------------------------ #
    # Main: upload + ingest
    # ------------------------------------------------------------------ #
    st.title("📄 Document Assistant")
    st.caption(
        "Ask questions about your documents and get concise answers with supporting sources."
    )
    index_notice = st.session_state.pop("index_notice", None)
    if index_notice:
        st.success(index_notice)
    for error in st.session_state.pop("index_errors", []):
        st.error(error)

    st.subheader("Add or update documents")
    uploaded = st.file_uploader(
        "Supported formats: pdf, docx, txt, md, csv, json, html, log",
        type=SUPPORTED_EXTENSIONS,
        accept_multiple_files=True,
        help="A file with the same name replaces its indexed version. New filenames are added.",
    )
    process = st.button("Process & index", type="primary", disabled=not uploaded)

    if process and uploaded:
        new_documents = 0
        updated_documents = 0
        errors: list[str] = []
        existing_sources = set(store.stats()["documents"])
        with st.spinner("Extracting text, chunking and embedding…"):
            for f in uploaded:
                try:
                    chunks = chunk_document(
                        f.getvalue(), f.name, chunk_size, overlap,
                        settings.chunking_strategy,
                        settings.openrouter_api_key,
                        settings.openrouter_model,
                        settings.openrouter_base_url,
                    )
                    if not chunks:
                        errors.append(
                            f"{f.name}: no readable text was found; any existing indexed version was kept."
                        )
                        continue
                    is_update = f.name in existing_sources
                    store.replace_source(f.name, chunks)
                    existing_sources.add(f.name)
                    if is_update:
                        updated_documents += 1
                    else:
                        new_documents += 1
                except Exception as e:
                    errors.append(f"{f.name}: {e}")
        if new_documents or updated_documents:
            if new_documents and updated_documents:
                notice = (
                    f"Added {new_documents} new document(s) and updated "
                    f"{updated_documents} existing document(s)."
                )
            elif new_documents:
                notice = f"Added {new_documents} new document(s)."
            else:
                notice = f"Updated {updated_documents} existing document(s)."
            st.session_state["index_notice"] = notice
            st.session_state["index_errors"] = errors
            st.rerun()
        for error in errors:
            st.error(error)

    st.divider()

    # ------------------------------------------------------------------ #
    # Chat
    # ------------------------------------------------------------------ #
    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    if not st.session_state["messages"]:
        with st.chat_message("assistant"):
            if stats["total_chunks"] == 0:
                st.markdown(
                    "Welcome! Upload documents above and select **Process & index**. "
                    "I can answer questions once the documents are ready."
                )
            else:
                st.markdown(
                    "Your documents are ready. What would you like to know about them?"
                )

    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                render_sources(msg["sources"])

    question = (
        st.chat_input("Ask a question about your indexed documents…")
        if stats["total_chunks"] > 0
        else None
    )
    if question:
        st.session_state["messages"].append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching vector DB and generating answer…"):
                try:
                    answer, hits, provider_used = answer_question(store, question, settings)
                except OpenRouterError as exc:
                    answer = f"OpenRouter request failed: {exc}"
                    hits = []
                    st.error(answer)
                else:
                    if provider == "openrouter" and provider_used == "extractive":
                        st.info(
                            "No OpenRouter API key is configured; this answer was "
                            "generated locally from your documents."
                        )
                    st.markdown(answer)
                    if hits:
                        st.caption(f"{len(hits)} supporting source(s)")
                        render_sources(hits)

            st.session_state["messages"].append(
                {"role": "assistant", "content": answer, "sources": hits}
            )

    if st.session_state["messages"] and st.button("Clear chat"):
        st.session_state["messages"] = []
        st.rerun()


if __name__ == "__main__":
    main()
