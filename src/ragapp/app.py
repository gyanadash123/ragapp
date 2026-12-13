"""Streamlit UI: upload -> index -> chat with cited sources.

Run with:  uv run streamlit run app.py        (from project root)
       or:  uv run ragapp
"""

from __future__ import annotations

from dataclasses import replace

import streamlit as st

from ragapp.answering import answer_question
from ragapp.config import Settings, get_settings
from ragapp.ingestion import SUPPORTED_EXTENSIONS, chunk_document
from ragapp.vector_store import VectorStore


def _get_store(settings: Settings) -> VectorStore:
    sig = (settings.embedding_mode, bool(settings.openai_api_key), str(settings.vector_store_dir))
    if "store" not in st.session_state or st.session_state.get("store_sig") != sig:
        st.session_state["store"] = VectorStore(
            store_dir=settings.vector_store_dir,
            embedding_mode=settings.embedding_mode,
            openai_api_key=settings.openai_api_key,
            openai_embedding_model=settings.openai_embedding_model,
        )
        st.session_state["store_sig"] = sig
    return st.session_state["store"]


def main() -> None:
    st.set_page_config(page_title="RAG App", page_icon="📚", layout="wide")
    base = get_settings()

    # ------------------------------------------------------------------ #
    # Sidebar: settings (defaults from .env, overridable per session)
    # ------------------------------------------------------------------ #
    with st.sidebar:
        st.header("⚙️ Settings")
        embedding_mode = st.radio(
            "Embeddings",
            ["tfidf", "openai"],
            index=0 if base.embedding_mode == "tfidf" else 1,
            help="TF-IDF works offline. OpenAI needs a key (sidebar below or OPENAI_API_KEY in .env).",
        )
        openai_key = st.text_input(
            "OpenAI API key (optional)", type="password",
            value=base.openai_api_key or "",
        )
        provider = st.selectbox(
            "Answering LLM",
            ["auto", "ollama", "openai", "extractive"],
            index=["auto", "ollama", "openai", "extractive"].index(base.llm_provider)
            if base.llm_provider in ["auto", "ollama", "openai", "extractive"] else 0,
            help="auto: try Ollama (local), then OpenAI, then extractive passages.",
        )
        ollama_model = st.text_input("Ollama model", value=base.ollama_model)
        ollama_url = st.text_input("Ollama URL", value=base.ollama_base_url)

        st.divider()
        st.header("✂️ Chunking & retrieval")
        chunk_size = st.slider("Chunk size (chars)", 300, 3000, base.chunk_size, step=100)
        overlap = st.slider("Overlap (chars)", 0, 500, base.chunk_overlap, step=50)
        top_k = st.slider("Chunks retrieved (top-k)", 1, 10, base.top_k)
        threshold = st.slider(
            "Relevance threshold", 0.0, 0.5, base.relevance_threshold, step=0.01,
            help="Chunks scoring below this cosine similarity are excluded, so unrelated "
                 "questions return 'nothing found' instead of the same old chunks.",
        )
        mmr_lambda = st.slider(
            "MMR diversity (λ)", 0.0, 1.0, base.mmr_lambda, step=0.05,
            help="1.0 = pure relevance, 0.0 = maximum diversity. 0.7 is a good default.",
        )

    settings = replace(
        base,
        embedding_mode=embedding_mode,
        openai_api_key=openai_key or None,
        llm_provider=provider,
        ollama_model=ollama_model,
        ollama_base_url=ollama_url.rstrip("/"),
        top_k=top_k,
        relevance_threshold=threshold,
        mmr_lambda=mmr_lambda,
    )
    store = _get_store(settings)
    stats = store.stats()

    with st.sidebar:
        st.divider()
        st.header("🗄️ Vector DB")
        st.metric("Indexed chunks", stats["total_chunks"])
        st.caption(f"Mode: `{stats['embedding_mode']}` · Dimension: `{stats['dimension']}`")
        if stats["documents"]:
            st.caption("Documents:")
            for source, count in sorted(stats["documents"].items()):
                col1, col2 = st.columns([3, 1])
                col1.write(f"{source} — {count} chunks")
                if col2.button("🗑️", key=f"del_{source}", help=f"Remove {source}"):
                    store.delete_source(source)
                    st.rerun()
        if st.button("Clear entire DB", disabled=stats["total_chunks"] == 0):
            store.clear()
            st.session_state["messages"] = []
            st.rerun()

    # ------------------------------------------------------------------ #
    # Main: upload + ingest
    # ------------------------------------------------------------------ #
    st.title("📚 RAG App — Chat with your documents")
    st.caption(
        "Upload documents, they are chunked, embedded and stored in a persistent "
        "vector DB. Then ask questions — irrelevant questions now return "
        "'nothing found' instead of unrelated chunks."
    )

    uploaded = st.file_uploader(
        "Upload documents", type=SUPPORTED_EXTENSIONS, accept_multiple_files=True
    )
    col1, col2 = st.columns([1, 3])
    with col1:
        process = st.button("Process & index", type="primary", disabled=not uploaded)
    with col2:
        st.caption(
            f"Supported: {', '.join(SUPPORTED_EXTENSIONS)} · "
            f"Stored in `{settings.vector_store_dir}` (survives restarts)"
        )

    if process and uploaded:
        total = 0
        with st.spinner("Extracting text, chunking and embedding…"):
            for f in uploaded:
                try:
                    chunks = chunk_document(f.getvalue(), f.name, chunk_size, overlap)
                    n = store.add_chunks(chunks)
                    total += n
                    st.success(f"✅ {f.name}: {n} chunks indexed")
                except Exception as e:
                    st.error(f"❌ {f.name}: {e}")
        if total:
            st.toast(f"Indexed {total} new chunks")

    with st.expander("✍️ Or paste text directly"):
        text = st.text_area("Text", height=120, key="paste_text")
        title = st.text_input("Source name", value="pasted-text.txt")
        if st.button("Index pasted text"):
            chunks = chunk_document(
                text.encode(), title or "pasted-text.txt", chunk_size, overlap
            )
            n = store.add_chunks(chunks)
            st.success(f"✅ Indexed {n} chunks from {title}")
            st.rerun()

    st.divider()

    # ------------------------------------------------------------------ #
    # Chat
    # ------------------------------------------------------------------ #
    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("Sources"):
                    for hit in msg["sources"]:
                        st.markdown(f"**{hit.chunk.citation()}** · relevance `{hit.score:.2f}`")
                        st.write(hit.chunk.text)

    question = st.chat_input(
        "Ask a question about your documents…", disabled=stats["total_chunks"] == 0
    )
    if question:
        st.session_state["messages"].append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching vector DB and generating answer…"):
                answer, hits, used = answer_question(store, question, settings)
            st.markdown(answer)
            st.caption(f"Answered via: `{used}` · {len(hits)} source chunk(s)")
            if hits:
                with st.expander("Sources"):
                    for hit in hits:
                        st.markdown(f"**{hit.chunk.citation()}** · relevance `{hit.score:.2f}`")
                        st.write(hit.chunk.text)

        st.session_state["messages"].append(
            {"role": "assistant", "content": answer, "sources": hits}
        )

    if st.session_state["messages"] and st.button("Clear chat"):
        st.session_state["messages"] = []
        st.rerun()


if __name__ == "__main__":
    main()
