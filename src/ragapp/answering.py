"""Answer generation: Ollama -> OpenAI -> extractive fallback."""

from __future__ import annotations

from typing import Optional

from ragapp.config import Settings
from ragapp.models import SearchHit
from ragapp.retrieval import retrieve
from ragapp.vector_store import VectorStore


def build_prompt(question: str, hits: list[SearchHit]) -> str:
    context = "\n\n".join(
        f"[{i + 1}] ({hit.chunk.citation()})\n{hit.chunk.text}" for i, hit in enumerate(hits)
    )
    return (
        "Answer the question using only the context below. "
        "Cite sources like [1], [2] when you use them. "
        "If the context does not contain the answer, say so.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )


def answer_with_ollama(prompt: str, settings: Settings) -> Optional[str]:
    try:
        import requests

        r = requests.post(
            f"{settings.ollama_base_url}/api/chat",
            json={
                "model": settings.ollama_model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
            },
            timeout=120,
        )
        r.raise_for_status()
        return r.json()["message"]["content"].strip() or None
    except Exception:
        return None


def answer_with_openai(prompt: str, settings: Settings) -> Optional[str]:
    if not settings.openai_api_key:
        return None
    try:
        from openai import OpenAI

        client = OpenAI(api_key=settings.openai_api_key)
        resp = client.chat.completions.create(
            model=settings.openai_chat_model,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content.strip() or None
    except Exception:
        return None


def extractive_answer(hits: list[SearchHit]) -> str:
    if not hits:
        return "No relevant information found in the indexed documents."
    parts = ["Based on the indexed documents, the most relevant passages are:\n"]
    for i, hit in enumerate(hits, 1):
        parts.append(f"**[{i}] {hit.chunk.citation()}** (relevance {hit.score:.2f})\n\n{hit.chunk.text}\n")
    return "\n".join(parts)


def answer_question(
    store: VectorStore,
    question: str,
    settings: Settings,
    provider: Optional[str] = None,
) -> tuple[str, list[SearchHit], str]:
    """Return (answer, hits, provider_used)."""
    provider = (provider or settings.llm_provider).lower()
    hits = retrieve(
        store,
        question,
        top_k=settings.top_k,
        relevance_threshold=settings.relevance_threshold,
        mmr_lambda=settings.mmr_lambda,
    )
    if not hits:
        return (
            "I couldn't find anything relevant to that question in the indexed documents. "
            "Try rephrasing, or upload a document that covers the topic.",
            [],
            "none",
        )

    prompt = build_prompt(question, hits)
    order = ["ollama", "openai"] if provider == "auto" else [provider]
    for name in order:
        if name == "ollama":
            ans = answer_with_ollama(prompt, settings)
            if ans:
                return ans, hits, "ollama"
        elif name == "openai":
            ans = answer_with_openai(prompt, settings)
            if ans:
                return ans, hits, "openai"
    return extractive_answer(hits), hits, "extractive"
