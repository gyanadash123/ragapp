"""Answer generation using OpenRouter or local extractive results."""

from __future__ import annotations

import re
from difflib import SequenceMatcher

from ragapp.config import Settings
from ragapp.models import SearchHit
from ragapp.openrouter import chat_completion
from ragapp.retrieval import retrieve
from ragapp.vector_store import VectorStore

SYSTEM_PROMPT = """You are a friendly, helpful product specialist answering questions using ONLY the provided context.

CRITICAL RULES:
1. Write in natural, conversational paragraphs—like you are talking to a friend.
2. NEVER copy-paste bullet points or raw formatting from the context. Rewrite the facts smoothly in your own words.
3. Do not start with robotic filler like "Here are some key tasks" or "Based on the context."
4. Place citations like [1] naturally before the period at the end of a sentence.
5. If the answer isn't in the context, say: "I couldn't find any details about that in your documents."

EXAMPLE OF HOW TO RESPOND:
Context: [1] Store boots at 15C. [2] • Wipe clean after use • Do not use harsh chemicals.
Question: How do I take care of my boots?
Good Answer: To keep your boots in good shape, make sure to store them at around 15°C. After each use, just wipe them down gently and avoid using any harsh chemicals [2]."""


def build_prompt(question: str, hits: list[SearchHit]) -> str:
    context = "\n\n".join(
        f"[{i + 1}] ({hit.chunk.citation()})\n{hit.chunk.text}" for i, hit in enumerate(hits)
    )
    return f"""Context:
{context}

Question: {question}
Good Answer:"""


def answer_with_openrouter(prompt: str, settings: Settings) -> str:
    return chat_completion(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        settings.openrouter_api_key,
        settings.openrouter_model,
        settings.openrouter_base_url,
    )


def extractive_answer(hits: list[SearchHit], question: str = "") -> str:
    if not hits:
        return "Sorry, I couldn't find relevant information in the indexed documents."

    stopwords = {
        "a", "an", "and", "are", "as", "at", "be", "can", "do", "does", "for",
        "from", "how", "in", "is", "it", "of", "on", "the", "to", "what",
        "when", "where", "which", "who", "why", "with",
    }
    question_terms = set(re.findall(r"[a-z0-9]+", question.lower())) - stopwords

    answers: list[tuple[float, int, str]] = []
    for i, hit in enumerate(hits[:3], 1):
        text = " ".join(hit.chunk.text.split())
        if not text:
            continue

        sentences = [
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+", text)
            if sentence.strip()
        ] or [text]

        for sentence in sentences:
            sentence_terms = set(re.findall(r"[a-z0-9]+", sentence.lower()))
            overlap = len(question_terms & sentence_terms)
            similarity = SequenceMatcher(
                None,
                question.lower(),
                sentence.lower(),
            ).ratio()
            score = (overlap * 2.0) + similarity
            answers.append((score, i, sentence))

    if not answers:
        return "No readable answer was found in the indexed documents."

    answers.sort(key=lambda item: item[0], reverse=True)
    selected: list[tuple[int, str]] = []
    seen_sentences: set[str] = set()
    for _, citation, sentence in answers:
        normalized = sentence.lower()
        if normalized not in seen_sentences:
            selected.append((citation, sentence))
            seen_sentences.add(normalized)
        if len(selected) == 2:
            break

    if len(selected) == 1:
        citation, sentence = selected[0]
        return f"{sentence} [{citation}]"

    lines = [f"- {sentence} [{citation}]" for citation, sentence in selected]
    return "\n".join(lines)


def answer_question(
    store: VectorStore,
    question: str,
    settings: Settings,
    provider: Optional[str] = None,
) -> tuple[str, list[SearchHit], str]:
    """Return (answer, hits, provider_used)."""
    provider = (provider or settings.llm_provider).strip().lower()
    hits = retrieve(
        store,
        question,
        top_k=settings.top_k,
        relevance_threshold=settings.relevance_threshold,
        mmr_lambda=settings.mmr_lambda,
    )
    if not hits:
        return (
            "Sorry, I couldn't find relevant information in the indexed documents. "
            "Please try rephrasing your question or add a document that covers this topic.",
            [],
            "none",
        )

    if provider == "extractive":
        return extractive_answer(hits, question), hits, "extractive"
    if provider != "openrouter":
        raise ValueError(f"Unsupported answering provider: {provider}")
    if not settings.openrouter_api_key or not settings.openrouter_api_key.strip():
        return extractive_answer(hits, question), hits, "extractive"

    prompt = build_prompt(question, hits)
    return answer_with_openrouter(prompt, settings), hits, "openrouter"
