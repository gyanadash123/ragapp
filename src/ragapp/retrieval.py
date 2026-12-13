"""Retrieval: relevance threshold + Maximal Marginal Relevance (MMR).

Why this exists — the old search always returned top-k chunks even when the
query matched nothing, so unrelated questions kept surfacing the same
"least irrelevant" passages. Now:

1. Chunks below `relevance_threshold` cosine similarity are dropped.
2. MMR re-ranks the survivors to balance relevance vs. diversity, so you
   don't get five near-duplicate chunks of the same paragraph.
"""

from __future__ import annotations

import numpy as np

from ragapp.models import SearchHit
from ragapp.vector_store import VectorStore


def mmr_rerank(
    store: VectorStore,
    candidate_idx: list[int],
    query_scores: dict[int, float],
    top_k: int,
    mmr_lambda: float = 0.7,
) -> list[int]:
    """Greedily pick chunks maximizing lambda*relevance - (1-lambda)*max_sim_to_selected."""
    if not candidate_idx or top_k <= 0:
        return []
    selected: list[int] = []
    remaining = list(candidate_idx)
    while remaining and len(selected) < top_k:
        best_idx, best_val = None, -np.inf
        for idx in remaining:
            relevance = query_scores[idx]
            if selected:
                sims = store.embeddings[selected] @ store.embeddings[idx]
                redundancy = float(np.max(sims))
            else:
                redundancy = 0.0
            value = mmr_lambda * relevance - (1.0 - mmr_lambda) * redundancy
            if value > best_val:
                best_val, best_idx = value, idx
        selected.append(best_idx)
        remaining.remove(best_idx)
    return selected


def retrieve(
    store: VectorStore,
    query: str,
    top_k: int = 5,
    relevance_threshold: float = 0.08,
    mmr_lambda: float = 0.7,
    candidate_pool: int = 20,
) -> list[SearchHit]:
    """Return relevant, MMR-selected hits ordered by descending query relevance."""
    raw = store.search_raw(query, top_k=max(candidate_pool, top_k))
    if not raw:
        return []
    scores = {idx: score for idx, score in raw}
    candidates = [idx for idx, score in raw if score >= relevance_threshold]
    if not candidates:
        return []
    picked = mmr_rerank(store, candidates, scores, top_k, mmr_lambda)
    hits = [SearchHit(chunk=store.chunks[i], score=scores[i]) for i in picked]
    return sorted(hits, key=lambda hit: hit.score, reverse=True)
