"""Offline TF-IDF embeddings."""

from __future__ import annotations

import pickle
import numpy as np


class TfidfEmbedder:
    """TF-IDF with sublinear scaling and min_df=2 so common words don't dominate.

    Falls back to min_df=1 for tiny corpora where min_df=2 would empty the vocab.
    """

    def __init__(self):
        self.vectorizer = None

    def fit(self, texts: list[str]) -> np.ndarray:
        from sklearn.feature_extraction.text import TfidfVectorizer

        # min_df=2 suppresses noise on large corpora, but on tiny corpora it can
        # leave a near-empty vocabulary (every score ~0). Only use it when the
        # corpus is big enough for it to be meaningful.
        min_df = 2 if len(texts) >= 20 else 1
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            min_df=min_df,
            sublinear_tf=True,
            max_features=50_000,
        )
        mat = self.vectorizer.fit_transform(texts)
        arr = np.asarray(mat.todense(), dtype=np.float32)
        return arr / (np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12)

    def transform(self, texts: list[str]) -> np.ndarray:
        mat = self.vectorizer.transform(texts)
        arr = np.asarray(mat.todense(), dtype=np.float32)
        return arr / (np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12)

    def save(self, path) -> None:
        with open(path, "wb") as f:
            pickle.dump(self.vectorizer, f)

    def load(self, path) -> None:
        with open(path, "rb") as f:
            self.vectorizer = pickle.load(f)


def make_embedder(mode: str) -> TfidfEmbedder:
    if mode != "tfidf":
        raise ValueError(f"Unsupported embedding mode: {mode}")
    return TfidfEmbedder()
