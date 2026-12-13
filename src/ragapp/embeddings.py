"""Embedding providers: offline TF-IDF (default) or OpenAI."""

from __future__ import annotations

import pickle
from typing import Optional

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


class OpenAIEmbedder:
    def __init__(self, api_key: str, model: str = "text-embedding-3-small"):
        self.api_key = api_key
        self.model = model

    def _embed(self, texts: list[str]) -> np.ndarray:
        from openai import OpenAI

        client = OpenAI(api_key=self.api_key)
        resp = client.embeddings.create(model=self.model, input=texts)
        vecs = np.array([d.embedding for d in resp.data], dtype=np.float32)
        return vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12)

    def fit(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts)

    def transform(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts)

    def save(self, path) -> None:
        pass  # stateless

    def load(self, path) -> None:
        pass  # stateless


def make_embedder(mode: str, openai_api_key: Optional[str], openai_model: str):
    if mode == "openai":
        if not openai_api_key:
            raise ValueError("OpenAI embeddings require OPENAI_API_KEY (set it in .env or the sidebar).")
        return OpenAIEmbedder(openai_api_key, openai_model)
    return TfidfEmbedder()
