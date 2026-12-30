"""Pluggable local embedder.

Default: HashingEmbedder — deterministic char-n-gram hashing into a fixed-dim
L2-normalized vector. No model download, no network, fully reproducible. This is
what keeps AEGIS's runtime cost at zero and lets it run offline out of the box.

Optional: SentenceTransformerEmbedder (extras: `embed`) for real embeddings.
"""
from __future__ import annotations

import hashlib
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    dim: int

    def embed(self, text: str) -> np.ndarray: ...

    def embed_batch(self, texts: list[str]) -> np.ndarray: ...


def l2_normalize(v: np.ndarray) -> np.ndarray:
    """Row-wise (last axis) L2 normalization; zero rows stay zero."""
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    n = np.where(n == 0.0, 1.0, n)
    return v / n


class HashingEmbedder:
    """Deterministic char 3-gram hashing embedder (numpy-only)."""

    def __init__(self, dim: int = 256, ngram: int = 3):
        self.dim = dim
        self.ngram = ngram

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        t = (text or "").lower()
        if len(t) < self.ngram:
            grams = [t] if t else []
        else:
            grams = [t[i : i + self.ngram] for i in range(len(t) - self.ngram + 1)]
        for g in grams:
            h = int(hashlib.md5(g.encode("utf-8")).hexdigest()[:8], 16)
            vec[h % self.dim] += 1.0
        return vec

    def embed(self, text: str) -> np.ndarray:
        return l2_normalize(self._embed_one(text))

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        mat = np.vstack([self._embed_one(t) for t in texts])
        return l2_normalize(mat)


class SentenceTransformerEmbedder:
    """Optional real embeddings via sentence-transformers (lazy import)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer  # type: ignore

        self._model = SentenceTransformer(model_name)
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def embed(self, text: str) -> np.ndarray:
        return l2_normalize(np.asarray(self._model.encode([text])[0], dtype=np.float32))

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return l2_normalize(np.asarray(self._model.encode(texts), dtype=np.float32))


def get_embedder(config) -> Embedder:
    """Factory driven by AegisConfig; falls back to hashing if ST unavailable."""
    if getattr(config, "embedder", "hashing") == "st":
        try:
            return SentenceTransformerEmbedder()
        except Exception:
            pass
    return HashingEmbedder(dim=getattr(config, "embedding_dim", 256))
