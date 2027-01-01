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


# ---------------------------------------------------------------------------
# Approximate-nearest-neighbour index over embeddings (brute-force default,
# optional hnswlib).
# ---------------------------------------------------------------------------
class ANNIndex(Protocol):
    def add(self, item_id: str, vector: np.ndarray) -> None: ...

    def query(self, vector: np.ndarray, k: int = 1) -> list[tuple[str, float]]: ...

    def __len__(self) -> int: ...


class BruteForceIndex:
    """Exact cosine nearest-neighbour (vectors are stored L2-normalized).

    Uses a geometrically grown buffer so ``add`` is amortized O(dim) instead of
    copying the whole matrix on every insert (old ``vstack`` was O(N²)).
    """

    def __init__(self, dim: int):
        self.dim = dim
        self._ids: list[str] = []
        self._mat: np.ndarray | None = None
        self._size = 0

    def _normalize(self, v: np.ndarray) -> np.ndarray:
        return l2_normalize(np.asarray(v, dtype=np.float32).reshape(-1))

    def _ensure_capacity(self, n: int) -> None:
        if self._mat is not None and n <= self._mat.shape[0]:
            return
        cap = max(16, (self._mat.shape[0] if self._mat is not None else 0) * 2)
        while cap < n:
            cap *= 2
        new_mat = np.empty((cap, self.dim), dtype=np.float32)
        if self._mat is not None and self._size:
            new_mat[:self._size] = self._mat[:self._size]
        self._mat = new_mat

    def add(self, item_id: str, vector: np.ndarray) -> None:
        v = self._normalize(vector)
        self._ensure_capacity(self._size + 1)
        assert self._mat is not None
        self._mat[self._size] = v
        self._size += 1
        self._ids.append(item_id)

    def query(self, vector: np.ndarray, k: int = 1) -> list[tuple[str, float]]:
        if self._mat is None or not self._ids:
            return []
        q = self._normalize(vector)
        if q.shape[0] != self._mat.shape[1]:  # dim mismatch -> no match, don't raise
            return []
        sims = self._mat[:self._size] @ q  # cosine, since all rows + q are unit vectors
        k = min(k, self._size)
        idx = np.argpartition(-sims, k - 1)[:k]
        idx = idx[np.argsort(-sims[idx])]
        return [(self._ids[i], float(sims[i])) for i in idx]

    def __len__(self) -> int:
        return self._size


class HNSWIndex:
    """Optional hnswlib-backed index (cosine space)."""

    def __init__(self, dim: int, max_elements: int = 100000):
        import hnswlib  # type: ignore

        self.dim = dim
        self._index = hnswlib.Index(space="cosine", dim=dim)
        self._index.init_index(max_elements=max_elements, ef_construction=200, M=16)
        self._index.set_ef(50)
        self._ids: list[str] = []
        self._label_to_id: dict[int, str] = {}
        self._n = 0

    def add(self, item_id: str, vector: np.ndarray) -> None:
        label = self._n
        self._index.add_items(np.asarray(vector, dtype=np.float32).reshape(1, -1), [label])
        self._label_to_id[label] = item_id
        self._ids.append(item_id)
        self._n += 1

    def query(self, vector: np.ndarray, k: int = 1) -> list[tuple[str, float]]:
        if self._n == 0:
            return []
        k = min(k, self._n)
        labels, dists = self._index.knn_query(np.asarray(vector, dtype=np.float32).reshape(1, -1), k=k)
        out: list[tuple[str, float]] = []
        for lbl, dist in zip(labels[0], dists[0]):
            out.append((self._label_to_id[int(lbl)], float(1.0 - dist)))  # cosine sim
        return out

    def __len__(self) -> int:
        return self._n


def get_index(config, dim: int) -> ANNIndex:
    if getattr(config, "ann", "brute") == "hnsw":
        try:
            return HNSWIndex(dim=dim)
        except Exception:
            pass
    return BruteForceIndex(dim=dim)
