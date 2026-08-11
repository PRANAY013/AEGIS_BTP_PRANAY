"""Approximate-nearest-neighbour index over embeddings.

Default: BruteForceIndex — exact cosine via numpy. Correct and dependency-free;
fast enough for the benchmark corpus sizes AEGIS targets (thousands of entries).

Optional: HNSWIndex (extras: `fast`) for larger corpora.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np


class ANNIndex(Protocol):
    def add(self, item_id: str, vector: np.ndarray) -> None: ...

    def query(self, vector: np.ndarray, k: int = 1) -> list[tuple[str, float]]: ...

    def __len__(self) -> int: ...


class BruteForceIndex:
    """Exact cosine nearest-neighbour (vectors are stored L2-normalized)."""

    def __init__(self, dim: int):
        self.dim = dim
        self._ids: list[str] = []
        self._mat: np.ndarray | None = None

    def _normalize(self, v: np.ndarray) -> np.ndarray:
        v = np.asarray(v, dtype=np.float32).reshape(-1)
        n = float(np.linalg.norm(v))
        return v / n if n else v

    def add(self, item_id: str, vector: np.ndarray) -> None:
        v = self._normalize(vector)[None, :]
        self._mat = v if self._mat is None else np.vstack([self._mat, v])
        self._ids.append(item_id)

    def query(self, vector: np.ndarray, k: int = 1) -> list[tuple[str, float]]:
        if self._mat is None or not self._ids:
            return []
        q = self._normalize(vector)
        if q.shape[0] != self._mat.shape[1]:  # dim mismatch -> no match, don't raise
            return []
        sims = self._mat @ q  # cosine, since all rows + q are unit vectors
        k = min(k, len(self._ids))
        idx = np.argpartition(-sims, k - 1)[:k]
        idx = idx[np.argsort(-sims[idx])]
        return [(self._ids[i], float(sims[i])) for i in idx]

    def __len__(self) -> int:
        return len(self._ids)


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
