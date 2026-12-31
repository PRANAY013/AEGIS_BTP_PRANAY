"""Backwards-compatible shim: ANN indexes live in ``aegis.embeddings``."""
from __future__ import annotations

from .embeddings import ANNIndex, BruteForceIndex, HNSWIndex, get_index

__all__ = ["ANNIndex", "BruteForceIndex", "HNSWIndex", "get_index"]
