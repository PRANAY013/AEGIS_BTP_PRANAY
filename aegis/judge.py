"""Distilled local quality judge (M4 Plane B) — numpy logistic regression.

DESIGN.md §7 M4 / §11.5: the judge gates caching, so it must run locally at
zero runtime cost AND be honestly evaluated. We distill a cheap CPU scorer
(logistic regression on local embeddings) from a one-time offline labeling, then
report it THREE ways -- student-vs-GOLD (the number that matters), teacher-vs-gold
(exposes oracle bias), and student-vs-teacher (a diagnostic only) -- plus
calibration (ECE/Brier) because a miscalibrated gate is unsafe.

Everything is numpy: no sklearn/scipy. Training is deterministic (zero-init GD),
so the same data reproduces the same scorer.
"""
from __future__ import annotations

import numpy as np

from . import stats
from .providers import canonical_answer  # noqa: F401  (kept for API discoverability)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def quality_label_from_answer(answer: str) -> int:
    """Gold label from a MockProvider answer: 1 == canonical, 0 == degraded.

    The mock small model appends '::DEGRADED' to hard-prompt answers; the large
    model always returns the canonical answer. That suffix is the only way an
    answer can diverge from canonical, so it is the ground-truth quality signal.
    """
    return 0 if "::DEGRADED" in (answer or "") else 1


class DistilledJudge:
    """Logistic-regression quality scorer over local embeddings (prob 'good')."""

    def __init__(self, embedder, dim: int | None = None, epochs: int = 200,
                 lr: float = 0.5, seed: int = 42, l2: float = 1e-4):
        self.embedder = embedder
        self.dim = int(dim if dim is not None else getattr(embedder, "dim"))
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.seed = int(seed)
        self.l2 = float(l2)
        self.w = np.zeros(self.dim, dtype=float)
        self.b = 0.0
        self._trained = False

    def train(self, texts: list[str], labels: list[int]) -> "DistilledJudge":
        """Full-batch gradient descent on L2-regularized logistic loss."""
        if not texts:
            return self
        x = np.asarray(self.embedder.embed_batch(list(texts)), dtype=float)
        y = np.asarray(list(labels), dtype=float)
        n = x.shape[0]
        # Zero init -> deterministic; seed reserved for API/future stochastic use.
        self.w = np.zeros(x.shape[1], dtype=float)
        self.b = 0.0
        for _ in range(self.epochs):
            p = _sigmoid(x @ self.w + self.b)
            err = p - y
            grad_w = (x.T @ err) / n + self.l2 * self.w
            grad_b = float(err.mean())
            self.w -= self.lr * grad_w
            self.b -= self.lr * grad_b
        self.dim = x.shape[1]
        self._trained = True
        return self

    def score(self, text: str) -> float:
        """P(good) for a single text."""
        v = np.asarray(self.embedder.embed(text), dtype=float).reshape(-1)
        return float(_sigmoid(np.array([v @ self.w + self.b]))[0])

    def score_batch(self, texts: list[str]) -> list[float]:
        if not texts:
            return []
        x = np.asarray(self.embedder.embed_batch(list(texts)), dtype=float)
        return [float(p) for p in _sigmoid(x @ self.w + self.b)]

    def calibration(self, texts: list[str], labels: list[int], bins: int = 10) -> dict:
        """Expected Calibration Error (10 equal-width bins) + Brier score.

        Both live in [0, 1]; lower is better. A well-calibrated judge is required
        before its probability may gate a caching / down-route decision.
        """
        if not texts:
            return {"ece": 0.0, "brier": 0.0}
        p = np.asarray(self.score_batch(texts), dtype=float)
        y = np.asarray(list(labels), dtype=float)
        n = p.size
        brier = float(np.mean((p - y) ** 2))
        edges = np.linspace(0.0, 1.0, bins + 1)
        ece = 0.0
        for i in range(bins):
            lo, hi = edges[i], edges[i + 1]
            # include right edge only in the last bin so p==1.0 is counted
            mask = (p >= lo) & (p < hi) if i < bins - 1 else (p >= lo) & (p <= hi)
            if not np.any(mask):
                continue
            conf = float(p[mask].mean())
            acc = float(y[mask].mean())
            ece += (float(mask.sum()) / n) * abs(acc - conf)
        return {"ece": float(ece), "brier": brier}


def three_way_eval(student_preds: list[int], teacher_preds: list[int],
                   gold: list[int]) -> dict:
    """Cohen's kappa for the three judge comparisons (DESIGN.md §11.5).

    The HEADLINE is student-vs-gold. teacher-vs-gold exposes oracle bias, and
    student-vs-teacher is a diagnostic only (never the reported quality number).
    """
    return {
        "kappa_student_gold": stats.cohen_kappa(student_preds, gold),
        "kappa_teacher_gold": stats.cohen_kappa(teacher_preds, gold),
        "kappa_student_teacher": stats.cohen_kappa(student_preds, teacher_preds),
    }
