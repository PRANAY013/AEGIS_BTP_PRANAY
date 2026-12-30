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

import math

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
        self.temperature = 1.0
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
        self.temperature = 1.0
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

    def _logits(self, x: np.ndarray) -> np.ndarray:
        return x @ self.w + self.b

    def _scaled_probs(self, z: np.ndarray) -> np.ndarray:
        return _sigmoid(z / max(float(self.temperature), 1e-6))

    @staticmethod
    def _nll(z: np.ndarray, y: np.ndarray, temperature: float) -> float:
        s = z / max(float(temperature), 1e-6)
        # numerically stable binary cross-entropy
        return float(np.mean(np.logaddexp(0.0, s) - y * s))

    def fit_temperature(self, texts: list[str], labels: list[int]) -> float:
        """Fit scalar temperature T on a calibration split by minimizing NLL.

        Held-out calibration only (group-disjoint from train/test). T > 1 softens
        an over-confident logistic judge; T < 1 sharpens an under-confident one.
        Deterministic grid + golden-section refinement (numpy-only, no scipy).
        Returns the fitted temperature and stores it on the judge.
        """
        if not texts or not self._trained:
            self.temperature = 1.0
            return self.temperature
        x = np.asarray(self.embedder.embed_batch(list(texts)), dtype=float)
        y = np.asarray(list(labels), dtype=float)
        if y.size == 0 or np.unique(y).size < 2:
            self.temperature = 1.0
            return self.temperature
        z = self._logits(x)
        lo_t, hi_t = 0.05, 20.0
        grid = np.exp(np.linspace(np.log(lo_t), np.log(hi_t), 121))
        vals = [self._nll(z, y, t) for t in grid]
        best = int(np.argmin(vals))
        lo = float(grid[max(0, best - 1)])
        hi = float(grid[min(len(grid) - 1, best + 1)])
        gr = (math.sqrt(5.0) - 1.0) / 2.0
        c = hi - gr * (hi - lo)
        d = lo + gr * (hi - lo)
        fc, fd = self._nll(z, y, c), self._nll(z, y, d)
        for _ in range(30):
            if fc < fd:
                hi, d, fd = d, c, fc
                c = hi - gr * (hi - lo)
                fc = self._nll(z, y, c)
            else:
                lo, c, fc = c, d, fd
                d = lo + gr * (hi - lo)
                fd = self._nll(z, y, d)
        self.temperature = float(min(max((lo + hi) / 2.0, lo_t), hi_t))
        return self.temperature

    def score(self, text: str) -> float:
        """P(good) for a single text (temperature-scaled)."""
        v = np.asarray(self.embedder.embed(text), dtype=float).reshape(-1)
        z = np.array([v @ self.w + self.b])
        return float(self._scaled_probs(z)[0])

    def score_batch(self, texts: list[str]) -> list[float]:
        if not texts:
            return []
        x = np.asarray(self.embedder.embed_batch(list(texts)), dtype=float)
        return [float(p) for p in self._scaled_probs(self._logits(x))]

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


def conformal_quantile(scores: list[float], alpha: float = 0.1) -> float:
    """Finite-sample split-conformal quantile of nonconformity scores.

    Returns the ceil((n+1)(1-alpha))-th smallest calibration score (clamped to
    the available range). ``scores`` are e.g. ``1 - p_true_label``.
    """
    vals = sorted(float(s) for s in scores)
    if not vals:
        return 1.0
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")
    k = math.ceil((len(vals) + 1) * (1.0 - alpha))
    k = max(1, min(len(vals), k))
    return vals[k - 1]


def conformal_prediction_set(prob_good: float, q_hat: float) -> tuple[int, ...]:
    """Binary split-conformal prediction set from P(label=1) and threshold q_hat.

    A label is included when its probability >= 1 - q_hat. Returns (), (0,), (1,)
    or the ambiguous set (0, 1). Callers should abstain unless the set is a
    singleton.
    """
    cutoff = 1.0 - float(q_hat)
    p1 = float(prob_good)
    p0 = 1.0 - p1
    out = []
    if p0 >= cutoff - 1e-12:
        out.append(0)
    if p1 >= cutoff - 1e-12:
        out.append(1)
    return tuple(out)


def conformal_eval(probs_good: list[float], labels: list[int], q_hat: float,
                   alpha: float | None = None) -> dict:
    """Evaluate split-conformal prediction sets on a held-out test split."""
    n = len(labels)
    if n == 0:
        return {"n": 0, "coverage": 0.0, "abstain_rate": 0.0,
                "mean_set_size": 0.0, "ambiguous_rate": 0.0, "empty_rate": 0.0}
    cover = 0
    abstain = 0
    sizes = []
    ambiguous = 0
    empty = 0
    for p, y in zip(probs_good, labels):
        s = conformal_prediction_set(p, q_hat)
        sizes.append(len(s))
        if int(y) in s:
            cover += 1
        if len(s) != 1:
            abstain += 1
            if len(s) == 0:
                empty += 1
            else:
                ambiguous += 1
    out = {
        "n": n,
        "q_hat": float(q_hat),
        "coverage": cover / n,
        "abstain_rate": abstain / n,
        "mean_set_size": sum(sizes) / n,
        "ambiguous_rate": ambiguous / n,
        "empty_rate": empty / n,
    }
    if alpha is not None:
        out["alpha"] = float(alpha)
    return out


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
