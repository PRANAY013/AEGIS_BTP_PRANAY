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

import csv
import json
import math
import os
from typing import Optional

import numpy as np

from . import stats
from .embeddings import get_embedder
from .providers import ChatRequest, get_provider
from .stats import (
    conformal_prediction_set, conformal_quantile, grouped_split_three,
    sigmoid as _sigmoid,
)


def quality_label_from_answer(answer: str) -> int:
    """Gold label from a MockProvider answer: 1 == canonical, 0 == degraded.

    The mock small model appends '::DEGRADED' to hard-prompt answers; the large
    model always returns the canonical answer. That suffix is the only way an
    answer can diverge from canonical, so it is the ground-truth quality signal.
    """
    return 0 if "::DEGRADED" in (answer or "") else 1


def load_gold(path: Optional[str]) -> Optional[dict[str, int]]:
    """Load a human gold map (answer_text -> 0/1), or None if no file given."""
    if not path or not os.path.exists(path):
        return None
    if path.endswith(".json"):
        with open(path) as fh:
            return {str(k): int(v) for k, v in json.load(fh).items()}
    with open(path, newline="") as fh:
        rows = [r for r in csv.reader(fh) if len(r) >= 2]
    return {str(r[0]): int(r[1]) for r in rows}


def gold_label(answer: str, gold_map: Optional[dict[str, int]]) -> int:
    """Human label if present for this answer, else the exact mock-world oracle."""
    if gold_map is not None and answer in gold_map:
        return int(gold_map[answer])
    return quality_label_from_answer(answer)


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
        return stats.binary_nll(z, y, temperature)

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
        brier = float(np.mean((p - y) ** 2))
        return {"ece": stats.expected_calibration_error(p, y, bins),
                "brier": brier}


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


# ---------------------------------------------------------------------------
# Offline judge distillation/evaluation pipeline
# ---------------------------------------------------------------------------
def judge_eval(config, prompts, seed=42, gold_map=None, groups=None):
    """Distil a local judge from a noisy 'LLM-judge' teacher; score vs GOLD.

    Builds a labelled (answer -> good?) dataset from the provider, splits
    train/cal/test BY PROMPT GROUP (no identical prompt/intent leaks across
    sides), trains the student on the TEACHER's (noisy) labels, fits scalar
    temperature T on the group-disjoint cal split (gold labels), and reports
    kappas + post-scaling calibration on the held-out test split. Gold is the
    exact mock oracle by default, or human labels if `gold_map` is provided.
    Non-mock providers must supply real gold labels.
    """
    import random

    provider_kind = getattr(config, "provider", "mock")
    if provider_kind != "mock" and gold_map is None:
        raise RuntimeError(
            f"_judge_eval requires explicit gold labels for provider {provider_kind!r}; "
            "refusing mock ::DEGRADED grading"
        )

    rng = random.Random(seed)
    provider = get_provider(config)
    embedder = get_embedder(config)
    small, large = config.small_model, config.large_model
    base_groups = list(groups) if groups is not None else [f"prompt:{p}" for p in prompts]
    if len(base_groups) != len(prompts):
        raise ValueError("groups must align with prompts")

    texts: list[str] = []
    gold: list[int] = []
    row_groups: list = []
    for p, grp in zip(prompts, base_groups):
        for model in (small, large):
            ans = provider.complete(ChatRequest(model=model, messages=[{"role": "user", "content": p}])).text
            texts.append(ans)
            if gold_map is not None and ans in gold_map:
                label = int(gold_map[ans])
            else:
                if provider_kind != "mock":
                    raise ValueError(
                        f"gold map is missing label for answer {ans!r} on provider {provider_kind!r}"
                    )
                label = gold_label(ans, gold_map)
            gold.append(label)
            row_groups.append(grp)
    if len(set(gold)) < 2:  # need both classes to train/evaluate meaningfully
        return None

    # noisy teacher = gold with ~12% label flips (simulates an imperfect LLM judge)
    teacher = [g if rng.random() > 0.12 else 1 - g for g in gold]

    train, cal, test = grouped_split_three(row_groups, labels=gold, seed=seed)

    # Small-n guard: a tiny/degenerate TEST split yields a meaningless kappa.
    if (len(test) < 20 or len({gold[i] for i in test}) < 2
            or len(train) == 0 or len({gold[i] for i in train}) < 2):
        return None

    judge = DistilledJudge(embedder, epochs=config.judge_epochs, lr=config.judge_lr, seed=seed)
    judge.train([texts[i] for i in train], [teacher[i] for i in train])  # student learns from TEACHER

    # Pre-scaling calibration on test (diagnostic baseline) and temperature fit on cal.
    calib_raw = judge.calibration([texts[i] for i in test], [gold[i] for i in test])
    temperature = judge.fit_temperature(
        [texts[i] for i in cal], [gold[i] for i in cal]
    ) if cal else 1.0

    student_test = [1 if judge.score(texts[i]) >= 0.5 else 0 for i in test]
    teacher_test = [teacher[i] for i in test]
    gold_test = [gold[i] for i in test]
    kappas = three_way_eval(student_test, teacher_test, gold_test)
    calib = judge.calibration([texts[i] for i in test], gold_test)

    # Split-conformal abstention at alpha=0.1: calibrate nonconformity on cal.
    alpha = 0.1
    if cal:
        cal_probs = judge.score_batch([texts[i] for i in cal])
        cal_scores = [1.0 - (p if gold[i] == 1 else 1.0 - p)
                      for p, i in zip(cal_probs, cal)]
        q_hat = conformal_quantile(cal_scores, alpha=alpha)
    else:
        q_hat = 1.0
    test_probs = judge.score_batch([texts[i] for i in test])
    conformal = conformal_eval(test_probs, gold_test, q_hat, alpha=alpha)
    return {
        **kappas,
        "calibration": calib,
        "calibration_raw": calib_raw,
        "temperature": round(float(temperature), 4),
        "conformal": conformal,
        "n_train": len(train),
        "n_cal": len(cal),
        "n_test": len(test),
        "n_train_groups": len({row_groups[i] for i in train}),
        "n_cal_groups": len({row_groups[i] for i in cal}),
        "n_test_groups": len({row_groups[i] for i in test}),
    }
