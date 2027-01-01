"""Unit tests for aegis.judge — distilled logistic-regression quality scorer."""
from __future__ import annotations

import numpy as np

from aegis.config import AegisConfig
from aegis.embeddings import get_embedder
from aegis.metrics import binary_nll
from aegis.judge import (
    DistilledJudge,
    conformal_eval,
    conformal_prediction_set,
    conformal_quantile,
    quality_label_from_answer,
    three_way_eval,
)


def _judge():
    cfg = AegisConfig()
    return DistilledJudge(get_embedder(cfg), epochs=300, lr=0.5)


def _separable_data():
    pos = [f"excellent correct precise answer sample {i}" for i in range(20)]
    neg = [f"broken wrong garbage nonsense failure {i}" for i in range(20)]
    texts = pos + neg
    labels = [1] * len(pos) + [0] * len(neg)
    return texts, labels


def test_quality_label_from_answer():
    assert quality_label_from_answer("ANS::abc123") == 1
    assert quality_label_from_answer("ANS::abc123::DEGRADED") == 0
    assert quality_label_from_answer("") == 1


def test_judge_reaches_high_train_accuracy_on_separable_data():
    texts, labels = _separable_data()
    judge = _judge().train(texts, labels)
    preds = [1 if p >= 0.5 else 0 for p in judge.score_batch(texts)]
    acc = sum(int(a == b) for a, b in zip(preds, labels)) / len(labels)
    assert acc >= 0.9


def test_judge_training_is_deterministic():
    texts, labels = _separable_data()
    j1 = _judge().train(texts, labels)
    j2 = _judge().train(texts, labels)
    assert j1.score_batch(texts) == j2.score_batch(texts)


def test_calibration_returns_finite_in_unit_interval():
    texts, labels = _separable_data()
    judge = _judge().train(texts, labels)
    cal = judge.calibration(texts, labels)
    assert 0.0 <= cal["ece"] <= 1.0
    assert 0.0 <= cal["brier"] <= 1.0


def test_three_way_eval_identical_arrays():
    r = three_way_eval([1, 0, 1, 1], [1, 0, 1, 1], [1, 0, 1, 1])
    assert r["kappa_student_gold"] == 1.0
    assert r["kappa_teacher_gold"] == 1.0
    assert r["kappa_student_teacher"] == 1.0


def test_score_is_probability():
    judge = _judge()
    p = judge.score("anything")
    assert 0.0 <= p <= 1.0


def test_temperature_scaling_reduces_calibration_nll():
    texts, labels = _separable_data()
    judge = _judge().train(texts, labels)
    # Calibration split with label noise -> saturated T=1 logits are overconfident.
    cal_texts = texts[:20] + texts[20:40]
    cal_labels = [1] * 20 + [0] * 20
    cal_labels[0:2] = [0, 0]
    cal_labels[20:22] = [1, 1]
    cal_labels[2:4] = [0, 0]
    cal_labels[22:24] = [1, 1]
    x = np.asarray(judge.embedder.embed_batch(cal_texts), dtype=float)
    z = x @ judge.w + judge.b
    y = np.asarray(cal_labels, dtype=float)
    nll_before = binary_nll(z, y, 1.0)
    T = judge.fit_temperature(cal_texts, cal_labels)
    assert T > 0.0
    assert judge.temperature == T
    assert binary_nll(z, y, T) <= nll_before + 1e-9
    # Degenerate one-class calibration keeps T=1 (no spurious scaling).
    judge.fit_temperature(cal_texts, [1] * len(cal_texts))
    assert judge.temperature == 1.0


def test_conformal_quantile_and_prediction_sets():
    q = conformal_quantile([0.1, 0.2, 0.3, 0.4], alpha=0.2)
    assert q == 0.4  # ceil((4+1)*0.8)=4 -> 4th score
    assert conformal_prediction_set(0.9, 0.6) == (1,)
    assert conformal_prediction_set(0.1, 0.6) == (0,)
    assert conformal_prediction_set(0.5, 0.6) == (0, 1)  # ambiguous -> abstain
    assert conformal_prediction_set(0.5, q_hat=0.4) == ()  # empty -> abstain
    res = conformal_eval([0.9, 0.5, 0.1], [1, 0, 0], q_hat=0.6, alpha=0.1)
    assert res["n"] == 3
    assert 0.0 <= res["coverage"] <= 1.0
    assert res["abstain_rate"] == 1 / 3
    assert res["mean_set_size"] == (1 + 2 + 1) / 3
