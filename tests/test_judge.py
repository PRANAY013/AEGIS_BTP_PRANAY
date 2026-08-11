"""Unit tests for aegis.judge — distilled logistic-regression quality scorer."""
from __future__ import annotations

from aegis.config import AegisConfig
from aegis.embeddings import get_embedder
from aegis.judge import DistilledJudge, quality_label_from_answer, three_way_eval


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
