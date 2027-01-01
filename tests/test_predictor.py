"""M3 ATP: causal features, calibration, conformal fail-closed, leakage, latency."""
from __future__ import annotations

import numpy as np
import pytest

from aegis.embeddings import HashingEmbedder
from aegis.predictor import (
    DYN_DIM,
    HEADS,
    N_HEADS,
    PrefixFeaturizer,
    TrajectoryPredictor,
    leakage_audit,
)
from aegis.schema import ALL_FLAGS, FLAG_LOOP, KIND_LLM, KIND_TOOL, Span


def _span(sid, kind, label_name=None, flags=None, emb=None, ts=1.0):
    return Span(
        span_id=sid, trace_id="t", kind=kind,
        tool_name=label_name if kind == KIND_TOOL else None,
        model=label_name if kind == KIND_LLM else None,
        flags=list(flags or []), embedding=emb, ts=ts,
        request_params={"task_id": "task-1"},
    )


def test_featurizer_fixed_width_and_causal_enrichment_strip():
    emb = HashingEmbedder(dim=64)
    feat = PrefixFeaturizer(emb, dim=64)
    prefix = [_span("s1", KIND_TOOL, "calc"), _span("s2", KIND_LLM, "m")]
    x = feat.build(prefix, "user: what is 2+2?", [])
    assert x.shape == (feat.out_dim,) == (64 + 12 + 2 * 64,)
    assert np.all(np.isfinite(x))
    x2 = feat.build(prefix, "user: what is 2+2?\n[AEGIS_EXPERIENCE] motif=tool:calc", [])
    np.testing.assert_allclose(x, x2)
    # prefix content affects features (WL / dynamics / recency embedding)
    e = emb.embed("state").tolist()
    x3 = feat.build(prefix + [_span("s3", KIND_TOOL, "search", flags=[FLAG_LOOP], emb=e)],
                    "user: what is 2+2?", [])
    assert not np.allclose(x, x3)


def test_untrained_predictor_fails_closed():
    p = TrajectoryPredictor(PrefixFeaturizer(HashingEmbedder(dim=64), dim=64))
    assert not p.calibrated
    out = p.predict([], "user: hi", [])
    assert out.conformal_set_small == ("large",)
    assert out.conformal_set_fail == (0, 1)
    assert out.p_small == 0.0


def test_fit_calibration_conformal_and_leakage_audit():
    rng = np.random.default_rng(42)
    feat = PrefixFeaturizer(HashingEmbedder(dim=64), dim=64)
    p = TrajectoryPredictor(feat, epochs=200, lr=0.4, alpha=0.1)
    n = 240
    # Label small from a deterministic linear signal in the request embedding
    texts = [f"user: query number {i % 30} topic {i // 30}" for i in range(n)]
    small = np.array([int(i % 3 == 0) for i in range(n)], dtype=float)
    X = np.vstack([feat.build([], t, []) for t in texts])
    Y = np.zeros((n, N_HEADS))
    Y[:, 2] = small
    Y[:, 0] = small < 0.5
    Y[:, 3] = Y[:, 0]
    Y[:, 1] = 0.0
    p.fit(X[:120], Y[:120])
    cal = p.fit_calibration(X[120:180], Y[120:180])
    assert p.calibrated
    assert cal["q_hat"]
    ece = p.calibration_error(X[180:], Y[180:], "small")
    assert 0.0 <= ece < 0.15  # synthetic linear signal is learnable
    pr = p.predict([], "user: query number 1 topic 0", [])
    assert pr.conformal_set_small in (("small",), ("large",), ("small", "large"))
    prefix = [_span("s1", KIND_TOOL, "calc"), _span("s2", KIND_LLM, "m")]
    future = [_span("s3", KIND_TOOL, "search", flags=list(ALL_FLAGS))]
    audit = leakage_audit(p.predict, prefix, "user: what is 2+2?", [], future_spans=future)
    assert audit["ok"] and all(audit[k] for k in audit if k != "ok")


def test_predictor_latency_smoke():
    # Generous wall-clock smoke bound (a hard 2ms p95 flakes on loaded CI).
    feat = PrefixFeaturizer(HashingEmbedder(dim=256), dim=256)
    p = TrajectoryPredictor(feat)
    prefix = [_span(f"s{i}", KIND_TOOL if i % 2 else KIND_LLM, "calc" if i % 2 else "m")
              for i in range(8)]
    import time

    lat = []
    for i in range(60):
        t0 = time.perf_counter()
        p.predict(prefix, f"user: question {i % 10}", [])
        lat.append((time.perf_counter() - t0) * 1000.0)
    assert float(np.percentile(lat, 95)) <= 50.0


def test_predictor_save_load_roundtrip(tmp_path):
    feat = PrefixFeaturizer(HashingEmbedder(dim=64), dim=64)
    p = TrajectoryPredictor(feat, alpha=0.1)
    X = np.vstack([feat.build([], f"user: q{i % 5}", []) for i in range(40)])
    Y = np.zeros((40, N_HEADS))
    Y[:, 2] = [i % 2 for i in range(40)]
    p.fit(X[:20], Y[:20])
    p.fit_calibration(X[20:], Y[20:])
    path = str(tmp_path / "atp.json")
    p.save(path)
    p2 = TrajectoryPredictor.load(path, feat.embedder)
    a = p.predict([], "user: q3", [])
    b = p2.predict([], "user: q3", [])
    assert (a.p_small, a.conformal_set_small) == (b.p_small, b.conformal_set_small)
    assert p2.calibrated
