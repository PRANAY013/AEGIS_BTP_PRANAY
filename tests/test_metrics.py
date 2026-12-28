"""Unit tests for aegis.metrics — tiered KPI aggregation with CIs."""
from __future__ import annotations

import os

import pytest

from aegis.config import AegisConfig
from aegis.eval_plane_a import replay_decision_layer
from aegis.eval_plane_b import false_hit_eval, quality_eval
from aegis.metrics import _wilson_ci, compute_kpis
from aegis.schema import KIND_LLM, OUTCOME_FAIL, Span, Trace
from aegis.store import TraceStore


def _store(tmp_path, name):
    return TraceStore(os.path.join(str(tmp_path), name))


def _llm(trace_id, sid, ekey, emb, ts):
    return Span(span_id=sid, trace_id=trace_id, kind=KIND_LLM, model="mock-large",
                exact_key=ekey, embedding=emb, cost=1.0, latency_ms=800.0, ts=ts)


def test_compute_kpis_structure_and_positive_savings(tmp_path):
    cfg = AegisConfig()
    # baseline: no-cache, all-large, distinct requests
    base = _store(tmp_path, "base.sqlite")
    base.add_trace(Trace(trace_id="b", session_id="s", agent_id="a"))
    for i in range(4):
        base.add_span(_llm("b", f"b{i}", f"e{i}", [1.0, 0.0], ts=float(i)))

    # treatment: repeats -> genuine duplication AEGIS can serve for free
    treat = _store(tmp_path, "treat.sqlite")
    treat.add_trace(Trace(trace_id="t", session_id="s", agent_id="a"))
    treat.add_span(_llm("t", "A", "k1", [1.0, 0.0], ts=1.0))
    treat.add_span(_llm("t", "B", "k1", [1.0, 0.0], ts=2.0))
    treat.add_span(_llm("t", "C", "k2", [0.0, 1.0], ts=3.0))
    treat.add_span(_llm("t", "D", "k2", [0.0, 1.0], ts=4.0))

    plane_a = replay_decision_layer(treat, cfg)
    quality = quality_eval(["question number 0", "question number 1"], cfg)
    fh = false_hit_eval([("hello world prompt", "hello world prompt", True)], cfg)

    report = compute_kpis(base, treat, plane_a=plane_a, quality=quality,
                          false_hit=fh, config=cfg)

    # tiered structure present
    for key in ("headline", "diagnostic", "mechanism", "meta"):
        assert key in report
    # headline savings are real and positive
    assert report["headline"]["cost_saved_pct"]["value"] > 0.0
    assert report["headline"]["cache_hit_rate"]["value"] > 0.0
    assert "false_hit_rate" in report["headline"]
    # false-hit rate now ships a Wilson CI over the served hits
    assert "lo" in report["headline"]["false_hit_rate"]
    assert "hi" in report["headline"]["false_hit_rate"]
    assert "downroute_quality_delta" in report["headline"]
    assert "latency" in report["headline"]
    assert report["headline"]["latency"]["modeled"] is True
    # Holm-Bonferroni significance block over the available paired hypotheses
    sig = report["headline"]["significance"]
    assert sig["method"] == "holm-bonferroni"
    assert len(sig["pvalues"]) == len(sig["rejected"]) == len(sig["metrics"])
    assert len(sig["metrics"]) > 2  # full family, not just cost + quality
    assert {"cost_saved_abs", "cache_hit_rate", "latency_delta",
            "downroute_quality_delta", "false_hit_rate"} <= set(sig["metrics"])
    assert all(p >= 1e-4 for p in sig["pvalues"])  # pseudo-p floored, never 0.0
    # meta bookkeeping
    assert report["meta"]["n_treatment_traces"] == 1
    assert report["meta"]["n_baseline_traces"] == 1
    # pre-registration hash present
    assert report["meta"]["prereg"]["primary_kpi"] == "cost_saved_pct"
    assert len(report["meta"]["prereg_sha256"]) == 64


def test_compute_kpis_mechanism_tier_from_meta(tmp_path):
    cfg = AegisConfig()
    base = _store(tmp_path, "mb.sqlite")
    treat = _store(tmp_path, "mt.sqlite")

    # injected-failure trace: use the generator's REAL label key `injected_failures`
    # (a non-empty list) so this test guards the actual pipeline contract.
    treat.add_trace(Trace(trace_id="f", session_id="s", agent_id="a",
                          outcome=OUTCOME_FAIL, meta={"injected_failures": ["loop"]}))
    treat.add_span(_llm("f", "f1", "kf", [1.0, 0.0], ts=1.0))
    # planted duplicate: two traces share a dup_group AND the same exact_key.
    treat.add_trace(Trace(trace_id="d1", session_id="s", agent_id="a",
                          meta={"dup_group": 3}))
    treat.add_span(_llm("d1", "d1a", "dup", [0.0, 1.0], ts=1.0))
    treat.add_trace(Trace(trace_id="d2", session_id="s", agent_id="a",
                          meta={"dup_group": 3}))
    treat.add_span(_llm("d2", "d2a", "dup", [0.0, 1.0], ts=1.0))

    report = compute_kpis(base, treat, config=cfg)
    mech = report["mechanism"]
    assert mech  # non-empty because meta labels exist
    assert mech["injected_failure"]["recall"] == 1.0
    assert mech["duplication_recovery"] == 1.0


def test_false_hit_wilson_uses_raw_integer_counts(tmp_path):
    cfg = AegisConfig()
    base = _store(tmp_path, "fb.sqlite")
    treat = _store(tmp_path, "ft.sqlite")
    # Float rates round to a different reconstructed count than the raw ints.
    false_hit = {
        "n": 3,
        "hits": 2,
        "false_hits_count": 1,
        "hit_rate": 1.0 / 3.0,
        "false_hit_rate": 0.5,
        "false_hits": ["x"],
    }
    report = compute_kpis(base, treat, false_hit=false_hit, config=cfg)
    fh = report["headline"]["false_hit_rate"]
    assert fh["hits"] == 2
    assert fh["false_hits"] == 1
    lo, hi = _wilson_ci(1, 2)
    assert fh["lo"] == pytest.approx(lo, abs=1e-4)
    assert fh["hi"] == pytest.approx(hi, abs=1e-4)


def test_compute_kpis_judge_split(tmp_path):
    cfg = AegisConfig()
    base = _store(tmp_path, "jb.sqlite")
    treat = _store(tmp_path, "jt.sqlite")
    gw = {"judge": {"kappa_student_gold": 0.82, "kappa_student_teacher": 0.9,
                    "kappa_teacher_gold": 0.85, "calibration": {"ece": 0.05, "brier": 0.1}}}
    report = compute_kpis(base, treat, gateway_metrics=gw, config=cfg)
    # the distilled judge is DIAGNOSTIC-only now (tautological on the mock),
    # never a headline result.
    assert "judge_student_vs_gold" not in report["headline"]
    assert report["diagnostic"]["judge_student_vs_gold"] == 0.82
    assert report["diagnostic"]["student_vs_teacher_kappa"] == 0.9
    assert "judge_disclosure" in report["diagnostic"]
