"""Unit tests for aegis.eval_plane_a — free, deterministic replay + safety."""
from __future__ import annotations

import os

from aegis.config import AegisConfig
from aegis.eval_plane_a import harness_regression, replay_decision_layer, safety_invariants
from aegis.schema import (
    FLAG_LOOP,
    KIND_LLM,
    KIND_TOOL,
    OUTCOME_FAIL,
    OUTCOME_OK,
    Span,
    Trace,
)
from aegis.store import TraceStore


def _store(tmp_path, name):
    return TraceStore(os.path.join(str(tmp_path), name))


def _llm_span(trace_id, sid, ekey, emb, ts, cost=1.0, latency=800.0):
    return Span(span_id=sid, trace_id=trace_id, kind=KIND_LLM, model="mock-large",
                exact_key=ekey, embedding=emb, cost=cost, latency_ms=latency, ts=ts)


def test_replay_decision_layer_exact_and_semantic(tmp_path):
    st = _store(tmp_path, "replay.sqlite")
    st.add_trace(Trace(trace_id="t1", session_id="s", agent_id="a"))
    st.add_span(_llm_span("t1", "A", "k1", [1.0, 0.0], ts=1.0))  # miss
    st.add_span(_llm_span("t1", "B", "k1", [1.0, 0.0], ts=2.0))  # exact hit
    st.add_span(_llm_span("t1", "C", "k2", [0.0, 1.0], ts=3.0))  # miss
    st.add_span(_llm_span("t1", "D", "k3", [1.0, 0.0], ts=4.0))  # semantic hit (== A)

    r = replay_decision_layer(st, AegisConfig())
    assert r["n"] == 4
    assert r["exact_hit_rate"] == 0.25
    assert r["semantic_hit_rate"] == 0.25
    assert r["baseline_cost"] == 4.0
    assert r["aegis_cost"] == 2.0
    assert r["cost_saved"] == 2.0
    assert r["cost_saved_pct"] == 50.0
    assert r["per_request_baseline_cost"] == [1.0, 1.0, 1.0, 1.0]
    assert r["per_request_aegis_cost"] == [1.0, 0.0, 1.0, 0.0]


def test_replay_uses_measured_decision_overhead(tmp_path):
    from aegis.schema import Decision

    st = _store(tmp_path, "measured.sqlite")
    st.add_trace(Trace(trace_id="t1", session_id="s", agent_id="a"))
    st.add_span(_llm_span("t1", "A", "k1", [1.0, 0.0], ts=1.0))  # miss
    st.add_span(_llm_span("t1", "B", "k1", [1.0, 0.0], ts=2.0))  # exact hit
    st.add_span(_llm_span("t1", "C", "k2", [0.0, 1.0], ts=3.0))  # miss
    st.add_span(_llm_span("t1", "D", "k3", [1.0, 0.0], ts=4.0))  # semantic hit
    for sid, cog in (("A", 2.0), ("B", 3.0), ("C", 4.0), ("D", 5.0)):
        st.add_decision(Decision(span_id=sid, trace_id="t1",
                                 cognitive_latency_ms=cog))

    r = replay_decision_layer(st, AegisConfig())
    assert r["per_request_overhead_ms"] == [2.0, 3.0, 4.0, 5.0]
    assert r["overhead_source_counts"]["measured_decision"] == 4
    assert r["overhead_mean_ms"] == 3.5
    # hit latency is the measured overhead; miss pays base + measured overhead
    assert r["per_request_aegis_latency"] == [800.0 + 2.0, 3.0, 800.0 + 4.0, 5.0]
    assert r["break_even_hit_rate"] == 3.5 / 800.0


def test_replay_fallback_median_then_timed_embed(tmp_path):
    from aegis.schema import Decision

    st = _store(tmp_path, "fallback.sqlite")
    st.add_trace(Trace(trace_id="t1", session_id="s", agent_id="a"))
    st.add_span(_llm_span("t1", "A", "k1", [1.0, 0.0], ts=1.0))
    st.add_span(_llm_span("t1", "B", "k1", [1.0, 0.0], ts=2.0))
    st.add_decision(Decision(span_id="A", trace_id="t1", cognitive_latency_ms=6.0))
    r = replay_decision_layer(st, AegisConfig())
    assert r["per_request_overhead_ms"] == [6.0, 6.0]  # B uses median fallback
    assert r["overhead_source_counts"]["fallback_median"] == 1

    st2 = _store(tmp_path, "fallback2.sqlite")
    st2.add_trace(Trace(trace_id="t1", session_id="s", agent_id="a"))
    st2.add_span(_llm_span("t1", "A", "k1", [1.0, 0.0], ts=1.0))
    r2 = replay_decision_layer(st2, AegisConfig())
    assert r2["overhead_source_counts"]["fallback_timed_embed"] == 1
    assert r2["per_request_overhead_ms"][0] >= 0.0


def test_replay_empty_store(tmp_path):
    st = _store(tmp_path, "empty.sqlite")
    r = replay_decision_layer(st, AegisConfig())
    assert r["n"] == 0 and r["cost_saved_pct"] == 0.0


def test_safety_invariants_counts_and_pass_rate(tmp_path):
    st = _store(tmp_path, "safety.sqlite")
    # clean trace
    st.add_trace(Trace(trace_id="ok", session_id="s", agent_id="a", outcome=OUTCOME_OK))
    st.add_span(Span(span_id="ok1", trace_id="ok", kind=KIND_LLM, ts=1.0))
    # looping trace
    st.add_trace(Trace(trace_id="loop", session_id="s", agent_id="a", outcome=OUTCOME_OK))
    st.add_span(Span(span_id="lp1", trace_id="loop", kind=KIND_LLM, ts=1.0, flags=[FLAG_LOOP]))
    # failed trace (non-termination via outcome)
    st.add_trace(Trace(trace_id="fail", session_id="s", agent_id="a", outcome=OUTCOME_FAIL))
    st.add_span(Span(span_id="f1", trace_id="fail", kind=KIND_TOOL, tool_name="x", ts=1.0))

    r = safety_invariants(st)
    assert r["n_traces"] == 3
    assert r["loop"] == 1
    assert r["non_terminate"] == 1
    assert r["pass_rate"] == 1 / 3


def test_harness_regression_detects_trajectory_change(tmp_path):
    a = _store(tmp_path, "runa.sqlite")
    b = _store(tmp_path, "runb.sqlite")
    for st in (a, b):
        st.add_trace(Trace(trace_id="t1", session_id="s", agent_id="a"))
        st.add_span(Span(span_id="s1", trace_id="t1", kind=KIND_LLM, model="mock-large", ts=1.0))
    # identical second trace in a; divergent in b (extra tool step)
    a.add_trace(Trace(trace_id="t2", session_id="s", agent_id="a"))
    a.add_span(Span(span_id="a2", trace_id="t2", kind=KIND_LLM, model="mock-large", ts=1.0))
    b.add_trace(Trace(trace_id="t2", session_id="s", agent_id="a"))
    b.add_span(Span(span_id="b2", trace_id="t2", kind=KIND_LLM, model="mock-large", ts=1.0))
    b.add_span(Span(span_id="b3", trace_id="t2", kind=KIND_TOOL, tool_name="search", ts=2.0))

    r = harness_regression(a, b, tolerance=0.0)
    assert r["n_compared"] == 2
    assert r["n_regressed"] == 1
    assert r["regressions"] == ["t2"]


def test_harness_regression_no_change(tmp_path):
    a = _store(tmp_path, "ra.sqlite")
    b = _store(tmp_path, "rb.sqlite")
    for st in (a, b):
        st.add_trace(Trace(trace_id="t1", session_id="s", agent_id="a"))
        st.add_span(Span(span_id="x1", trace_id="t1", kind=KIND_LLM, model="mock-large", ts=1.0))
    r = harness_regression(a, b)
    assert r["n_regressed"] == 0
