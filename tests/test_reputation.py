"""Reputation tiers + probation quarantine / GER fail-closed regressions."""
from __future__ import annotations

import pytest

import aegis.policy as policy_mod
from aegis.config import AegisConfig
from aegis.embeddings import HashingEmbedder
from aegis.experience import ContrastiveLesson, ExperienceStore
from aegis.gateway import Gateway
from aegis.m3_fit import build_experience_from_store
from aegis.normalize import toolset_fingerprint
from aegis.providers import ChatResponse
from aegis.reputation import (
    PROBATION,
    STANDARD,
    TRUSTED,
    agent_tier_for_store,
    evaluate_agent_tier,
)
from aegis.schema import (
    FLAG_HALLUCINATED_TOOL,
    KIND_LLM,
    KIND_TOOL,
    OUTCOME_FAIL,
    OUTCOME_OK,
    ROUTE_LARGE,
    Decision,
    Span,
    Trace,
)
from aegis.store import TraceStore


def _rec(outcome=OUTCOME_OK, flags=()):
    return {"outcome": outcome, "flags": list(flags)}


def _lesson():
    return ContrastiveLesson(
        lesson_id="lesson_abc", namespace="default",
        toolset_fingerprint=toolset_fingerprint([]), schema_version=2,
        motif=("tool:calc", "tool:search"), positive_action="tool:calc",
        negative_action="tool:search", support_pos=4, support_pos_success=4,
        support_neg=2, support_neg_success=0, lcb=0.61,
        source_task_id="old_task", completed_at=1.0,
        compiled_text="[AEGIS_EXPERIENCE] a+=tool:calc a-=tool:search sup=4/4:2/0 lcb=0.61",
    )


def _add_span_trace(st, tid, *, outcome=OUTCOME_OK, agent="a1", ended=10.0,
                    labels=("tool:calc", "tool:search")):
    st.add_trace(Trace(trace_id=tid, session_id="s1", agent_id=agent,
                       started_at=ended - 1.0, ended_at=ended,
                       outcome=outcome))
    for i, label in enumerate(labels):
        kind = KIND_TOOL if label.startswith("tool:") else KIND_LLM
        st.add_span(Span(
            span_id=f"{tid}_{i}", trace_id=tid, kind=kind,
            tool_name=label.split(":", 1)[1] if kind == KIND_TOOL else None,
            model=label.split(":", 1)[1] if kind == KIND_LLM else None,
            step_idx=i, ts=ended - 0.5 + i * 1e-3,
            request_params={"toolset_fingerprint": toolset_fingerprint([])},
        ))


def _bad_history(st, agent="bad", count=6, end_base=100.0):
    for i in range(count):
        st.add_trace(Trace(trace_id=f"bad{i}", session_id="s1", agent_id=agent,
                           started_at=end_base + i * 10,
                           ended_at=end_base + 1 + i * 10,
                           outcome=OUTCOME_FAIL))
        st.add_span(Span(span_id=f"bad{i}_0", trace_id=f"bad{i}",
                         kind=KIND_LLM, model="large", ts=end_base + i * 10))


class _Provider:
    def __init__(self):
        self.requests = []

    def complete(self, request):
        self.requests.append(request)
        return ChatResponse(text="ok", model=request.model, cost=0.01,
                            latency_ms=1.0)


def test_evaluate_agent_tier_thresholds():
    assert evaluate_agent_tier([]).tier == STANDARD
    assert evaluate_agent_tier([]).reason == "no_history"

    clean8 = [_rec() for _ in range(8)]
    t = evaluate_agent_tier(clean8)
    assert t.tier == TRUSTED and t.reason == "trusted" and t.lcb >= 0.65

    seven_of_eight = [_rec()] * 7 + [_rec(OUTCOME_FAIL)]
    assert evaluate_agent_tier(seven_of_eight).tier == STANDARD

    failing = [_rec()] * 2 + [_rec(OUTCOME_FAIL)] * 3
    t = evaluate_agent_tier(failing)
    assert t.tier == PROBATION and t.reason == "low_success_rate"

    # A security flag in the recent window triggers immediate probation.
    t = evaluate_agent_tier(clean8 + [_rec(OUTCOME_OK, [FLAG_HALLUCINATED_TOOL])])
    assert t.tier == PROBATION and t.reason == "security_flag"
    assert t.security_events == 1


def test_agent_tier_for_store_is_causal(tmp_path):
    st = TraceStore(str(tmp_path / "t.sqlite"))
    for i in range(8):
        _add_span_trace(st, f"ok{i}", outcome=OUTCOME_OK, ended=float(i + 1),
                        labels=("llm:large",))
    assert agent_tier_for_store(st, "a1").tier == TRUSTED
    # Strictly causal: only traces ending before t=5 count (4 of 8).
    assert agent_tier_for_store(st, "a1", before=5.0).tier == STANDARD


def test_probation_agent_blocked_from_ger_and_forced_large(tmp_path):
    st = TraceStore(str(tmp_path / "p.sqlite"))
    _bad_history(st)
    _add_span_trace(st, "target", outcome=OUTCOME_OK, agent="bad", ended=500.0)
    assert agent_tier_for_store(st, "bad").tier == PROBATION

    # Probation traces never enter GER (no quota charged).
    exp = ExperienceStore()
    assert exp.ingest_trace(st, "target", now=502.0) == []
    assert exp._ingested_users == {}

    cfg = AegisConfig(db_path=str(tmp_path / "p2.sqlite"),
                      default_cache_mode="off", large_model="large",
                      small_model="small")
    gst = TraceStore(cfg.db_path)
    _bad_history(gst)
    prov = _Provider()
    gw = Gateway(cfg, gst, provider=prov)
    exp2 = ExperienceStore(embedder=HashingEmbedder(dim=256))
    exp2._lessons.append(_lesson())
    gw.experience = exp2
    msgs = [{"role": "user", "content": "what next?"}]
    r = gw.chat(msgs, trace_id="t", session_id="s1", agent_id="bad",
                requested_model="small")
    assert r.agent_tier == PROBATION
    assert r.route_chosen == ROUTE_LARGE
    assert r.response.model == "large"
    assert r.ger_lesson_ids == [] and r.ger_lessons == []
    assert prov.requests[0].messages == msgs


def test_tier_lookup_error_fails_closed(tmp_path, monkeypatch):
    st = TraceStore(str(tmp_path / "err.sqlite"))
    _add_span_trace(st, "target", outcome=OUTCOME_OK, agent="a1", ended=10.0)
    # Without the error this trace would be admissible.
    assert ExperienceStore()._admit(
        st.get_trace("target"), st.spans_for("target"), "default"
    )[0] is True

    def boom(*_a, **_k):
        raise RuntimeError("tier store unavailable")

    monkeypatch.setattr(policy_mod, "agent_tier_for_store", boom)
    exp = ExperienceStore()
    assert exp.ingest_trace(st, "target", now=11.0) == []
    assert exp._ingested_users == {}
    res = build_experience_from_store(st)
    assert res["admitted_traces"] == 0
    assert res["rejected"].get("agent_probation") == 1


def test_previously_enriched_decision_blocks_admission(tmp_path, monkeypatch):
    def make_store(name, enriched):
        st = TraceStore(str(tmp_path / name))
        _add_span_trace(st, "target", outcome=OUTCOME_OK, agent="a1", ended=10.0)
        if enriched:
            st.add_decision(Decision(span_id="target_0", trace_id="target",
                                     ger_lesson_ids=["lesson_abc"]))
        return st

    # Control: identical trace without a GER-consuming decision is admitted.
    clean_st = make_store("clean.sqlite", enriched=False)
    clean_exp = ExperienceStore()
    clean_exp.ingest_trace(clean_st, "target", now=11.0)
    assert clean_exp._ingested_users == {("default", "a1"): 1}

    # Enriched trace is rejected and consumes no quota.
    enriched_st = make_store("enriched.sqlite", enriched=True)
    assert ExperienceStore()._previously_enriched(
        enriched_st, enriched_st.spans_for("target")) is True
    exp = ExperienceStore()
    assert exp.ingest_trace(enriched_st, "target", now=11.0) == []
    assert exp._ingested_users == {}

    # Store error during provenance lookup fails closed (blocks admission).
    err_st = make_store("err.sqlite", enriched=False)

    def boom(*_a, **_k):
        raise RuntimeError("decision lookup failed")

    monkeypatch.setattr(err_st, "decision_for", boom)
    assert ExperienceStore()._previously_enriched(
        err_st, err_st.spans_for("target")) is True
    exp2 = ExperienceStore()
    assert exp2.ingest_trace(err_st, "target", now=11.0) == []
    assert exp2._ingested_users == {}


def test_build_experience_reports_distinct_lesson_count(tmp_path):
    st = TraceStore(str(tmp_path / "lessons.sqlite"))
    # Two contrastive traces produce at least one lesson; the reported count
    # must equal the distinct lessons held, not per-ingest upsert returns.
    _add_span_trace(st, "good", outcome=OUTCOME_OK, ended=10.0,
                    labels=("tool:calc", "tool:search", "tool:calc", "llm:final"))
    _add_span_trace(st, "bad", outcome=OUTCOME_FAIL, ended=20.0,
                    labels=("tool:calc", "tool:search", "tool:search", "llm:final"))
    out = build_experience_from_store(st)
    assert out["lessons"] == len(out["experience"].lessons)
    assert out["lessons"] >= 1
