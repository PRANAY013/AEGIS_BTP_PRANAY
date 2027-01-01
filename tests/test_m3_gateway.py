"""M3 end-to-end gateway integration + leakage/latency gates."""
from __future__ import annotations

import dataclasses
import os

import numpy as np
import pytest

from aegis.config import AegisConfig
from aegis.embeddings import HashingEmbedder
from aegis.experience import MAX_LESSON_TOKENS, ContrastiveLesson, ExperienceStore
from aegis.gateway import Gateway, _enriched_call
from aegis.workload import MockAgent, run_workload
from aegis.cache import request_fingerprint, toolset_fingerprint
from aegis.policy import ConformalATPRouter, Policy, PolicyEngine
from aegis.predictor import PrefixFeaturizer, TrajectoryPredictor, leakage_audit
from aegis.providers import ChatRequest, ChatResponse
from aegis.schema import (
    ACTION_CACHE_ELIGIBLE,
    ACTION_ENRICH,
    KIND_TOOL,
    ROUTE_LARGE,
    ROUTE_SMALL,
    Span,
)
from aegis.store import TraceStore
from aegis.workload import generate_tier_b

from aegis.predictor import fit_and_evaluate_atp


def _calibrated_predictor():
    feat = PrefixFeaturizer(HashingEmbedder(dim=64), dim=64)
    p = TrajectoryPredictor(feat, epochs=200, lr=0.4, alpha=0.1)
    n = 80
    X = np.vstack([feat.build([], f"user: q{i % 8}", []) for i in range(n)])
    Y = np.zeros((n, 4))
    Y[:, 2] = [i % 2 for i in range(n)]
    p.fit(X[:40], Y[:40])
    p.fit_calibration(X[40:], Y[40:])
    assert p.calibrated
    return p


class _RecordingProvider:
    def __init__(self, tag="rec"):
        self.tag = tag
        self.requests = []

    def complete(self, request):
        self.requests.append(request)
        return ChatResponse(text=self.tag, model=request.model, cost=0.01, latency_ms=1.0)


def _lesson(namespace="default", fp=None):
    if fp is None:
        fp = toolset_fingerprint([])
    return ContrastiveLesson(
        lesson_id="lesson_abc", namespace=namespace, toolset_fingerprint=fp,
        schema_version=2, motif=("tool:calc", "tool:search"),
        positive_action="tool:calc", negative_action="tool:search",
        support_pos=4, support_pos_success=4, support_neg=2, support_neg_success=0,
        lcb=0.61, source_task_id="old_task", completed_at=1.0,
        compiled_text="[AEGIS_EXPERIENCE] a+=tool:calc a-=tool:search sup=4/4:2/0 lcb=0.61",
    )


def test_atp_conformal_uncalibrated_fails_closed(tmp_path):
    cfg = AegisConfig(db_path=str(tmp_path / "u.sqlite"),
                      router="atp_conformal", default_cache_mode="off")
    st = TraceStore(cfg.db_path)
    gw = Gateway(cfg, st)
    r = gw.chat([{"role": "user", "content": "hi"}], trace_id="t",
                session_id="s", agent_id="a")
    assert r.route_chosen == ROUTE_LARGE
    dec = st.decision_for(r.span_id)
    assert dec.atp_conformal_set == ["large"]
    assert dec.atp_small_prob is None
    assert r.stage_latency_ms["atp_ms"] == 0.0


def test_atp_conformal_records_decision_fields(tmp_path):
    p = _calibrated_predictor()
    path = str(tmp_path / "atp.json")
    p.save(path)
    cfg = AegisConfig(db_path=str(tmp_path / "c.sqlite"), router="atp_conformal",
                      atp_model_path=path, default_cache_mode="off")
    st = TraceStore(cfg.db_path)
    gw = Gateway(cfg, st)
    r = gw.chat([{"role": "user", "content": "hi"}], trace_id="t",
                session_id="s", agent_id="a")
    assert r.stage_latency_ms["atp_ms"] > 0.0
    dec = st.decision_for(r.span_id)
    assert dec.atp_risk_score is not None and 0.0 <= dec.atp_risk_score <= 1.0
    assert dec.atp_small_prob is not None and 0.0 <= dec.atp_small_prob <= 1.0
    assert dec.atp_conformal_set in (["small"], ["large"], ["small", "large"])
    if r.route_chosen == ROUTE_SMALL:
        assert dec.atp_conformal_set == ["small"]


def test_ger_shadow_records_lessons_without_mutating_prompt(tmp_path):
    cfg = AegisConfig(db_path=str(tmp_path / "g.sqlite"), default_cache_mode="off")
    st = TraceStore(cfg.db_path)
    exp = ExperienceStore(embedder=HashingEmbedder(dim=256))
    exp._lessons.append(_lesson())
    prov = _RecordingProvider()
    pol = Policy(policy_id="pe", scope="all", condition={}, action=ACTION_ENRICH)
    gw = Gateway(cfg, st, provider=prov,
                 policy_engine=PolicyEngine([pol], enforce=True))
    gw.experience = exp
    msgs = [{"role": "user", "content": "what next?"}]
    r = gw.chat(msgs, trace_id="t", session_id="s", agent_id="a")
    assert r.ger_lesson_ids == ["lesson_abc"]
    assert "[AEGIS_EXPERIENCE]" in "\n".join(r.ger_lessons)
    assert prov.requests[0].messages == msgs  # shadow: unmodified
    dec = st.decision_for(r.span_id)
    assert dec.ger_lesson_ids == ["lesson_abc"]
    assert r.stage_latency_ms["ger_ms"] >= 0.0


def test_ger_enforce_injects_block_and_isolates_cache_key(tmp_path):
    cfg = AegisConfig(db_path=str(tmp_path / "ge.sqlite"),
                      default_cache_mode="exact", ger_enforce=True)
    st = TraceStore(cfg.db_path)
    exp = ExperienceStore(embedder=HashingEmbedder(dim=256))
    exp._lessons.append(_lesson())
    prov = _RecordingProvider()
    gw = Gateway(cfg, st, provider=prov)
    gw.experience = exp
    msgs = [{"role": "user", "content": "what next?"}]
    r = gw.chat(msgs, trace_id="t", session_id="s", agent_id="a")
    assert "[AEGIS_EXPERIENCE]" in prov.requests[0].messages[-1]["content"]
    # cache key / fingerprint stay on the PRE-ENRICHMENT messages
    span = st.spans_for("t")[0]
    assert span.request_fingerprint == request_fingerprint(
        {"messages": msgs, "tools": []}
    )
    # The same request with the same lesson set must hit (the enriched key
    # used to store is also the enriched key used to look up).
    r_hit = gw.chat(msgs, trace_id="t1b", session_id="s", agent_id="a")
    assert r_hit.cache_result == "exact_hit"
    assert len(prov.requests) == 1
    # Changing the lesson id changes the exact cache key -> no contamination
    exp._lessons[0].lesson_id = "lesson_other"
    r2 = gw.chat(msgs, trace_id="t2", session_id="s", agent_id="a")
    assert r2.cache_result == "miss"
    assert len(prov.requests) == 2


def test_m3_end_to_end_gate_leakage_and_latency_smoke(tmp_path):
    # Generous budget keeps budget accounting deterministic under CI load;
    # parsing/leakage invariants are the substantive checks here.
    cfg = AegisConfig(db_path=str(tmp_path / "e2e.sqlite"),
                      default_cache_mode="semantic", router="atp_conformal",
                      cognitive_budget_ms=1000.0)
    st = TraceStore(cfg.db_path)
    gw = Gateway(cfg, st)
    run_workload(MockAgent(gw, st), generate_tier_b(300, seed=42))
    # Train ATP on the recorded traces (group-disjoint), then audit leakage.
    res = fit_and_evaluate_atp(st, config=cfg)
    assert res["leakage_audit"]["ok"]
    assert res["latency_ms"]["p95"] <= 50.0
    m = gw.metrics()
    assert m["cognitive_latency_p95_ms"] <= 100.0
    assert m["budget_exceeded_count"] == 0
    assert st._conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"


def test_cache_mode_off_never_populates(tmp_path):
    cfg = AegisConfig(db_path=str(tmp_path / "c.sqlite"),
                      default_cache_mode="exact")
    st = TraceStore(cfg.db_path)
    prov = _RecordingProvider()
    gw = Gateway(cfg, st, provider=prov)
    msgs = [{"role": "user", "content": "q"}]
    r1 = gw.chat(msgs, trace_id="t1", session_id="s", agent_id="a",
                 cache_mode="off")
    assert r1.cache_result == "miss"
    # Switching to exact later must not serve an entry created while
    # caching was disabled.
    r2 = gw.chat(msgs, trace_id="t2", session_id="s", agent_id="a",
                 cache_mode="exact")
    assert r2.cache_result == "miss"
    assert len(prov.requests) == 2
    # Same check for semantic on a fresh in-memory cache.
    gw2 = Gateway(cfg, st, provider=prov)
    assert gw2.chat(msgs, trace_id="t3", session_id="s", agent_id="a",
                    cache_mode="off").cache_result == "miss"
    r4 = gw2.chat(msgs, trace_id="t4", session_id="s", agent_id="a",
                  cache_mode="semantic")
    assert r4.cache_result == "miss"
    assert len(prov.requests) == 4


def test_post_provider_failures_serve_response_without_double_call(tmp_path):
    cfg = AegisConfig(db_path=str(tmp_path / "f.sqlite"),
                      default_cache_mode="exact")
    st = TraceStore(cfg.db_path)
    prov = _RecordingProvider()
    gw = Gateway(cfg, st, provider=prov)

    def boom(*_a, **_k):
        raise RuntimeError("boom")

    # Cache-put failure must not fail the request or re-call the provider.
    gw.exact_cache.put = boom
    gw.semantic_cache.put = boom
    r = gw.chat([{"role": "user", "content": "q"}], trace_id="t1",
                session_id="s", agent_id="a")
    assert r.response.text == "rec"
    assert len(prov.requests) == 1

    # Recording failure after the provider call likewise returns the answer
    # unrecorded, never re-billing the provider.
    st.add_span = boom
    r2 = gw.chat([{"role": "user", "content": "q2"}], trace_id="t2",
                 session_id="s", agent_id="a")
    assert r2.response.text == "rec"
    assert len(prov.requests) == 2


def test_probation_agent_cannot_serve_small_origin_exact_hit(tmp_path):
    cfg = AegisConfig(db_path=str(tmp_path / "p.sqlite"),
                      default_cache_mode="exact",
                      large_model="large", small_model="small")
    st = TraceStore(cfg.db_path)
    prov = _RecordingProvider()
    gw = Gateway(cfg, st, provider=prov)
    msgs = [{"role": "user", "content": "hi"}]
    r1 = gw.chat(msgs, trace_id="prime", session_id="s", agent_id="bad",
                 requested_model="small", cache_mode="exact")
    assert r1.route_chosen == "small"
    # Enough failed traces to put this agent on probation.
    from aegis.schema import Trace
    for i in range(6):
        st.add_trace(Trace(trace_id=f"f{i}", session_id="s", agent_id="bad",
                           outcome="fail", started_at=100.0 + i * 10,
                           ended_at=101.0 + i * 10))
    r2 = gw.chat(msgs, trace_id="after", session_id="s", agent_id="bad",
                 requested_model="small", cache_mode="exact")
    assert r2.agent_tier == "probation"
    assert r2.route_chosen == "large"
    assert r2.response.model == "large"
    assert r2.cache_result != "exact_hit"


# --------------------------------------------------------------- hardening (P1/P2)
def test_enriched_call_caps_oversized_first_lesson():
    msgs = [{"role": "user", "content": "what next?"}]
    req = ChatRequest(model="auto", messages=msgs)
    huge = "[AEGIS_EXPERIENCE] " + " ".join(f"k{i}=v{i}" for i in range(300))
    call_messages, _ekey, _scope = _enriched_call(
        req, msgs, ["l1"], [huge], "default", "a")
    block = call_messages[-1]["content"]
    assert len(block.split()) <= MAX_LESSON_TOKENS


def test_ger_enforce_semantic_cache_isolates_changed_lesson_set(tmp_path):
    cfg = AegisConfig(db_path=str(tmp_path / "gs.sqlite"),
                      default_cache_mode="semantic", ger_enforce=True)
    st = TraceStore(cfg.db_path)
    exp = ExperienceStore(embedder=HashingEmbedder(dim=256))
    exp._lessons.append(_lesson())
    prov = _RecordingProvider(tag="ans1")
    gw = Gateway(cfg, st, provider=prov)
    gw.experience = exp
    msgs = [{"role": "user", "content": "what next?"}]
    r1 = gw.chat(msgs, trace_id="t1", session_id="s", agent_id="a")
    assert r1.response.text == "ans1" and len(prov.requests) == 1
    # Same lesson set + same prompt can hit.
    r_same = gw.chat(msgs, trace_id="t2", session_id="s", agent_id="a")
    assert r_same.cache_result in ("exact_hit", "semantic_hit")
    assert len(prov.requests) == 1
    # Changing the lesson set must NOT serve the old answer via semantic cache.
    exp._lessons[0] = dataclasses.replace(exp._lessons[0],
                                          lesson_id="lesson_changed")
    prov.tag = "ans2"
    r2 = gw.chat(msgs, trace_id="t3", session_id="s", agent_id="a")
    assert r2.cache_result == "miss"
    assert r2.response.text == "ans2"
    assert len(prov.requests) == 2


def test_ger_enforce_ids_stay_aligned_after_text_dedup(tmp_path):
    cfg = AegisConfig(db_path=str(tmp_path / "gd.sqlite"),
                      default_cache_mode="off", ger_enforce=True)
    st = TraceStore(cfg.db_path)
    exp = ExperienceStore(embedder=HashingEmbedder(dim=256))
    l1 = _lesson()
    l2 = dataclasses.replace(l1, lesson_id="lesson_dup")
    exp._lessons.extend([l1, l2])
    prov = _RecordingProvider()
    gw = Gateway(cfg, st, provider=prov)
    gw.experience = exp
    msgs = [{"role": "user", "content": "what next?"}]
    r = gw.chat(msgs, trace_id="t", session_id="s", agent_id="a")
    assert r.ger_lesson_ids == ["lesson_abc"]
    assert len(r.ger_lessons) == len(r.ger_lesson_ids)
    block = prov.requests[0].messages[-1]["content"]
    assert "id=lesson_abc" in block and "lesson_dup" not in block


def test_explicit_cache_mode_off_is_not_upgraded_by_enforced_policy(tmp_path):
    cfg = AegisConfig(db_path=str(tmp_path / "offp.sqlite"),
                      default_cache_mode="semantic")
    st = TraceStore(cfg.db_path)
    prov = _RecordingProvider()
    pol = Policy(policy_id="pc", scope="all", condition={},
                 action=ACTION_CACHE_ELIGIBLE)
    gw = Gateway(cfg, st, provider=prov,
                 policy_engine=PolicyEngine([pol], enforce=True))
    msgs = [{"role": "user", "content": "explicit off please"}]
    r1 = gw.chat(msgs, trace_id="t1", session_id="s", agent_id="a",
                 cache_mode="off")
    r2 = gw.chat(msgs, trace_id="t2", session_id="s", agent_id="a",
                 cache_mode="off")
    assert r1.cache_result == "miss" and r2.cache_result == "miss"
    assert len(prov.requests) == 2
    assert len(gw.exact_cache) == 0 and len(gw.semantic_cache) == 0


def test_embedding_is_lazy_and_reused(tmp_path):
    from aegis.embeddings import HashingEmbedder as _HE

    class _CountingEmb:
        def __init__(self):
            self.inner = _HE(dim=64)
            self.dim = 64
            self.calls = 0

        def embed(self, text):
            self.calls += 1
            return self.inner.embed(text)

    class _ObserveProvider:
        def __init__(self):
            self.calls_at_provider = []

        def complete(self, request):
            self.calls_at_provider.append(emb.calls)
            return ChatResponse(text="ans", model=request.model, cost=0.01)

    emb = _CountingEmb()
    prov = _ObserveProvider()

    # mode off: no embedding before the provider boundary; one for the span.
    cfg_off = AegisConfig(db_path=str(tmp_path / "lz_off.sqlite"),
                          default_cache_mode="off")
    gw_off = Gateway(cfg_off, TraceStore(cfg_off.db_path), provider=prov,
                     embedder=emb)
    msgs = [{"role": "user", "content": "lazy embed prompt"}]
    gw_off.chat(msgs, trace_id="t", session_id="s", agent_id="a")
    assert prov.calls_at_provider[0] == 0
    assert emb.calls == 1

    # exact hit reuses the stored embedding instead of embedding again.
    emb2 = _CountingEmb()
    cfg_ex = AegisConfig(db_path=str(tmp_path / "lz_ex.sqlite"),
                         default_cache_mode="exact")
    gw_ex = Gateway(cfg_ex, TraceStore(cfg_ex.db_path), provider=_RecordingProvider(),
                    embedder=emb2)
    gw_ex.chat(msgs, trace_id="t1", session_id="s", agent_id="a")
    gw_ex.chat(msgs, trace_id="t2", session_id="s", agent_id="a")
    assert emb2.calls == 1


def test_atp_miss_embeds_request_once(tmp_path):
    class _CountingEmb:
        def __init__(self):
            self.inner = HashingEmbedder(dim=64)
            self.dim = 64
            self.calls = 0

        def embed(self, text):
            self.calls += 1
            return self.inner.embed(text)

    emb = _CountingEmb()
    feat = PrefixFeaturizer(emb, dim=64)
    p = TrajectoryPredictor(feat, epochs=200, lr=0.4, alpha=0.1)
    n = 80
    X = np.vstack([feat.build([], f"user: q{i % 8}", []) for i in range(n)])
    Y = np.zeros((n, 4))
    Y[:, 2] = [i % 2 for i in range(n)]
    p.fit(X[:40], Y[:40])
    p.fit_calibration(X[40:], Y[40:])
    assert p.calibrated
    cfg = AegisConfig(db_path=str(tmp_path / "atp_emb.sqlite"),
                      default_cache_mode="semantic", router="atp_conformal")
    st = TraceStore(cfg.db_path)
    gw = Gateway(cfg, st, provider=_RecordingProvider(), embedder=emb)
    gw.router = ConformalATPRouter(p)
    emb.calls = 0
    r = gw.chat([{"role": "user", "content": "q1"}], trace_id="t",
                session_id="s", agent_id="a")
    assert r.cache_result == "miss"
    assert emb.calls == 1
