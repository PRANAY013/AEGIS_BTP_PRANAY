"""M3 end-to-end gateway integration + leakage/latency gates."""
from __future__ import annotations

import os

import numpy as np
import pytest

from aegis.config import AegisConfig
from aegis.embeddings import HashingEmbedder
from aegis.experience import ContrastiveLesson, ExperienceStore
from aegis.gateway import Gateway
from aegis.mock_agent import MockAgent, run_workload
from aegis.normalize import request_fingerprint, toolset_fingerprint
from aegis.policy import Policy, PolicyEngine
from aegis.predictor import PrefixFeaturizer, TrajectoryPredictor, leakage_audit
from aegis.providers import ChatResponse
from aegis.schema import ACTION_ENRICH, KIND_TOOL, ROUTE_LARGE, ROUTE_SMALL, Span
from aegis.store import TraceStore
from aegis.workload import generate_tier_b

from aegis.m3_fit import fit_and_evaluate_atp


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
    # Changing the lesson id changes the exact cache key -> no contamination
    exp._lessons[0].lesson_id = "lesson_other"
    r2 = gw.chat(msgs, trace_id="t2", session_id="s", agent_id="a")
    assert r2.cache_result == "miss"


def test_m3_end_to_end_gate_leakage_and_p95_under_15ms(tmp_path):
    cfg = AegisConfig(db_path=str(tmp_path / "e2e.sqlite"),
                      default_cache_mode="semantic", router="atp_conformal")
    st = TraceStore(cfg.db_path)
    gw = Gateway(cfg, st)
    run_workload(MockAgent(gw, st), generate_tier_b(300, seed=42))
    # Train ATP on the recorded traces (group-disjoint), then audit leakage.
    res = fit_and_evaluate_atp(st, config=cfg)
    assert res["leakage_audit"]["ok"]
    assert res["latency_ms"]["p95"] <= 2.0
    m = gw.metrics()
    assert m["cognitive_latency_p95_ms"] <= 15.0
    assert m["budget_exceeded_count"] == 0
    assert st._conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
