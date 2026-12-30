"""Schema v2 additive migration, WAL mode, and shadow-only ACTION_ENRICH."""
from __future__ import annotations

import sqlite3

from aegis.config import AegisConfig
from aegis.gateway import Gateway, build_app
from aegis.normalize import request_fingerprint
from aegis.policy import Policy, PolicyDecision, PolicyEngine
from aegis.schema import (
    ACTION_ENRICH,
    SCHEMA_VERSION,
    TRANSITION_ESCALATE,
    Decision,
    Edge,
    Span,
    Trace,
)
from aegis.store import TraceStore


def test_schema_version_and_wal(tmp_path):
    assert SCHEMA_VERSION == 2
    st = TraceStore(str(tmp_path / "v2.sqlite"))
    try:
        mode = st._conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert mode.lower() == "wal"
        assert Trace(trace_id="t", session_id="s", agent_id="a").schema_version == 2
    finally:
        st.close()


def test_v2_span_edge_decision_roundtrip(tmp_path):
    st = TraceStore(str(tmp_path / "rt.sqlite"))
    try:
        st.add_trace(Trace(trace_id="t", session_id="s", agent_id="a"))
        st.add_span(Span(
            span_id="s1", trace_id="t", kind="llm", model="m", step_idx=3,
            tool_calls=[{"id": "c1", "function": {"name": "calc", "arguments": "{}"}}],
            tool_call_id="c1", state_hash="abc123", origin_route="small",
        ))
        st.add_edge(Edge("t", "s0", "s1", TRANSITION_ESCALATE, weight=0.75))
        st.add_decision(Decision(
            span_id="s1", trace_id="t", origin_route="small",
            atp_risk_score=0.42, atp_small_prob=0.88,
            atp_conformal_set=["small"], ger_lesson_ids=["l1", "l2"],
            cognitive_latency_ms=1.5,
        ))
        sp = st.spans_for("t")[0]
        assert (sp.step_idx, sp.tool_call_id, sp.state_hash, sp.origin_route) == (
            3, "c1", "abc123", "small"
        )
        assert sp.tool_calls[0]["id"] == "c1"
        ed = st.edges_for("t")[0]
        assert ed.transition_type == TRANSITION_ESCALATE and ed.weight == 0.75
        dec = st.decision_for("s1")
        assert dec.origin_route == "small"
        assert dec.atp_risk_score == 0.42 and dec.atp_small_prob == 0.88
        assert dec.atp_conformal_set == ["small"]
        assert dec.ger_lesson_ids == ["l1", "l2"]
        assert dec.cognitive_latency_ms == 1.5
    finally:
        st.close()


def test_legacy_v1_db_migrates_additively(tmp_path):
    path = str(tmp_path / "v1.sqlite")
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE traces (trace_id TEXT PRIMARY KEY, session_id TEXT, agent_id TEXT,
            schema_version INTEGER, started_at REAL, ended_at REAL, outcome TEXT,
            total_cost REAL, total_latency_ms REAL, task TEXT, meta TEXT);
        CREATE TABLE spans (span_id TEXT PRIMARY KEY, trace_id TEXT, kind TEXT,
            parent_id TEXT, model TEXT, tool_name TEXT, request_fingerprint TEXT,
            exact_key TEXT, embedding TEXT, request_params TEXT, input TEXT,
            output TEXT, tokens_in INTEGER, tokens_out INTEGER, cost REAL,
            latency_ms REAL, ts REAL, flags TEXT);
        CREATE TABLE edges (id INTEGER PRIMARY KEY AUTOINCREMENT, trace_id TEXT,
            from_span TEXT, to_span TEXT, transition_type TEXT);
        CREATE TABLE decisions (span_id TEXT PRIMARY KEY, trace_id TEXT,
            cache_result TEXT, similarity REAL, verifier_pass INTEGER,
            route_chosen TEXT, policy_applied TEXT, shadow INTEGER, fail_open INTEGER);
        INSERT INTO traces VALUES ('t_old','s','a',1,1.0,2.0,'ok',0.0,0.0,'',NULL);
        INSERT INTO spans VALUES ('sp_old','t_old','llm',NULL,'m',NULL,'fp','ek',
            NULL,'{}',NULL,'ans',1,1,0.1,5.0,1.0,NULL);
        INSERT INTO edges VALUES (1,'t_old','sp_old','sp_old','next');
        INSERT INTO decisions VALUES ('sp_old','t_old','miss',0.0,NULL,'large',NULL,1,0);
    """)
    conn.commit()
    conn.close()

    st = TraceStore(path)
    try:
        assert st.get_trace("t_old").schema_version == 1  # v1 rows preserved
        sp = st.spans_for("t_old")[0]
        assert sp.step_idx == 0 and sp.tool_calls == [] and sp.origin_route is None
        assert st.edges_for("t_old")[0].weight == 1.0
        dec = st.decision_for("sp_old")
        assert dec.atp_small_prob is None and dec.ger_lesson_ids == []
        assert dec.cognitive_latency_ms == 0.0
    finally:
        st.close()


def test_unknown_edge_transition_fails_loud(tmp_path):
    st = TraceStore(str(tmp_path / "e.sqlite"))
    try:
        import pytest

        with pytest.raises(ValueError, match="unknown transition_type"):
            st.add_edge(Edge("t", "a", "b", "teleport"))
    finally:
        st.close()


def test_enrich_policy_is_shadow_only(tmp_path):
    pol = Policy(policy_id="p_enrich", scope="fingerprint:x",
                 condition={"request_fingerprint": "x"}, action=ACTION_ENRICH)
    eng = PolicyEngine([pol], enforce=True)
    d = eng.decide({"request_fingerprint": "x"})
    assert isinstance(d, PolicyDecision)
    assert d.enrich is True and "p_enrich" in d.applied_ids

    msgs = [{"role": "user", "content": "hello"}]
    fp = request_fingerprint({"messages": msgs, "tools": []})
    pol2 = Policy(policy_id="p_enrich", scope=f"fingerprint:{fp}",
                  condition={"request_fingerprint": fp}, action=ACTION_ENRICH)
    eng = PolicyEngine([pol2], enforce=True)
    cfg = AegisConfig(db_path=str(tmp_path / "s.sqlite"), policy_path="",
                      policy_enforce=True)
    st = TraceStore(cfg.db_path)
    gw = Gateway(cfg, st, policy_engine=eng)
    r = gw.chat(msgs, trace_id="t",
                session_id="s", agent_id="a")
    assert r.policy_applied == "p_enrich"
    assert st.decision_for(r.span_id).shadow is False  # policies enforced...
    # ...but the provider never sees an injected coaching block (shadow-only).
    assert "[AEGIS_EXPERIENCE]" not in str(st.spans_for("t")[0].input)
