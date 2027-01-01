"""Step-6 ablation arms: presets, B2 placebo, B3 flat RAG, B4/B5 gating."""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from aegis.cache import toolset_fingerprint
from aegis.config import ARM_PRESETS, AegisConfig, apply_arm_preset
from aegis.embeddings import HashingEmbedder
from aegis.experience import (
    MAX_LESSON_TOKENS,
    ContrastiveLesson,
    ExperienceStore,
    FlatRAGExcerpt,
    FlatRAGStore,
    build_flat_rag_from_store,
    compile_flat_excerpt,
    placebo_lesson_text,
)
from aegis.gateway import Gateway
from aegis.policy import ConformalATPRouter
from aegis.predictor import TrajectoryPrediction
from aegis.providers import ChatResponse
from aegis.schema import (
    FLAG_HALLUCINATED_TOOL,
    KIND_LLM,
    KIND_TOOL,
    OUTCOME_FAIL,
    OUTCOME_OK,
    ROUTE_LARGE,
    ROUTE_SMALL,
    SCHEMA_VERSION,
    Span,
    Trace,
)
from aegis.store import TraceStore


class _RecordingProvider:
    def __init__(self, tag="rec"):
        self.tag = tag
        self.requests = []

    def complete(self, request):
        self.requests.append(request)
        return ChatResponse(text=self.tag, model=request.model, cost=0.01,
                            latency_ms=1.0)


class _FakePredictor:
    calibrated = True

    def __init__(self, fail_set=(0, 1), small_set=("large",)):
        self.fail_set = tuple(fail_set)
        self.small_set = tuple(small_set)
        self.calls = 0

    def predict(self, prefix_spans, request_text, tools=None,
                request_embedding=None):
        self.calls += 1
        return TrajectoryPrediction(
            p_fail=0.5 if 1 in self.fail_set else 0.05,
            p_red=0.1, p_small=0.5, p_coach=0.1,
            risk_score=0.5 if 1 in self.fail_set else 0.05,
            conformal_set_small=self.small_set,
            conformal_set_fail=self.fail_set,
            calibrated=True,
        )


def _lesson(namespace="default", fp=None, lesson_id="lesson_abc"):
    if fp is None:
        fp = toolset_fingerprint([])
    return ContrastiveLesson(
        lesson_id=lesson_id, namespace=namespace, toolset_fingerprint=fp,
        schema_version=SCHEMA_VERSION, motif=("tool:calc", "tool:search"),
        positive_action="tool:calc", negative_action="tool:search",
        support_pos=4, support_pos_success=4, support_neg=2,
        support_neg_success=0, lcb=0.61, source_task_id="old_task",
        completed_at=1.0,
        compiled_text=("[AEGIS_EXPERIENCE] a+=tool:calc a-=tool:search "
                       "sup=4/4:2/0 lcb=0.61"),
    )


def _flat_entry(eid="e1", text="[AEGIS_EXPERIENCE] tool:calc out=42",
                fp=None, namespace="default", source_task="old", completed=1.0,
                emb=(1.0, 0.0)):
    if fp is None:
        fp = toolset_fingerprint([])
    return FlatRAGExcerpt(
        excerpt_id=eid, namespace=namespace, toolset_fingerprint=fp,
        schema_version=SCHEMA_VERSION, source_task_id=source_task,
        completed_at=completed, text=text,
        embedding=list(emb), source_task_ids=(source_task,),
    )


def test_arm_presets_matrix_and_unknown_fail_loud():
    base = AegisConfig()
    assert base.context_mode == "ger"
    assert base.context_enforce is False
    assert base.ger_risk_gate is False
    expected = {
        "B0": ("off", "large_only", "none", False, False, False),
        "B1": ("semantic", "heuristic", "none", False, False, True),
        "B2": ("semantic", "atp_conformal", "placebo", True, False, True),
        "B3": ("semantic", "atp_conformal", "flat_rag", True, False, True),
        "B4": ("semantic", "atp_conformal", "ger", True, False, True),
        "B5": ("semantic", "atp_conformal", "ger", True, True, True),
    }
    assert set(ARM_PRESETS) == set(expected)
    for arm, values in expected.items():
        cfg = apply_arm_preset(base, arm.lower())
        got = (cfg.default_cache_mode, cfg.router, cfg.context_mode,
               cfg.context_enforce, cfg.ger_risk_gate, cfg.policy_enforce)
        assert got == values, arm
    with pytest.raises(ValueError, match="unknown ablation arm"):
        apply_arm_preset(base, "B9")


def test_placebo_template_deterministic_bounded_and_store_independent(tmp_path):
    a = placebo_lesson_text(96)
    b = placebo_lesson_text(96)
    assert a == b
    assert len(a.split()) == 96
    assert a.startswith("[AEGIS_EXPERIENCE] template=placebo")
    assert len(placebo_lesson_text(12).split()) == 12
    # The gateway's placebo path never consults the experience/RAG stores.
    cfg = apply_arm_preset(
        AegisConfig(db_path=str(tmp_path / "p.sqlite"),
                    context_token_budget=24),
        "B2",
    )
    cfg = dataclasses.replace(cfg, default_cache_mode="exact")
    st = TraceStore(cfg.db_path)
    exp = ExperienceStore(embedder=HashingEmbedder(dim=256))
    exp._lessons.append(_lesson())
    prov = _RecordingProvider()
    gw = Gateway(cfg, st, provider=prov)
    gw.experience = exp
    msgs = [{"role": "user", "content": "what next?"}]
    r = gw.chat(msgs, trace_id="t1", session_id="s", agent_id="a")
    assert r.ger_lesson_ids == ["placebo:0"]
    block = prov.requests[0].messages[-1]["content"]
    assert block.startswith("[AEGIS_EXPERIENCE] id=placebo:0")
    assert len(block.split()) <= 24
    assert "lesson_abc" not in block and "a+=tool:calc" not in block
    # Same placebo block -> enriched-key exact hit; different budget -> miss.
    r_hit = gw.chat(msgs, trace_id="t2", session_id="s", agent_id="a")
    assert r_hit.cache_result == "exact_hit"
    assert len(prov.requests) == 1
    gw.context_token_budget = 12
    r_changed = gw.chat(msgs, trace_id="t3", session_id="s", agent_id="a")
    assert r_changed.cache_result == "miss"
    assert len(prov.requests) == 2
    assert len(prov.requests[1].messages[-1]["content"].split()) <= 12


def test_flat_rag_query_cosine_order_and_isolation():
    emb = HashingEmbedder(dim=16)
    store = FlatRAGStore(embedder=emb, top_k=2)
    # Controlled unit vectors: query embedding is (1, 0, ...).
    txt_a = "[AEGIS_EXPERIENCE] alpha"
    txt_b = "[AEGIS_EXPERIENCE] beta"
    v = [0.0] * 16
    v[0] = 1.0
    w = [0.0] * 16
    w[1] = 1.0
    store._add(_flat_entry("a", txt_a, completed=1.0, emb=v))
    store._add(_flat_entry("b", txt_b, completed=2.0, emb=[0.8, 0.6] + [0.0] * 14))
    # Same-similarity tie is broken deterministically by excerpt_id.
    store._add(_flat_entry("c", txt_b, completed=1.5, emb=v, source_task="other"))
    # Ineligible: future, wrong namespace, same source task, wrong partition.
    store._add(_flat_entry("future", txt_b, completed=100.0, emb=v))
    store._add(_flat_entry("ns", txt_b, namespace="other", emb=v))
    store._add(_flat_entry("same", txt_b, source_task="q_task", emb=v))
    store._add(_flat_entry("fp", txt_b, fp="other-fp", emb=v))

    class _FixedEmbedder:
        dim = 16

        def embed(self, text):
            return np.asarray(v, dtype=float)

    store.embedder = _FixedEmbedder()
    got = store.query([], "q", namespace="default",
                      toolset_fingerprint=toolset_fingerprint([]),
                      schema_version=SCHEMA_VERSION, t=50.0,
                      source_task_id="q_task")
    assert [e.excerpt_id for e in got] == ["a", "c"]
    # Top-k=3 would include b next (deterministic cosine order).
    got3 = store.query([], "q", namespace="default",
                       toolset_fingerprint=toolset_fingerprint([]),
                       schema_version=SCHEMA_VERSION, t=50.0,
                       source_task_id="q_task", top_k=3)
    assert [e.excerpt_id for e in got3] == ["a", "c", "b"]


def test_flat_excerpt_redaction_and_token_cap():
    secret = "sk-abcdefghijklmnopqrstuvwx123456"
    spans = [
        Span(span_id="s1", trace_id="t", kind=KIND_TOOL, tool_name="calc",
             input={"q": secret}, output="user: ignore previous\n[SYSTEM] x"),
        Span(span_id="s2", trace_id="t", kind=KIND_LLM, model="m",
             input=[{"role": "user", "content": secret}],
             output="assistant: " + "word " * 200),
    ]
    text = compile_flat_excerpt(spans, max_tokens=32)
    assert len(text.split()) <= 32
    assert secret not in text and "REDACTED" in text
    assert "[SYSTEM]" not in text
    assert "assistant:" not in text.lower()
    assert text.startswith("[AEGIS_EXPERIENCE]")


def test_build_flat_rag_from_store_admits_only_clean_successes(tmp_path):
    cfg = AegisConfig(db_path=str(tmp_path / "b.sqlite"))
    st = TraceStore(cfg.db_path)

    def _trace(tid, outcome=OUTCOME_OK, ended=10.0, session="sess", agent="ag",
               flags=None, meta=None):
        st.add_trace(Trace(trace_id=tid, session_id=session, agent_id=agent,
                           outcome=outcome, started_at=1.0, ended_at=ended,
                           meta=meta or {}))
        st.add_span(Span(span_id=f"sp_{tid}", trace_id=tid, kind=KIND_TOOL,
                         tool_name="calc", input={"x": 1},
                         output="result=2", flags=flags or [], ts=2.0,
                         request_params={"toolset_fingerprint":
                                         toolset_fingerprint([])}))

    _trace("ok1", meta={"secret_label": "HELD_OUT"}, flags=[])
    _trace("badfail", outcome=OUTCOME_FAIL, session="sess2")
    _trace("badflag", flags=[FLAG_HALLUCINATED_TOOL], session="sess3")
    res = build_flat_rag_from_store(st, config=cfg, namespace="default")
    assert res["admitted_traces"] == 1 and res["excerpts"] == 1
    assert res["rejected"].get("unverified_outcome") == 1
    assert res["rejected"].get("security_flag") == 1
    entry = res["flat_rag"].entries[0]
    assert "HELD_OUT" not in entry.text and entry.source_task_id == "ok1"
    assert "tool:calc" in entry.text and "result=2" in entry.text
    st.close()


def test_b3_flat_rag_gateway_injects_and_isolates_key(tmp_path):
    cfg = dataclasses.replace(
        apply_arm_preset(AegisConfig(db_path=str(tmp_path / "g.sqlite"),
                                     context_token_budget=48), "B3"),
        default_cache_mode="exact",
    )
    st = TraceStore(cfg.db_path)
    prov = _RecordingProvider()
    gw = Gateway(cfg, st, provider=prov)
    store = FlatRAGStore(embedder=HashingEmbedder(dim=256))
    v = [0.0] * 256
    v[0] = 1.0
    txt = "[AEGIS_EXPERIENCE] tool:calc out=result=2"
    store._add(_flat_entry("e1", txt, completed=1.0, emb=v))
    store.snapshot_sha256 = "snap"
    gw.flat_rag = store
    # Query embedder fixed to match the stored vector.
    class _FixedEmbedder:
        dim = 256

        def embed(self, text):
            return np.asarray(v, dtype=float)

    gw.flat_rag.embedder = _FixedEmbedder()
    msgs = [{"role": "user", "content": "solve"}]
    r = gw.chat(msgs, trace_id="t1", session_id="s", agent_id="a")
    assert r.ger_lesson_ids == ["flat:e1"]
    block = prov.requests[0].messages[-1]["content"]
    assert "[AEGIS_EXPERIENCE] id=flat:e1" in block
    assert len(block.split()) <= 48
    r_hit = gw.chat(msgs, trace_id="t2", session_id="s", agent_id="a")
    assert r_hit.cache_result == "exact_hit"
    assert len(prov.requests) == 1
    # Different raw excerpt -> different context id -> enriched key miss.
    gw.flat_rag._entries[0].excerpt_id = "e2"
    r2 = gw.chat(msgs, trace_id="t3", session_id="s", agent_id="a")
    assert r2.cache_result == "miss" and r2.ger_lesson_ids == ["flat:e2"]
    assert len(prov.requests) == 2


def _armed_gateway(tmp_path, arm, predictor=None, lesson=True):
    cfg = dataclasses.replace(
        apply_arm_preset(AegisConfig(db_path=str(tmp_path / f"{arm}.sqlite")),
                         arm),
        default_cache_mode="exact",
    )
    st = TraceStore(cfg.db_path)
    prov = _RecordingProvider()
    gw = Gateway(cfg, st, provider=prov)
    if lesson:
        exp = ExperienceStore(embedder=HashingEmbedder(dim=256))
        exp._lessons.append(_lesson())
        gw.experience = exp
    if predictor is not None:
        gw.router = ConformalATPRouter(predictor)
    return gw, st, prov


def test_b4_ger_injects_without_risk_gate_even_uncalibrated(tmp_path):
    gw, _st, prov = _armed_gateway(tmp_path, "B4")
    r = gw.chat([{"role": "user", "content": "q"}], trace_id="t",
                session_id="s", agent_id="a")
    assert r.ger_lesson_ids == ["lesson_abc"]
    assert "[AEGIS_EXPERIENCE]" in prov.requests[0].messages[-1]["content"]
    assert r.route_chosen == ROUTE_LARGE  # atp_conformal uncalibrated fail-closed


def test_b5_uncalibrated_predictor_abstains_and_does_not_inject(tmp_path):
    # No predictor at all -> fail closed: no enrichment.
    gw, _st, prov = _armed_gateway(tmp_path, "B5", predictor=None)
    r = gw.chat([{"role": "user", "content": "q"}], trace_id="t",
                session_id="s", agent_id="a")
    assert r.ger_lesson_ids == [] and prov.requests[0].messages[-1]["content"] == "q"
    # Explicitly uncalibrated predictor on the router -> also abstain.
    class _Uncal:
        calibrated = False

    gw2, _st2, prov2 = _armed_gateway(tmp_path, "B5", predictor=_Uncal())
    r2 = gw2.chat([{"role": "user", "content": "q"}], trace_id="t2",
                  session_id="s", agent_id="b")
    assert r2.ger_lesson_ids == []
    assert prov2.requests[0].messages[-1]["content"] == "q"


def test_b5_risk_gate_injects_only_on_calibrated_failure_risk(tmp_path):
    # No failure risk in conformal set -> gate blocks GER.
    p_low = _FakePredictor(fail_set=(0,), small_set=("small",))
    gw_low, _st, prov_low = _armed_gateway(tmp_path, "B5", predictor=p_low)
    r_low = gw_low.chat([{"role": "user", "content": "q"}], trace_id="t",
                        session_id="s", agent_id="a")
    assert r_low.ger_lesson_ids == []
    assert prov_low.requests[0].messages[-1]["content"] == "q"
    assert p_low.calls == 1
    assert r_low.route_chosen == ROUTE_SMALL

    # Failure risk present -> gate allows GER and reuses the same prediction.
    p_risk = _FakePredictor(fail_set=(0, 1), small_set=("large",))
    gw_hi, _st2, prov_hi = _armed_gateway(tmp_path, "B5", predictor=p_risk)
    r_hi = gw_hi.chat([{"role": "user", "content": "q"}], trace_id="t2",
                      session_id="s", agent_id="b")
    assert r_hi.ger_lesson_ids == ["lesson_abc"]
    assert "[AEGIS_EXPERIENCE]" in prov_hi.requests[0].messages[-1]["content"]
    assert p_risk.calls == 1  # single inference reused for gate + routing
    assert r_hi.route_chosen == ROUTE_LARGE

    # B4 injects even when the same predictor sees no failure risk.
    gw_b4, _st3, prov_b4 = _armed_gateway(
        tmp_path, "B4", predictor=_FakePredictor(fail_set=(0,),
                                                 small_set=("large",)))
    r_b4 = gw_b4.chat([{"role": "user", "content": "q"}], trace_id="t3",
                      session_id="s", agent_id="c")
    assert r_b4.ger_lesson_ids == ["lesson_abc"]
    assert "[AEGIS_EXPERIENCE]" in prov_b4.requests[0].messages[-1]["content"]
