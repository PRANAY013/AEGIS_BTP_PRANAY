"""Integration tests for M2 · AgentGate (Gateway.chat contract)."""
from __future__ import annotations

import os

import pytest

from aegis.config import AegisConfig
from aegis.gateway import ChatResult, Gateway
from aegis.providers import ProviderError
from aegis.schema import (
    CACHE_EXACT_HIT,
    CACHE_MISS,
    CACHE_SEMANTIC_HIT,
    ROUTE_SMALL,
)
from aegis.store import TraceStore


def _gateway(tmp_path, **overrides):
    cfg = AegisConfig(db_path=os.path.join(tmp_path, "t.sqlite"), **overrides)
    store = TraceStore(cfg.db_path)
    return Gateway(cfg, store), store


def _msgs(text):
    return [{"role": "user", "content": text}]


def _chat(gw, text, **kw):
    return gw.chat(_msgs(text), trace_id="tr1", session_id="se1", agent_id="a1", **kw)


# --------------------------------------------------------------- miss + populate
def _chat_agent(gw, text, agent_id="a1", **kw):
    return gw.chat(_msgs(text), trace_id="tr1", session_id="se1",
                   agent_id=agent_id, **kw)


# --------------------------------------------------------------- cache isolation
def test_auto_route_small_does_not_poison_explicit_large_key(tmp_path):
    gw, _ = _gateway(tmp_path)
    first = _chat_agent(gw, "the same prompt", cache_mode="exact")
    assert first.cache_result == CACHE_MISS
    assert first.route_chosen == ROUTE_SMALL
    # Explicitly request the large model with the same text: this was the old
    # poisoning path where a small response was cached under the large key.
    second = gw.chat(_msgs("the same prompt"), trace_id="tr1", session_id="se1",
                     agent_id="a1", cache_mode="exact",
                     requested_model=gw.config.large_model)
    assert second.cache_result == CACHE_MISS
    assert second.response.cost > 0.0
    # And an identical auto request still hits with the origin route attached.
    third = _chat_agent(gw, "the same prompt", cache_mode="exact")
    assert third.cache_result == CACHE_EXACT_HIT
    assert third.route_chosen == ROUTE_SMALL
    assert third.origin_route == ROUTE_SMALL


def test_exact_cache_isolation_by_agent_tools_and_params(tmp_path):
    gw, _ = _gateway(tmp_path)
    prompt = "What is the capital of France?"
    first = _chat_agent(gw, prompt, agent_id="a1", cache_mode="exact")
    assert first.cache_result == CACHE_MISS
    assert _chat_agent(gw, prompt, agent_id="a1", cache_mode="exact").cache_result == CACHE_EXACT_HIT

    # different agent
    assert _chat_agent(gw, prompt, agent_id="a2", cache_mode="exact").cache_result == CACHE_MISS
    # different toolset
    tools = [{"type": "function", "function": {"name": "lookup", "parameters": {}}}]
    res_tools = _chat_agent(gw, prompt, agent_id="a1", cache_mode="exact", tools=tools)
    assert res_tools.cache_result == CACHE_MISS
    # different response_format
    res_fmt = _chat_agent(gw, prompt, agent_id="a1", cache_mode="exact",
                         response_format={"type": "json_object"})
    assert res_fmt.cache_result == CACHE_MISS
    # different decoding params
    res_temp = _chat_agent(gw, prompt, agent_id="a1", cache_mode="exact", temperature=0.5)
    assert res_temp.cache_result == CACHE_MISS
    res_seed = _chat_agent(gw, prompt, agent_id="a1", cache_mode="exact", seed=7)
    assert res_seed.cache_result == CACHE_MISS


def test_semantic_cache_isolation_by_agent(tmp_path):
    gw, _ = _gateway(tmp_path)
    first = _chat_agent(gw, "What is the capital of France?", agent_id="a1",
                        cache_mode="semantic")
    assert first.cache_result == CACHE_MISS
    # near-duplicate for another agent must not semantic-hit
    other = _chat_agent(gw, "What is the capital of France", agent_id="a2",
                        cache_mode="semantic")
    assert other.cache_result == CACHE_MISS
    # same agent still semantic-hits
    same = _chat_agent(gw, "What is the capital of France", agent_id="a1",
                       cache_mode="semantic")
    assert same.cache_result == CACHE_SEMANTIC_HIT


def test_namespace_isolates_cache(tmp_path):
    cfg1 = AegisConfig(db_path=os.path.join(tmp_path, "t1.sqlite"), namespace="ns1")
    cfg2 = AegisConfig(db_path=os.path.join(tmp_path, "t2.sqlite"), namespace="ns2")
    gw1 = Gateway(cfg1, TraceStore(cfg1.db_path))
    gw2 = Gateway(cfg2, TraceStore(cfg2.db_path))
    prompt = "What is the capital of France?"
    assert _chat_agent(gw1, prompt, agent_id="a1", cache_mode="exact").cache_result == CACHE_MISS
    assert _chat_agent(gw2, prompt, agent_id="a1", cache_mode="exact").cache_result == CACHE_MISS


def test_miss_calls_provider_and_records(tmp_path):
    gw, store = _gateway(tmp_path)
    res = _chat(gw, "hello world", cache_mode="exact")
    assert isinstance(res, ChatResult)
    assert res.cache_result == CACHE_MISS
    assert res.response.cost > 0.0
    assert res.response.text  # real answer from the mock provider
    # span + decision persisted to the store
    spans = store.spans_for("tr1")
    assert len(spans) == 1 and spans[0].span_id == res.span_id
    assert spans[0].kind == "llm"
    dec = store.decision_for(res.span_id)
    assert dec is not None and dec.cache_result == CACHE_MISS and dec.fail_open is False


def test_second_identical_call_is_exact_hit_cost_zero(tmp_path):
    gw, _ = _gateway(tmp_path)
    first = _chat(gw, "the same prompt", cache_mode="exact")
    second = _chat(gw, "the same prompt", cache_mode="exact")
    assert first.cache_result == CACHE_MISS
    assert second.cache_result == CACHE_EXACT_HIT
    assert second.response.cost == 0.0
    assert second.response.tokens_in == 0 and second.response.tokens_out == 0
    assert second.response.text == first.response.text  # correct served text
    # Route attribution reflects the route that originally served the miss.
    assert second.route_chosen == first.route_chosen
    assert second.origin_route == first.route_chosen


# --------------------------------------------------------------- semantic
def test_semantic_near_duplicate_hit(tmp_path):
    gw, _ = _gateway(tmp_path)
    _chat(gw, "What is the capital of France?", cache_mode="semantic")
    res = _chat(gw, "What is the capital of France", cache_mode="semantic")
    assert res.cache_result == CACHE_SEMANTIC_HIT
    assert res.verifier_pass is True
    assert res.similarity >= gw.config.similarity_threshold
    assert res.response.cost == 0.0


def test_semantic_minimal_pair_rejected_as_miss(tmp_path):
    gw, _ = _gateway(tmp_path)
    _chat(gw, "Please add 2 and 3", cache_mode="semantic")
    res = _chat(gw, "Please add 2 and 4", cache_mode="semantic")
    # verifier fails on the differing number -> treated as a miss but recorded
    assert res.cache_result == CACHE_MISS
    assert res.verifier_pass is False
    assert res.similarity >= gw.config.similarity_threshold
    assert res.response.cost > 0.0  # a real provider call was made


# --------------------------------------------------------------- routing
def test_easy_prompt_down_routes_small_on_miss(tmp_path):
    gw, _ = _gateway(tmp_path)
    res = _chat(gw, "hi", cache_mode="off")
    assert res.route_chosen == ROUTE_SMALL
    assert res.response.model == gw.config.small_model


# --------------------------------------------------------------- fail-open
class _RaisingProvider:
    def complete(self, request):
        raise RuntimeError("provider is down")


def _break_router(gw):
    def _boom(_request):
        raise RuntimeError("internal router bug")
    gw.router.route = _boom


def _fail_open_gateway(tmp_path, provider=None):
    cfg = AegisConfig(db_path=os.path.join(tmp_path, "t.sqlite"))
    store = TraceStore(cfg.db_path)
    gw = Gateway(cfg, store, provider=provider)
    _break_router(gw)
    return gw, store


def test_upstream_provider_failure_is_fail_loud(tmp_path):
    cfg = AegisConfig(db_path=os.path.join(tmp_path, "t.sqlite"))
    store = TraceStore(cfg.db_path)
    gw = Gateway(cfg, store, provider=_RaisingProvider())
    with pytest.raises(ProviderError) as excinfo:
        _chat(gw, "anything", cache_mode="exact")
    assert excinfo.value.status_code in (502, 503)
    assert gw.metrics()["fail_open_count"] == 0


def test_fail_open_on_internal_error_serves_direct_provider_result(tmp_path):
    gw, store = _fail_open_gateway(tmp_path)
    res = _chat(gw, "anything", cache_mode="exact")
    assert isinstance(res, ChatResult)
    assert res.fail_open is True
    assert res.response.text  # direct provider result served
    # still records a span + decision flagged fail-open
    dec = store.decision_for(res.span_id)
    assert dec is not None and dec.fail_open is True
    assert gw.metrics()["fail_open_count"] == 1


def test_fail_open_direct_provider_failure_raises_provider_error(tmp_path):
    gw, _ = _fail_open_gateway(tmp_path, provider=_RaisingProvider())
    with pytest.raises(ProviderError) as excinfo:
        _chat(gw, "anything", cache_mode="exact")
    assert excinfo.value.status_code in (502, 503)


# --------------------------------------------------------------- metrics
def test_metrics_counters_add_up(tmp_path):
    gw, _ = _gateway(tmp_path)
    _chat(gw, "prompt one", cache_mode="exact")   # miss
    _chat(gw, "prompt one", cache_mode="exact")   # exact hit
    _chat(gw, "prompt two", cache_mode="exact")   # miss
    m = gw.metrics()
    assert m["requests"] == 3
    assert m["exact_hits"] == 1
    assert m["misses"] == 2
    # every request is exactly one of hit(exact/semantic)/miss
    assert m["exact_hits"] + m["semantic_hits"] + m["misses"] == m["requests"]
    assert m["small_routes"] + m["large_routes"] == m["misses"]
    assert m["cost_saved"] > 0.0  # the exact hit avoided real cost


def test_cost_saved_equals_original_hit_cost(tmp_path):
    gw, _ = _gateway(tmp_path)
    first = _chat(gw, "measure savings here", cache_mode="exact")
    _chat(gw, "measure savings here", cache_mode="exact")  # hit
    # savings must equal the ORIGINAL (miss) cost we avoided paying again
    assert gw.metrics()["cost_saved"] == pytest.approx(first.response.cost)


# --------------------------------------------------------------- derived rates
def test_metrics_derived_rates(tmp_path):
    gw, _ = _gateway(tmp_path)
    _chat(gw, "prompt one", cache_mode="exact")   # miss
    _chat(gw, "prompt one", cache_mode="exact")   # exact hit
    m = gw.metrics()
    assert m["requests"] == 2
    assert m["cache_hit_rate"] == pytest.approx(0.5)   # 1 hit / 2 requests
    assert m["fail_open_rate"] == pytest.approx(0.0)   # nothing failed open


def test_fail_open_rate_and_warning_log(tmp_path, caplog):
    gw, _ = _fail_open_gateway(tmp_path)
    _chat(gw, "boom", cache_mode="exact")             # 1 request, all fail open
    with caplog.at_level("WARNING", logger="aegis.gateway"):
        m = gw.metrics()
    assert m["fail_open_rate"] == pytest.approx(1.0)   # 1/1
    # over the 0.25 threshold -> a WARNING is emitted at report time
    assert any("fail_open_rate" in rec.message for rec in caplog.records)


def test_fail_open_logs_warning_with_traceback(tmp_path, caplog):
    gw, _ = _fail_open_gateway(tmp_path)
    with caplog.at_level("WARNING", logger="aegis.gateway"):
        _chat(gw, "boom", cache_mode="exact")
    # outer chat internal-error branch logs with exc_info
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert warnings
    assert any(r.exc_info is not None for r in warnings)


# --------------------------------------------------------------- determinism
def test_determinism_same_input_same_text(tmp_path):
    gw, _ = _gateway(tmp_path)
    r1 = gw.chat(_msgs("deterministic?"), trace_id="t", session_id="s",
                 agent_id="a", cache_mode="off")
    r2 = gw.chat(_msgs("deterministic?"), trace_id="t", session_id="s",
                 agent_id="a", cache_mode="off")
    assert r1.response.text == r2.response.text


# --------------------------------------------------------------- M2 measured overhead
def test_miss_records_measured_cognitive_latency(tmp_path):
    # Generous budget so the assertion tests recording semantics, not wall clock.
    gw, store = _gateway(tmp_path, cognitive_budget_ms=10000.0)
    res = _chat(gw, "measure me please", cache_mode="exact")
    assert res.cognitive_latency_ms > 0.0
    assert res.budget_exceeded is False
    assert set(res.stage_latency_ms) >= {"norm_ms", "embed_ms", "total_ms"}
    assert res.stage_latency_ms["total_ms"] == pytest.approx(res.cognitive_latency_ms)
    dec = store.decision_for(res.span_id)
    assert dec is not None
    assert dec.cognitive_latency_ms == pytest.approx(res.cognitive_latency_ms)
    assert dec.budget_exceeded is False
    assert dec.stage_latency_ms["embed_ms"] >= 0.0
    m = gw.metrics()
    assert m["cognitive_latency_p95_ms"] >= 0.0
    assert m["budget_exceeded_count"] == 0


def test_hit_latency_is_measured_cognitive_overhead(tmp_path):
    gw, _ = _gateway(tmp_path)
    _chat(gw, "hit latency prompt", cache_mode="exact")
    hit = _chat(gw, "hit latency prompt", cache_mode="exact")
    assert hit.cache_result == CACHE_EXACT_HIT
    assert hit.response.latency_ms == pytest.approx(hit.cognitive_latency_ms)
    assert hit.response.latency_ms > 0.0


def test_zero_budget_escalates_to_large_and_flags_decision(tmp_path):
    gw, store = _gateway(tmp_path, cognitive_budget_ms=0.0)
    res = _chat(gw, "hi", cache_mode="exact")  # would normally down-route small
    assert res.route_chosen != ROUTE_SMALL
    assert res.response.model == gw.config.large_model
    assert res.budget_exceeded is True
    dec = store.decision_for(res.span_id)
    assert dec is not None and dec.budget_exceeded is True
    assert gw.metrics()["budget_exceeded_count"] >= 1


def test_dual_provider_receives_routed_calls(tmp_path):
    from aegis.providers import ChatResponse, DualProvider

    class _Rec:
        def __init__(self, tag):
            self.tag = tag
            self.models = []

        def complete(self, request):
            self.models.append(request.model)
            return ChatResponse(text=self.tag, model=request.model)

    small, large = _Rec("small-answer"), _Rec("large-answer")
    cfg = AegisConfig(db_path=os.path.join(tmp_path, "dual.sqlite"),
                      small_model="sm-model", large_model="lg-model")
    dual = DualProvider(small, large, small_model="sm-model", large_model="lg-model")
    gw = Gateway(cfg, TraceStore(cfg.db_path), provider=dual)
    easy = _chat(gw, "hi", cache_mode="off")
    assert easy.route_chosen == ROUTE_SMALL
    assert small.models == ["sm-model"] and large.models == []
    # budget overrun forces the large backend even for an easy prompt
    cfg2 = AegisConfig(db_path=os.path.join(tmp_path, "dual2.sqlite"),
                       small_model="sm-model", large_model="lg-model",
                       cognitive_budget_ms=0.0)
    gw2 = Gateway(cfg2, TraceStore(cfg2.db_path), provider=dual)
    hard = _chat(gw2, "hi", cache_mode="off")
    assert hard.route_chosen != ROUTE_SMALL
    assert large.models == ["lg-model"]


def test_store_migrates_legacy_decisions_schema(tmp_path):
    import sqlite3

    from aegis.schema import Decision

    path = os.path.join(tmp_path, "legacy.sqlite")
    conn = sqlite3.connect(path)
    conn.execute(
        """CREATE TABLE decisions (
             span_id TEXT PRIMARY KEY, trace_id TEXT, cache_result TEXT, similarity REAL,
             verifier_pass INTEGER, route_chosen TEXT, policy_applied TEXT, shadow INTEGER,
             fail_open INTEGER)"""
    )
    conn.execute(
        "INSERT INTO decisions VALUES ('sp_old','tr1','miss',0.0,NULL,'large',NULL,1,0)"
    )
    conn.commit()
    conn.close()

    store = TraceStore(path)  # opening migrates additively
    old = store.decision_for("sp_old")
    assert old is not None
    assert old.cognitive_latency_ms == 0.0 and old.budget_exceeded is False
    assert old.stage_latency_ms == {}

    store.add_decision(Decision(
        span_id="sp_new", trace_id="tr1", cache_result="miss",
        cognitive_latency_ms=1.25, budget_exceeded=True,
        stage_latency_ms={"embed_ms": 0.5, "total_ms": 1.25},
    ))
    new = store.decision_for("sp_new")
    assert new is not None
    assert new.cognitive_latency_ms == pytest.approx(1.25)
    assert new.budget_exceeded is True
    assert new.stage_latency_ms["total_ms"] == pytest.approx(1.25)
