"""Integration tests for M2 · AgentGate (Gateway.chat contract)."""
from __future__ import annotations

import os

import pytest

from aegis.config import AegisConfig
from aegis.gateway import ChatResult, Gateway
from aegis.providers import ChatResponse
from aegis.schema import (
    CACHE_EXACT_HIT,
    CACHE_MISS,
    CACHE_SEMANTIC_HIT,
    ROUTE_LARGE,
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
    assert second.route_chosen == ROUTE_LARGE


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


def test_fail_open_never_raises(tmp_path):
    cfg = AegisConfig(db_path=os.path.join(tmp_path, "t.sqlite"))
    store = TraceStore(cfg.db_path)
    gw = Gateway(cfg, store, provider=_RaisingProvider())
    res = _chat(gw, "anything", cache_mode="exact")
    assert res.fail_open is True
    assert isinstance(res, ChatResult)
    # still records a span + decision flagged fail-open
    dec = store.decision_for(res.span_id)
    assert dec is not None and dec.fail_open is True
    assert gw.metrics()["fail_open_count"] == 1


class _PartiallyRaisingProvider:
    """Raises on the internal path but the direct fail-open call succeeds."""

    def __init__(self):
        self.calls = 0

    def complete(self, request):
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("transient internal error")
        return ChatResponse(text="recovered", model=request.model, tokens_in=1,
                            tokens_out=1, cost=0.001)


def test_fail_open_serves_direct_provider_result(tmp_path):
    cfg = AegisConfig(db_path=os.path.join(tmp_path, "t.sqlite"))
    store = TraceStore(cfg.db_path)
    gw = Gateway(cfg, store, provider=_PartiallyRaisingProvider())
    res = _chat(gw, "anything", cache_mode="exact")
    assert res.fail_open is True
    assert res.response.text == "recovered"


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
    cfg = AegisConfig(db_path=os.path.join(tmp_path, "t.sqlite"))
    store = TraceStore(cfg.db_path)
    gw = Gateway(cfg, store, provider=_RaisingProvider())
    _chat(gw, "boom", cache_mode="exact")             # 1 request, all fail open
    with caplog.at_level("WARNING", logger="aegis.gateway"):
        m = gw.metrics()
    assert m["fail_open_rate"] == pytest.approx(1.0)   # 1/1
    # over the 0.25 threshold -> a WARNING is emitted at report time
    assert any("fail_open_rate" in rec.message for rec in caplog.records)


def test_fail_open_logs_warning_with_traceback(tmp_path, caplog):
    cfg = AegisConfig(db_path=os.path.join(tmp_path, "t.sqlite"))
    store = TraceStore(cfg.db_path)
    gw = Gateway(cfg, store, provider=_RaisingProvider())
    with caplog.at_level("WARNING", logger="aegis.gateway"):
        _chat(gw, "boom", cache_mode="exact")
    # both the outer chat except and inner _fail_open branch log with exc_info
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
