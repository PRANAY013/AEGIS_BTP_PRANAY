"""Unit tests for the M2 cache layer (verifier, exact cache, semantic cache)."""
from __future__ import annotations

import sys
import time

import pytest

from aegis.ann import get_index
from aegis.cache import ExactCache, HeuristicVerifier, SemanticCache
from aegis.config import AegisConfig
from aegis.embeddings import get_embedder
from aegis.providers import ChatResponse


# --------------------------------------------------------------- verifier
def test_verifier_accepts_near_duplicate():
    v = HeuristicVerifier()
    assert v.verify("What is the capital of France?", "What is the capital of France")


def test_verifier_rejects_number_diff():
    v = HeuristicVerifier()
    assert not v.verify("Please add 2 and 3", "Please add 2 and 4")


def test_verifier_rejects_negation_diff():
    v = HeuristicVerifier()
    assert not v.verify("Is tap water safe to drink", "Is tap water not safe to drink")


def test_verifier_rejects_entity_diff():
    v = HeuristicVerifier()
    assert not v.verify("What is the capital of France", "What is the capital of Germany")


def test_verifier_rejects_word_order_swap():
    v = HeuristicVerifier()
    assert not v.verify(
        "the quarterly report shows profit before tax adjustments",
        "the quarterly report shows tax before profit adjustments",
    )


def test_verifier_rejects_numeric_order_swap():
    v = HeuristicVerifier()
    assert not v.verify("convert 100 USD to EUR", "convert 100 EUR to USD")


def test_verifier_checks_tool_schema_fingerprint():
    v = HeuristicVerifier()
    tools_a = [{"type": "function", "function": {"name": "lookup", "parameters": {}}}]
    tools_b = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
    assert not v.verify("same text", "same text", tools_a=tools_a, tools_b=tools_b)
    assert v.verify("same text", "same text", tools_a=tools_a, tools_b=tools_a)
    assert not v.verify("same text", "same text", tools_a=tools_a)  # missing side


# --------------------------------------------------------------- exact cache
def _resp(text="hello", cost=0.01):
    return ChatResponse(text=text, model="mock-large", tokens_in=5, tokens_out=5, cost=cost)


def test_exact_cache_get_put_roundtrip():
    cache = ExactCache(AegisConfig())
    assert cache.get("k1") is None
    cache.put("k1", _resp("world"))
    got = cache.get("k1")
    assert got is not None and got.text == "world"


def test_exact_cache_ttl_expiry():
    cfg = AegisConfig(cache_ttl_s=0.05)
    cache = ExactCache(cfg)
    cache.put("k", _resp())
    assert cache.get("k") is not None
    time.sleep(0.06)
    assert cache.get("k") is None  # expired


def test_exact_cache_lru_eviction():
    cfg = AegisConfig(cache_max_entries=2)
    cache = ExactCache(cfg)
    cache.put("a", _resp("a"))
    cache.put("b", _resp("b"))
    cache.get("a")            # touch 'a' so 'b' is now the LRU
    cache.put("c", _resp("c"))  # evicts 'b'
    assert cache.get("a") is not None
    assert cache.get("c") is not None
    assert cache.get("b") is None


# --------------------------------------------------------------- semantic cache
def _semantic_cache(cfg=None):
    cfg = cfg or AegisConfig()
    emb = get_embedder(cfg)
    idx = get_index(cfg, emb.dim)
    return SemanticCache(emb, idx, cfg.similarity_threshold, HeuristicVerifier(),
                         ttl_s=cfg.cache_ttl_s), emb


def test_semantic_empty_index_is_miss():
    sc, emb = _semantic_cache()
    hit, resp, sim, matched, vp = sc.lookup("anything", emb.embed("anything"))
    assert hit is False and resp is None and sim == 0.0 and matched is None and vp is None


def test_semantic_near_duplicate_hits():
    sc, emb = _semantic_cache()
    q1 = "What is the capital of France?"
    sc.put(q1, emb.embed(q1), _resp("Paris", cost=0.02))
    q2 = "What is the capital of France"
    hit, resp, sim, matched, vp = sc.lookup(q2, emb.embed(q2))
    assert hit is True
    assert resp.text == "Paris"
    assert sim >= sc.threshold
    assert vp is True
    assert matched == q1


def test_semantic_minimal_pair_rejected_by_verifier():
    """A near-duplicate with a differing number clears the ANN threshold but the
    verifier must reject it -> hit False, verifier_pass False, similarity reported."""
    sc, emb = _semantic_cache()
    q1 = "Please add 2 and 3"
    sc.put(q1, emb.embed(q1), _resp("5"))
    q2 = "Please add 2 and 4"
    hit, resp, sim, matched, vp = sc.lookup(q2, emb.embed(q2))
    assert sim >= sc.threshold          # similar enough to be a candidate
    assert hit is False                 # ...but rejected
    assert resp is None
    assert vp is False


def test_semantic_below_threshold_is_miss_with_none_verifier():
    sc, emb = _semantic_cache()
    q1 = "hello there friend"
    sc.put(q1, emb.embed(q1), _resp())
    q2 = "quantum chromodynamics lecture notes"
    hit, resp, sim, matched, vp = sc.lookup(q2, emb.embed(q2))
    assert hit is False
    assert sim < sc.threshold
    assert vp is None  # verifier never consulted below threshold


def test_semantic_ttl_expiry_is_miss():
    cfg = AegisConfig(cache_ttl_s=0.05)
    sc, emb = _semantic_cache(cfg)
    q = "What is the capital of France?"
    sc.put(q, emb.embed(q), _resp("Paris"))
    time.sleep(0.06)
    hit, resp, sim, matched, vp = sc.lookup(q, emb.embed(q))
    assert hit is False and resp is None


def test_semantic_cache_tool_schema_mutation_is_rejected():
    sc, emb = _semantic_cache()
    q = "What is the weather in Paris?"
    tools_a = [{"type": "function", "function": {"name": "weather", "parameters": {}}}]
    tools_b = [{"type": "function", "function": {"name": "weather", "parameters": {"type": "object"}}}]
    sc.put(q, emb.embed(q), _resp("sunny"), scope="same-scope", tools=tools_a)
    hit, _resp_, _sim, _m, vp = sc.lookup(q, emb.embed(q), scope="same-scope", tools=tools_b)
    assert hit is False and vp is False
    hit, _resp_, _sim, _m, vp = sc.lookup(q, emb.embed(q), scope="same-scope", tools=tools_a)
    assert hit is True and vp is True


def test_semantic_cache_scope_isolation():
    sc, emb = _semantic_cache()
    q1 = "What is the capital of France?"
    q2 = "What is the capital of France"
    sc.put(q1, emb.embed(q1), _resp("Paris"), scope="agent-a")
    # Near-duplicate in a different isolation scope must NOT hit.
    hit, resp, _sim, _matched, _vp = sc.lookup(q2, emb.embed(q2), scope="agent-b")
    assert hit is False and resp is None
    # Same scope still hits.
    hit, resp, _sim, _matched, _vp = sc.lookup(q2, emb.embed(q2), scope="agent-a")
    assert hit is True and resp.text == "Paris"


def test_exact_cache_redis_failure_is_loud(monkeypatch):
    monkeypatch.setitem(sys.modules, "redis", None)  # simulate redis not installed
    cfg = AegisConfig(cache_store="redis", redis_url="redis://localhost:6379/0")
    with pytest.raises(RuntimeError, match="Redis is unavailable"):
        ExactCache(cfg)
