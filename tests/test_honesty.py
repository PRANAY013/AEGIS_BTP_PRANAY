"""Regression tests for the honesty/correctness fixes from the adversarial audit:
strengthened verifier, non-circular false-hit rate, Tier-B external-validity
corpus, gold-label plumbing, and honest latency (break-even)."""
from __future__ import annotations

import json

from aegis.cache import HeuristicVerifier
from aegis.config import AegisConfig
from aegis.eval_plane_a import replay_decision_layer
from aegis.eval_plane_b import false_hit_eval
from aegis.gold import gold_label, load_gold
from aegis.workload import adversarial_pairs, generate_tier_b


def test_verifier_rejects_antonym_tense_entity_but_allows_formatting():
    v = HeuristicVerifier()
    # safe: formatting-only difference (same content tokens) -> allow
    assert v.verify("What is the capital of France?", "what is the capital of France ?")
    # unsafe: antonym / tense / entity / number / negation -> reject
    assert not v.verify("increase the revenue value", "decrease the revenue value")
    assert not v.verify("what is the capital of France", "what was the capital of France")
    assert not v.verify("capital of France", "capital of Germany")
    assert not v.verify("add 2 and 3", "add 2 and 4")
    assert not v.verify("is it safe", "is it not safe")


def test_false_hit_rate_is_below_target_with_honest_eval():
    # H3 gate: upgraded Stage-1 verifier blocks all adversarial minimal pairs
    # (numbers, negation, entity, antonym, tense, word order) while still serving
    # formatting-only near-duplicates. Non-circularity is covered by
    # test_false_hit_eval_detects_false_hit_when_verifier_passes.
    res = false_hit_eval(adversarial_pairs(40, seed=42), AegisConfig())
    assert res["n"] == 40
    assert res["false_hit_rate"] < 0.05
    assert res["hits"] > 0  # safe formatting/identical pairs still hit


def test_tier_b_is_deterministic_with_emergent_duplication():
    a = generate_tier_b(150, seed=42)
    b = generate_tier_b(150, seed=42)
    assert [s.task for s in a] == [s.task for s in b]
    # duplication EMERGES from Zipf popularity (we never set a rate)
    prompts = [st["prompt"] for s in a for st in s.steps if st["type"] == "llm"]
    assert len(set(prompts)) < len(prompts)  # genuine repeats exist
    for s in a:
        assert s.tier == "B" and s.labels.get("dup_group") is not None


def test_gold_label_loader_and_fallback(tmp_path):
    p = tmp_path / "gold.json"
    p.write_text(json.dumps({"ANS::human": 1, "bad-answer": 0}))
    gm = load_gold(str(p))
    assert gm == {"ANS::human": 1, "bad-answer": 0}
    assert gold_label("ANS::human", gm) == 1
    # fallback to the exact mock oracle when not in the human map
    assert gold_label("ANS::abc", None) == 1              # canonical -> good
    assert gold_label("ANS::abc::DEGRADED", None) == 0    # degraded -> bad


def test_latency_break_even_reported(tmp_path):
    from aegis.gateway import Gateway
    from aegis.mock_agent import MockAgent, run_workload
    from aegis.store import TraceStore
    import dataclasses

    cfg = dataclasses.replace(AegisConfig(), default_cache_mode="off", db_path=str(tmp_path / "b.sqlite"))
    store = TraceStore(cfg.db_path)
    run_workload(MockAgent(Gateway(cfg, store), store), generate_tier_b(60, seed=1))
    pa = replay_decision_layer(store, cfg)
    assert "break_even_hit_rate" in pa and pa["break_even_hit_rate"] > 0.0
    assert pa["latency_p95_baseline_ms"] >= pa["latency_p50_baseline_ms"]
