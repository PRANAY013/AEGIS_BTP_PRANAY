"""M3 miner: cache/prune policies, round-trip, ablation without networkx."""
from __future__ import annotations

import importlib.util

from conftest import FakeGateway, fp_for

from aegis import miner
from aegis.config import AegisConfig
from aegis.workload import MockAgent, run_workload
from aegis.policy import load_policies, save_policies
from aegis.schema import (
    ACTION_CACHE_ELIGIBLE,
    ACTION_PRUNE_RECOMMEND,
)
from aegis.store import TraceStore
from aegis.workload import Scenario


def _mk(task, steps):
    return Scenario(task=task, steps=steps, tier="A",
                    labels={"dup_group": None, "hard": False,
                            "injected_failures": [], "redundant": False})


def _build_store(tmp_path):
    """A store with a duplicated fingerprint (x4) and a redundant subpath (x4)."""
    store = TraceStore(str(tmp_path / "m.sqlite"))
    agent = MockAgent(FakeGateway(store), store)
    dup_prompt = "what is the capital of france"
    scenarios = []
    for _ in range(4):
        scenarios.append(_mk("dup", [
            {"type": "tool", "tool": "search", "args": {"q": "france"}},
            {"type": "tool", "tool": "search", "args": {"q": "france"}},  # redundant
            {"type": "llm", "prompt": dup_prompt},
        ]))
    # a few unique traces to add noise
    for i in range(3):
        scenarios.append(_mk(f"u{i}", [
            {"type": "tool", "tool": "calc", "args": {"n": i}},
            {"type": "llm", "prompt": f"unique question {i}"},
        ]))
    run_workload(agent, scenarios)
    return store, dup_prompt


def test_cache_eligible_policy(tmp_path):
    store, dup_prompt = _build_store(tmp_path)
    policies = miner.mine_policies(store, min_support=3)
    cache = [p for p in policies if p.action == ACTION_CACHE_ELIGIBLE]
    assert cache, "expected a cache-eligible policy for the x4 duplicated prompt"
    conds = [p.condition for p in cache]
    assert {"request_fingerprint": fp_for(dup_prompt)} in conds
    hit = next(p for p in cache if p.condition["request_fingerprint"] == fp_for(dup_prompt))
    assert hit.expected_effect["seen"] == 4
    assert 0.0 < hit.confidence <= 1.0


def test_prune_recommend_policy(tmp_path):
    store, _ = _build_store(tmp_path)
    policies = miner.mine_policies(store, min_support=3)
    prune = [p for p in policies if p.action == ACTION_PRUNE_RECOMMEND]
    assert prune, "expected a prune-recommend policy for the redundant subpath"
    assert {"tool_subpath": ["tool:search", "tool:search"]} in [p.condition for p in prune]


def test_min_support_gate(tmp_path):
    store, _ = _build_store(tmp_path)
    # with a support above the planted frequency (4), nothing should surface
    assert miner.mine_policies(store, min_support=99) == []


def test_save_load_round_trip(tmp_path):
    store, _ = _build_store(tmp_path)
    policies = miner.mine_policies(store, min_support=3)
    path = str(tmp_path / "policies.json")
    save_policies(path, policies)
    loaded = load_policies(path)
    import json
    assert len(loaded) == len(policies)
    key = lambda ps: sorted(json.dumps(p.condition, sort_keys=True) for p in ps)
    assert key(loaded) == key(policies)


def test_run_persists_to_config_path(tmp_path):
    store, _ = _build_store(tmp_path)
    cfg = AegisConfig(policy_path=str(tmp_path / "out" / "policies.json"))
    policies = miner.run(store, cfg)
    assert load_policies(cfg.policy_path)
    assert len(load_policies(cfg.policy_path)) == len(policies)


def test_build_graph_and_failure_report(tmp_path):
    store, _ = _build_store(tmp_path)
    g = miner.build_graph(store)
    assert g["n_traces"] == 7
    assert "tool:search" in g["nodes"]
    assert any("tool:search->tool:search" == k for k in g["edges"])

    report = miner.failure_report(store)
    assert report["redundant_subpaths"].get("tool:search->tool:search", 0) >= 4


def test_ablation_runs_and_reports_validity(tmp_path):
    # Runs whether or not networkx/node2vec are installed: real Node2Vec when the
    # `graph` extra is present, numpy structural-feature fallback otherwise. Either
    # way it must return cluster-validity metrics (RQ1 learned arm).
    store, _ = _build_store(tmp_path)
    result = miner.node2vec_ablation(store, dim=16, k_clusters=3, seed=42)
    expected = "node2vec" if importlib.util.find_spec("node2vec") else "fallback_ngram"
    assert result["method"] == expected
    assert result["n_items"] == 7
    assert isinstance(result["silhouette"], float)
    assert isinstance(result["stability_ari"], float)
    assert -1.0 <= result["silhouette"] <= 1.0
    assert len(result["assignments"]) == 7


def test_jaccard_both_empty_is_zero():
    # No signals from either arm is *no evidence* of overlap, not perfect (1.0)
    # overlap — otherwise an empty store falsely reads as perfect RQ1 agreement.
    assert miner._jaccard(set(), set()) == 0.0
    # sanity: a genuinely identical non-empty pair is still 1.0
    assert miner._jaccard({"a", "b"}, {"a", "b"}) == 1.0


def test_ablation_selects_k_and_uses_many_seeds(tmp_path):
    # K is chosen by silhouette over a small range (not hardcoded), and cluster
    # stability is estimated over >= 10 seeds rather than the old 2-seed noise.
    store, _ = _build_store(tmp_path)
    result = miner.node2vec_ablation(store, dim=16, seed=42)
    assert result["n_stability_seeds"] >= 10
    assert 2 <= result["k_selected"] <= 6
    assert -1.0 <= result["stability_ari"] <= 1.0


def test_compare_methods_reports_both_arms(tmp_path):
    store, _ = _build_store(tmp_path)
    cfg = AegisConfig()
    cmp = miner.compare_methods(store, cfg, min_support=3)
    assert cmp["interpretable"]["cache"] >= 1
    assert cmp["interpretable"]["prune"] >= 1
    assert cmp["ablation"]["method"] in ("node2vec", "fallback_ngram")
    assert 0.0 <= cmp["overlap"]["cache_jaccard"] <= 1.0
    assert 0.0 <= cmp["overlap"]["prune_jaccard"] <= 1.0


def test_load_policies_accepts_list_object_and_rejects_malformed(tmp_path):
    import json
    import pytest

    pol = {"policy_id": "p1", "scope": "all", "condition": {},
           "action": ACTION_CACHE_ELIGIBLE}
    path = tmp_path / "policies.json"
    path.write_text(json.dumps([pol]))
    assert [p.policy_id for p in load_policies(str(path))] == ["p1"]
    path.write_text(json.dumps({"policies": [pol]}))
    assert [p.policy_id for p in load_policies(str(path))] == ["p1"]
    path.write_text(json.dumps([]))
    assert load_policies(str(path)) == []
    path.write_text("{not-json")
    with pytest.raises(ValueError):
        load_policies(str(path))
    path.write_text(json.dumps({"policies": "not-a-list"}))
    with pytest.raises(ValueError):
        load_policies(str(path))
