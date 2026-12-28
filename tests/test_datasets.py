"""Tests for the REAL-trace loader (M?/external-validity path) and real_bench.

Verifies that the bundled sample loads into Scenarios, that the MEASURED natural
duplication rate is realistic (low — NOT the ~79% of a synthetic worst case),
that loading is deterministic, and that `real_bench.run_corpus_bench` runs the
full pipeline over real traces on the offline mock provider and returns a KPI
bundle with a `cost_saved_pct`. The ST/embed path is skip-guarded.
"""
from __future__ import annotations

import dataclasses
import os

import pytest

from aegis.config import AegisConfig
from aegis.datasets import (
    TIER_REAL,
    corpus_stats,
    llm_items,
    llm_prompts,
    load_trace_corpus,
)
from aegis import real_bench

# Bundled sample lives at <repo>/data/sample_traces.jsonl
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SAMPLE = os.path.join(_REPO_ROOT, "data", "sample_traces.jsonl")


def test_sample_file_exists():
    assert os.path.exists(_SAMPLE), f"missing bundled sample: {_SAMPLE}"


def test_load_produces_scenarios():
    scenarios = load_trace_corpus(_SAMPLE)
    assert len(scenarios) > 0
    for sc in scenarios:
        assert sc.tier == TIER_REAL
        # minimal plan -> llm shape: exactly one plan, >=1 llm step
        kinds = [s.get("type") for s in sc.steps]
        assert kinds[0] == "plan"
        assert kinds.count("llm") >= 1
        # nothing injected: held-out labels carry no planted signal
        assert sc.labels["injected_failures"] == []
        assert sc.labels["dup_group"] is None


def test_corpus_stats_realistic_duplication():
    scenarios = load_trace_corpus(_SAMPLE)
    stats = corpus_stats(scenarios)
    assert stats["n_prompts"] > 0
    assert stats["n_unique_prompts"] <= stats["n_prompts"]
    dup = stats["natural_duplication_rate"]
    # A realistic corpus has SOME repeats but is nowhere near the ~79% of an
    # engineered/synthetic worst case. Assert a plausible low-but-nonzero band.
    assert 0.0 < dup < 0.5, dup


def test_load_is_deterministic():
    a = load_trace_corpus(_SAMPLE)
    b = load_trace_corpus(_SAMPLE)
    assert [s.task for s in a] == [s.task for s in b]
    assert llm_prompts(a) == llm_prompts(b)
    assert corpus_stats(a) == corpus_stats(b)


def test_robust_to_malformed_lines(tmp_path):
    p = tmp_path / "messy.jsonl"
    p.write_text(
        "\n"  # blank line
        "not json at all\n"
        '{"messages": [{"role": "user", "content": "hello there"}]}\n'
        '{"messages": []}\n'  # no user turn
        '{"conversations": [{"from": "human", "value": "sharegpt style"}]}\n'
        '{"unexpected": "shape"}\n'
        "42\n"  # valid json, wrong type
    )
    scenarios = load_trace_corpus(str(p))
    # only the two well-formed, user-bearing records survive
    prompts = llm_prompts(scenarios)
    assert prompts == ["hello there", "sharegpt style"]


def test_sharegpt_shape(tmp_path):
    p = tmp_path / "sg.jsonl"
    p.write_text(
        '{"conversations": [{"from": "human", "value": "q1"}, '
        '{"from": "gpt", "value": "a1"}, {"from": "human", "value": "q2"}]}\n'
    )
    scenarios = load_trace_corpus(str(p))
    assert len(scenarios) == 1
    assert llm_prompts(scenarios) == ["q1", "q2"]


def test_multi_turn_history_preserved_per_turn(tmp_path):
    p = tmp_path / "mt.jsonl"
    p.write_text(
        '{"messages": ['
        '{"role": "system", "content": "sys rule"},'
        '{"role": "user", "content": "q1"},'
        '{"role": "assistant", "content": "a1"},'
        '{"role": "tool", "tool_call_id": "c1", "content": "tool result"},'
        '{"role": "user", "content": [{"type": "text", "text": "q2"}]}'
        ']}\n'
        '{"conversations": ['
        '{"from": "system", "value": "sg sys"},'
        '{"from": "human", "value": "h1"},'
        '{"from": "gpt", "value": "g1"},'
        '{"from": "human", "value": "h2"}'
        ']}\n'
    )
    scenarios = load_trace_corpus(str(p))
    assert len(scenarios) == 2
    items = llm_items(scenarios)
    assert [it["prompt"] for it in items] == ["q1", "q2", "h1", "h2"]
    # second turn includes system + assistant + tool + prior user history
    msgs = items[1]["messages"]
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "tool", "user"]
    assert msgs[0]["content"] == "sys rule"
    assert msgs[2]["content"] == "a1"
    assert msgs[3]["tool_call_id"] == "c1"
    assert msgs[-1]["content"] == [{"type": "text", "text": "q2"}]
    # ShareGPT shape also preserves history with mapped roles
    sg = items[3]["messages"]
    assert [m["role"] for m in sg] == ["system", "user", "assistant", "user"]
    assert sg[0]["content"] == "sg sys" and sg[2]["content"] == "g1"


def test_expected_labels_propagated_for_oracles(tmp_path):
    p = tmp_path / "labeled.jsonl"
    p.write_text(
        '{"messages": [{"role": "user", "content": "2+2?"}], "expected": "4"}\n'
        '{"messages": [{"role": "user", "content": "q1"},'
        ' {"role": "assistant", "content": "a1"},'
        ' {"role": "user", "content": "q2"}],'
        ' "expected_answers": ["1", "2"]}\n'
    )
    items = llm_items(load_trace_corpus(str(p)))
    assert [it.get("expected") for it in items] == ["4", "1", "2"]


def test_run_corpus_bench_fails_before_calls_without_oracle(tmp_path):
    scenarios = load_trace_corpus(_SAMPLE)
    cfg = dataclasses.replace(
        AegisConfig.load("does-not-exist.toml"), provider="local", seed=1,
    )
    out = tmp_path / "never-created"
    with pytest.raises(RuntimeError, match="explicit TaskOracle"):
        real_bench.run_corpus_bench(scenarios, cfg, str(out))
    assert not out.exists()


def test_exact_oracle_rejects_unlabeled_items_before_calls(tmp_path):
    from aegis.eval_plane_b import ExactMatchOracle

    scenarios = load_trace_corpus(_SAMPLE)
    cfg = dataclasses.replace(
        AegisConfig.load("does-not-exist.toml"), provider="local", seed=1,
    )
    out = tmp_path / "never-created"
    with pytest.raises(RuntimeError, match="expected"):
        real_bench.run_corpus_bench(
            scenarios, cfg, str(out), oracle=ExactMatchOracle()
        )
    assert not out.exists()


def test_run_corpus_bench_accepts_explicit_oracle_offline(tmp_path):
    from aegis.eval_plane_b import ExactMatchOracle

    scenarios = load_trace_corpus(_SAMPLE)
    cfg = dataclasses.replace(
        AegisConfig.load("does-not-exist.toml"),
        provider="mock", embedder="hashing", seed=1,
    )
    for sc in scenarios:
        for step in sc.steps:
            if step.get("type") == "llm":
                step["expected"] = "x"
    bundle = real_bench.run_corpus_bench(
        scenarios, cfg, str(tmp_path / "oracle"), oracle=ExactMatchOracle()
    )
    assert bundle["kpis"]["headline"]["downroute_quality_delta"]["n"] > 0


def test_run_corpus_bench_passes_structured_messages_to_quality(tmp_path, monkeypatch):
    scenarios = load_trace_corpus(_SAMPLE)
    cfg = dataclasses.replace(
        AegisConfig.load("does-not-exist.toml"),
        provider="mock", embedder="hashing", seed=1,
    )
    seen = {}
    real_quality = real_bench.quality_eval

    def spy(items, config, oracle=None):
        seen["items"] = list(items)
        return real_quality(items, config, oracle=oracle)

    monkeypatch.setattr(real_bench, "quality_eval", spy)
    real_bench.run_corpus_bench(scenarios, cfg, str(tmp_path / "real"))
    assert seen["items"]
    assert all("messages" in it and it["messages"] for it in seen["items"])


def test_run_corpus_bench_on_sample(tmp_path):
    """Full pipeline over real traces on the offline mock provider."""
    scenarios = load_trace_corpus(_SAMPLE)
    cfg = dataclasses.replace(
        AegisConfig.load("does-not-exist.toml"),
        provider="mock", embedder="hashing", seed=1,
    )
    out = str(tmp_path / "real")
    bundle = real_bench.run_corpus_bench(scenarios, cfg, out)

    # KPI bundle shape
    assert "kpis" in bundle and "headline" in bundle["kpis"]
    headline = bundle["kpis"]["headline"]
    assert "cost_saved_pct" in headline
    csp = headline["cost_saved_pct"]["value"]
    assert csp >= 0.0

    # cache hit-rate is a measured, bounded quantity
    hit = headline["cache_hit_rate"]["value"]
    assert 0.0 <= hit <= 1.0

    # corpus block is honestly labelled Tier B-real with the MEASURED dup rate
    corpus = bundle["corpus"]
    assert corpus["tier"].startswith("B-real")
    assert 0.0 < corpus["measured_natural_duplication_rate"] < 0.5

    # deterministic pipeline: no regression across the identical rerun
    assert bundle["regression"]["n_regressed"] == 0

    # artifacts were written
    assert os.path.exists(os.path.join(out, "real_kpis.json"))
    assert os.path.exists(os.path.join(out, "real_report.html"))


def test_run_corpus_bench_is_deterministic(tmp_path):
    scenarios = load_trace_corpus(_SAMPLE)
    cfg = dataclasses.replace(
        AegisConfig.load("does-not-exist.toml"),
        provider="mock", embedder="hashing", seed=3,
    )
    a = real_bench.run_corpus_bench(scenarios, cfg, str(tmp_path / "a"))
    b = real_bench.run_corpus_bench(scenarios, cfg, str(tmp_path / "b"))
    assert a["kpis"]["headline"]["cost_saved_pct"]["value"] == \
        b["kpis"]["headline"]["cost_saved_pct"]["value"]
    assert a["kpis"]["headline"]["cache_hit_rate"]["value"] == \
        b["kpis"]["headline"]["cache_hit_rate"]["value"]


def test_real_bench_strict_refuses_mock(tmp_path):
    rc = real_bench.main([
        "--config", "does-not-exist.toml", "--traces", _SAMPLE,
        "--out", str(tmp_path / "o"), "--provider", "mock", "--strict",
    ])
    assert rc != 0


def test_real_bench_strict_unreachable_provider_nonzero(tmp_path, monkeypatch):
    monkeypatch.setenv("AEGIS_LOCAL_BASE_URL", "http://127.0.0.1:1/v1")
    rc = real_bench.main([
        "--config", "does-not-exist.toml", "--traces", _SAMPLE,
        "--out", str(tmp_path / "o"), "--provider", "local", "--strict",
    ])
    assert rc != 0


def test_real_run_script_strict_exits_nonzero_when_unreachable(tmp_path):
    import subprocess

    script = os.path.join(_REPO_ROOT, "scripts", "real_run.sh")
    env = dict(os.environ)
    env["AEGIS_LOCAL_BASE_URL"] = "http://127.0.0.1:1/v1"
    env["AEGIS_PROVIDER"] = "local"  # isolate from any developer .env
    proc = subprocess.run(
        ["bash", script, "--strict", _SAMPLE, str(tmp_path / "out")],
        cwd=_REPO_ROOT, env=env, capture_output=True, text=True, timeout=20,
    )
    assert proc.returncode != 0
    assert "strict" in (proc.stdout + proc.stderr).lower()


def test_st_embedder_path_if_available(tmp_path):
    """Skip-guarded real-embedding smoke test (only if sentence-transformers)."""
    pytest.importorskip("sentence_transformers")
    scenarios = load_trace_corpus(_SAMPLE)
    cfg = dataclasses.replace(
        AegisConfig.load("does-not-exist.toml"),
        provider="mock", embedder="st", seed=1,
    )
    bundle = real_bench.run_corpus_bench(scenarios, cfg, str(tmp_path / "st"))
    assert bundle["kpis"]["headline"]["cost_saved_pct"]["value"] >= 0.0
    assert bundle["corpus"]["embedder"] == "st"
