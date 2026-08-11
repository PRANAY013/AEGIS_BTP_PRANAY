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
