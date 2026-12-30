"""End-to-end smoke test: the full `aegis bench` pipeline must run and produce
a well-formed KPI bundle + HTML report. Locks in cross-module integration."""
from __future__ import annotations

import json
import os
import dataclasses

import pytest

from aegis.cli import (
    _grouped_split,
    _grouped_split_three,
    _judge_eval,
    _offline_mock_config,
    _prompt_groups_from_scenarios,
    _prompts_from_scenarios,
    main,
)
from aegis.config import AegisConfig
from aegis.workload import generate_tier_b


def test_bench_end_to_end(tmp_path):
    out = str(tmp_path / "artifacts")
    rc = main(["--config", "does-not-exist.toml", "bench", "--n", "40",
               "--seed", "1", "--out", out])
    assert rc == 0

    # artifacts exist
    kpis_path = os.path.join(out, "kpis.json")
    report_path = os.path.join(out, "report.html")
    assert os.path.exists(kpis_path)
    assert os.path.exists(report_path)
    assert os.path.getsize(report_path) > 1000

    bundle = json.load(open(kpis_path))
    for key in ("kpis", "safety", "regression", "rq1", "gateway_metrics", "plane_a"):
        assert key in bundle, key

    kpis = bundle["kpis"]
    assert "headline" in kpis and "cost_saved_pct" in kpis["headline"]
    # deterministic pipeline: two identical treatment runs must not regress
    assert bundle["regression"]["n_regressed"] == 0
    # a cache hit-rate in [0,1]; cost saved is non-negative
    hit = kpis["headline"]["cache_hit_rate"]["value"]
    assert 0.0 <= hit <= 1.0
    assert kpis["headline"]["cost_saved_pct"]["value"] >= 0.0
    # false-hit rate is measured and reported
    assert "false_hit_rate" in kpis["headline"]


def test_bench_ignores_real_provider_from_env(tmp_path, monkeypatch):
    """Synthetic bench pinning must survive a developer's hosted .env overlay."""
    monkeypatch.setenv("AEGIS_PROVIDER", "openai")
    monkeypatch.setenv("AEGIS_SMALL_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setenv("AEGIS_LARGE_MODEL", "openai/gpt-oss-120b")
    out = str(tmp_path / "artifacts")
    rc = main(["bench", "--n", "40", "--seed", "42", "--out", out])
    assert rc == 0
    bundle = json.load(open(os.path.join(out, "kpis.json")))
    # MockProvider degrades hard prompts only for 'mock-small'; a leaked real
    # model name would silently produce a vacuous 0.0 quality delta.
    assert bundle["kpis"]["headline"]["downroute_quality_delta"]["value"] > 0.0


def test_bench_is_reproducible(tmp_path):
    """Same seed -> identical headline cost-saved (determinism guarantee)."""
    a = str(tmp_path / "a"); b = str(tmp_path / "b")
    main(["bench", "--n", "40", "--seed", "7", "--out", a])
    main(["bench", "--n", "40", "--seed", "7", "--out", b])
    ka = json.load(open(os.path.join(a, "kpis.json")))["kpis"]["headline"]
    kb = json.load(open(os.path.join(b, "kpis.json")))["kpis"]["headline"]
    assert ka["cost_saved_pct"]["value"] == kb["cost_saved_pct"]["value"]
    assert ka["cache_hit_rate"]["value"] == kb["cache_hit_rate"]["value"]


def test_grouped_split_keeps_prompt_groups_together():
    groups = ["g1", "g1", "g2", "g2", "g3", "g3", "g4", "g4", "g5", "g5"]
    dev, test = _grouped_split(groups, seed=7)
    assert dev and test
    assert set(groups[i] for i in dev).isdisjoint({groups[i] for i in test})
    assert sorted(dev + test) == list(range(len(groups)))
    assert _grouped_split(groups, seed=7) == (dev, test)


def test_grouped_split_three_is_group_disjoint_and_stratified():
    groups = [f"g{i % 20}" for i in range(200)]
    labels = [i % 2 for i in range(200)]
    tr, cal, te = _grouped_split_three(groups, labels=labels, seed=42)
    assert set(groups[i] for i in tr).isdisjoint({groups[i] for i in cal})
    assert set(groups[i] for i in tr).isdisjoint({groups[i] for i in te})
    assert set(groups[i] for i in cal).isdisjoint({groups[i] for i in te})
    assert sorted(tr + cal + te) == list(range(200))
    assert len({labels[i] for i in tr}) == 2
    assert len({labels[i] for i in cal}) == 2
    assert len({labels[i] for i in te}) == 2
    assert _grouped_split_three(groups, labels=labels, seed=42) == (tr, cal, te)


def test_judge_eval_rq3_gates_on_grouped_mock_split():
    cfg = _offline_mock_config(None, 42)
    scenarios = generate_tier_b(300, seed=42)
    prompts = _prompts_from_scenarios(scenarios)
    groups = _prompt_groups_from_scenarios(scenarios)
    res = _judge_eval(cfg, prompts, seed=42, groups=groups)
    assert res is not None
    # H2 gate: post-scaling ECE < 0.05 on group-disjoint test (>= 8 groups)
    assert res["calibration"]["ece"] < 0.05
    assert res["calibration_raw"]["ece"] >= res["calibration"]["ece"]
    assert res["n_test_groups"] >= 8
    assert res["temperature"] > 0.0
    assert res["conformal"]["alpha"] == 0.1
    assert 0.0 <= res["conformal"]["coverage"] <= 1.0


def test_judge_eval_refuses_mock_gold_on_real_provider():
    cfg = dataclasses.replace(AegisConfig(), provider="local")
    with pytest.raises(RuntimeError, match="gold labels"):
        _judge_eval(cfg, ["q1", "q2"])


def test_sweep_reports_across_seed_cis(tmp_path):
    out = str(tmp_path / "sweep")
    # explicit --seeds must be honored (default is now 10)
    rc = main(["sweep", "--n", "30", "--seed", "1", "--seeds", "3", "--out", out])
    assert rc == 0
    s = json.load(open(os.path.join(out, "sweep.json")))
    assert s["seeds"] == [1, 2, 3]
    # t-based across-seed CIs on the variance-bearing headline KPIs
    for k in ("cost_saved_pct", "cache_hit_rate", "downroute_quality_delta"):
        assert k in s and "mean" in s[k] and "lo" in s[k] and "hi" in s[k]
        assert s[k]["ci_method"] == "t-based 95%"
        assert "sd" in s[k]
        assert len(s[k]["values"]) == 3
        assert s[k]["lo"] <= s[k]["mean"] <= s[k]["hi"]
    # false-hit is structurally constant: reported with mean/SD + values, no fake CI
    fh = s["false_hit_rate"]
    assert "mean" in fh and "sd" in fh and len(fh["values"]) == 3
    assert "lo" not in fh and "hi" not in fh
    assert isinstance(fh["constant"], bool) and "note" in fh
