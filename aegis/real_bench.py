"""Run the full AEGIS pipeline on a REAL trace corpus (external-validity path).

The offline `aegis bench` command runs on synthetic corpora (mock provider +
hashing embedder). This module is the one-command bridge to REAL external
validity: point it at a JSONL trace file and, optionally, a real local model +
real sentence-transformers embeddings, and it runs the SAME
baseline -> mine -> treatment -> determinism -> eval -> report pipeline that the
synthetic bench uses — only the corpus (and, if you set them, the provider /
embedder) change.

It is deliberately self-contained: it composes only the public AEGIS APIs
(Gateway, MockAgent/run_workload, miner, replay_decision_layer,
safety_invariants, quality_eval, false_hit_eval, compute_kpis, render_report)
and the real-trace loader in :mod:`aegis.datasets`. It does not import any
private helper from the CLI, so it can run any scenario list through the
pipeline.

Offline default: ``provider="mock"`` + ``embedder="hashing"`` -> fully offline,
deterministic, no network (so this file is unit-testable). Set
``provider="local"`` + ``embedder="st"`` (see ``scripts/real_run.sh``) to
measure against a real local model (e.g. Ollama) with real embeddings.

Every output is labelled ``Tier B-real (measured duplication X)`` so a real-data
result is never confused with a synthetic mechanism check.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys

from .config import AegisConfig
from .datasets import TIER_REAL, corpus_stats, llm_items, load_trace_corpus
from .eval_plane_a import (
    harness_regression,
    replay_decision_layer,
    safety_invariants,
)
from .eval_plane_b import ExactMatchOracle, quality_eval
from .gateway import Gateway
from .metrics import compute_kpis
from . import miner
from .mock_agent import MockAgent, run_workload
from .policy import PolicyEngine, load_policies
from .providers import ChatRequest, ProviderError, get_provider
from .report import render_report
from .schema import ROUTE_LARGE
from .store import TraceStore


class _LargeOnlyRouter:
    """Baseline router: always the large model (a true no-optimization baseline).

    Mirrors the baseline router used by ``aegis bench`` so the real-trace
    baseline is an honest no-op (no cache, no down-routing) to measure against.
    """

    def route(self, request):
        return ROUTE_LARGE, 1.0


def run_corpus_bench(scenarios, config, out_dir: str, label: str = "real",
                     oracle=None) -> dict:
    """Run one scenario list end-to-end and return the KPI bundle.

    Pipeline (identical to the synthetic bench, only the corpus differs):
      baseline (no cache, large-only) -> mine policies -> treatment (semantic
      cache + enforced policies) -> rerun for a determinism/regression check ->
      Plane-A replay + safety invariants + Plane-B quality -> tiered KPIs ->
      HTML report.

    Writes ``<label>_kpis.json`` and ``<label>_report.html`` into ``out_dir``
    and returns the bundle. Works offline on the MockProvider and, when the
    config selects ``provider="local"`` + ``embedder="st"``, against a real
    local model with real embeddings — a real provider MUST supply an explicit
    :class:`~aegis.eval_plane_b.TaskOracle` (quality grading never silently
    falls back to mock markers).
    """
    # Fail BEFORE spending any real-model calls: a real provider must have an
    # explicit oracle, and ExactMatchOracle needs labels on every item.
    if getattr(config, "provider", "mock") != "mock" and oracle is None:
        raise RuntimeError(
            f"run_corpus_bench requires an explicit TaskOracle for provider "
            f"{getattr(config, 'provider', None)!r} (e.g. --oracle exact on a "
            "labelled corpus)"
        )
    quality_items = llm_items(scenarios)
    if isinstance(oracle, ExactMatchOracle):
        missing = [i for i, it in enumerate(quality_items)
                   if it.get("expected") is None and it.get("answer") is None]
        if missing:
            raise RuntimeError(
                f"ExactMatchOracle requires an 'expected' label on every item; "
                f"missing on {len(missing)}/{len(quality_items)} items "
                f"(first index {missing[0]})"
            )

    os.makedirs(out_dir, exist_ok=True)
    stats = corpus_stats(scenarios)
    dup_rate = stats["natural_duplication_rate"]
    tier_label = f"{TIER_REAL} (measured duplication {round(dup_rate, 4)})"

    for suffix in ("baseline", "treatment", "rerun"):
        p = os.path.join(out_dir, f"{label}_{suffix}.sqlite")
        if os.path.exists(p):
            os.remove(p)
    pol_path = os.path.join(out_dir, f"{label}_policies.json")
    cfg = dataclasses.replace(config, policy_path=pol_path)

    # --- baseline: no cache, large-only, no policy (a true no-op) ---
    base_cfg = dataclasses.replace(cfg, default_cache_mode="off", policy_enforce=False)
    base_store = TraceStore(os.path.join(out_dir, f"{label}_baseline.sqlite"))
    gw_base = Gateway(base_cfg, base_store, policy_engine=PolicyEngine([], enforce=False))
    gw_base.router = _LargeOnlyRouter()
    run_workload(MockAgent(gw_base, base_store), scenarios)

    # --- mine policies from the baseline traces ---
    policies = miner.run(base_store, cfg)
    failure = miner.failure_report(base_store)

    # --- treatment: semantic cache on, mined policies enforced ---
    treat_cfg = dataclasses.replace(cfg, default_cache_mode="semantic", policy_enforce=True)
    treat_store = TraceStore(os.path.join(out_dir, f"{label}_treatment.sqlite"))
    gw_treat = Gateway(treat_cfg, treat_store,
                       policy_engine=PolicyEngine(load_policies(pol_path), enforce=True))
    run_workload(MockAgent(gw_treat, treat_store), scenarios)

    # --- determinism / harness-regression: rerun, expect identical trajectories ---
    rerun_store = TraceStore(os.path.join(out_dir, f"{label}_rerun.sqlite"))
    gw_rerun = Gateway(treat_cfg, rerun_store,
                       policy_engine=PolicyEngine(load_policies(pol_path), enforce=True))
    run_workload(MockAgent(gw_rerun, rerun_store), scenarios)
    regression = harness_regression(treat_store, rerun_store)

    # --- eval: Plane-A replay (free) + safety invariants + Plane-B quality ---
    plane_a = replay_decision_layer(base_store, cfg)
    safety = safety_invariants(treat_store)
    # Pass full multi-turn message items (not isolated prompt strings) so the
    # quality models see the same context as the gateway workload.
    quality = quality_eval(quality_items, cfg, oracle=oracle)

    gw_metrics = dict(gw_treat.metrics())
    # false_hit is None on purpose: real traces carry no same-answer labels, so a
    # false-hit rate cannot be measured honestly here (unlike the synthetic
    # adversarial minimal-pairs). We report cache hit-rate + quality delta only.
    kpis = compute_kpis(base_store, treat_store, gateway_metrics=gw_metrics,
                        plane_a=plane_a, quality=quality, false_hit=None, config=cfg)

    bundle = {
        "kpis": kpis,
        "safety": safety,
        "regression": regression,
        "failure_report": failure,
        "gateway_metrics": gw_metrics,
        "plane_a": plane_a,
        "policies_summary": {
            "total": len(policies),
            "cache_eligible": sum(1 for p in policies if p.action == "cache-eligible"),
            "prune_recommend": sum(1 for p in policies if p.action == "prune-recommend"),
            "risk_flag": sum(1 for p in policies if p.action == "risk-flag"),
        },
        "corpus": {
            "tier": tier_label,
            "n_conversations": stats["n_conversations"],
            "n_prompts": stats["n_prompts"],
            "n_unique_prompts": stats["n_unique_prompts"],
            "measured_natural_duplication_rate": dup_rate,
            "measured_exact_hit_rate": plane_a.get("exact_hit_rate"),
            "measured_semantic_hit_rate": plane_a.get("semantic_hit_rate"),
            "provider": getattr(config, "provider", "mock"),
            "embedder": getattr(config, "embedder", "hashing"),
            "note": ("REAL external corpus. Duplication/difficulty EMERGE from the "
                     "data (never injected). Offline this runs on the MockProvider "
                     "+ hashing embedder; set provider=local + embedder=st for a "
                     "real model + real embeddings (see scripts/real_run.sh)."),
        },
    }

    with open(os.path.join(out_dir, f"{label}_kpis.json"), "w") as fh:
        json.dump(bundle, fh, indent=2, default=str)
    report_path = render_report(bundle, os.path.join(out_dir, f"{label}_report.html"))
    bundle["report_path"] = report_path

    base_store.close()
    rerun_store.close()
    treat_store.close()
    return bundle


def _v(headline: dict, key: str):
    x = headline.get(key)
    return x.get("value") if isinstance(x, dict) else x


def _preflight_provider(config) -> None:
    """Fail loudly if the configured real provider/model is unreachable."""
    provider = get_provider(config)
    try:
        req = ChatRequest(
            model=config.large_model,
            messages=[{"role": "user", "content": "ping"}],
            max_tokens=1,
        )
        provider.complete(req)
    finally:
        close = getattr(provider, "close", None)
        if callable(close):
            close()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="aegis.real_bench",
        description="Run the AEGIS pipeline on a REAL trace corpus (Tier B-real).",
    )
    parser.add_argument("--traces", required=True,
                        help="path to a JSONL trace file (OpenAI or ShareGPT shape)")
    parser.add_argument("--out", default="artifacts/real",
                        help="output directory for kpis.json + report.html")
    parser.add_argument("--config", default="aegis.toml", help="path to aegis.toml")
    parser.add_argument("--provider", default=None,
                        help="override config provider (e.g. 'local' for Ollama)")
    parser.add_argument("--embedder", default=None,
                        help="override config embedder (e.g. 'st' for real embeddings)")
    parser.add_argument("--seed", type=int, default=None, help="override config seed")
    parser.add_argument("--strict", action="store_true",
                        help="fail non-zero if the real model provider is unreachable "
                             "(never fall back to mock)")
    parser.add_argument("--oracle", choices=["exact"], default=None,
                        help="grading oracle for real-provider quality_eval; 'exact' "
                             "requires an 'expected' label per llm item")
    args = parser.parse_args(argv)

    cfg = AegisConfig.load(args.config)
    overrides = {}
    if args.provider is not None:
        overrides["provider"] = args.provider
    if args.embedder is not None:
        overrides["embedder"] = args.embedder
    if args.seed is not None:
        overrides["seed"] = args.seed
    if overrides:
        cfg = dataclasses.replace(cfg, **overrides)

    if cfg.provider != "mock" and args.oracle is None:
        print(f"[real_bench] provider {cfg.provider!r} requires --oracle (e.g. "
              "--oracle exact with 'expected' labels in the trace file)",
              file=sys.stderr)
        return 2

    if args.strict:
        if cfg.provider == "mock":
            print("[real_bench] --strict requires a real provider (got 'mock'); "
                  "refusing to run offline mock", file=sys.stderr)
            return 2
        try:
            _preflight_provider(cfg)
        except Exception as exc:
            print(f"[real_bench] --strict: provider {cfg.provider!r} is unreachable: "
                  f"{exc}", file=sys.stderr)
            return 2

    scenarios = load_trace_corpus(args.traces)
    if not scenarios:
        print(f"No usable scenarios loaded from {args.traces} "
              f"(empty or all lines malformed).")
        return 1
    stats = corpus_stats(scenarios)

    print(f"[real_bench] loaded {stats['n_conversations']} conversations / "
          f"{stats['n_prompts']} prompts from {args.traces}")
    print(f"[real_bench] provider={cfg.provider} embedder={cfg.embedder} "
          f"(offline default: mock + hashing)")
    print(f"[real_bench] running Tier B-real pipeline -> {args.out}")

    oracle = ExactMatchOracle() if args.oracle == "exact" else None
    try:
        bundle = run_corpus_bench(scenarios, cfg, args.out, oracle=oracle)
    except (RuntimeError, ProviderError, ValueError) as exc:
        print(f"[real_bench] error: {exc}", file=sys.stderr)
        return 1

    headline = bundle["kpis"].get("headline", {})
    corpus = bundle["corpus"]
    print("\n=== AEGIS real-trace bench summary ===")
    print(f"  corpus            : {corpus['tier']}")
    print(f"    conversations   : {corpus['n_conversations']}  prompts: {corpus['n_prompts']}  "
          f"unique: {corpus['n_unique_prompts']}")
    print(f"    natural dup rate: {round(corpus['measured_natural_duplication_rate'], 4)} "
          f"(MEASURED, not injected)")
    print(f"  cost saved %      : {_v(headline, 'cost_saved_pct')}")
    print(f"  cache hit-rate    : {_v(headline, 'cache_hit_rate')}  "
          f"(exact {corpus['measured_exact_hit_rate']} / semantic {corpus['measured_semantic_hit_rate']})")
    print(f"  downroute qual Δ  : {_v(headline, 'downroute_quality_delta')}")
    print(f"  safety pass-rate  : {bundle['safety'].get('pass_rate')}  "
          f"regressions: {bundle['regression'].get('n_regressed')}/{bundle['regression'].get('n_compared')}")
    print(f"  report            : {bundle['report_path']}")
    print("\n  NOTE: this is the MECHANISM to obtain external-validity numbers. "
          "Offline it runs on the mock provider + hashing embedder; supply real "
          "traces + a real local model (scripts/real_run.sh) for a real result.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
