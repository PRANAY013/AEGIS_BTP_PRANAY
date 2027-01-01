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
and the real-trace loader in :mod:`aegis.workload`. It does not import any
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

from .config import AegisConfig, apply_arm_preset
from .eval import (
    ExactMatchOracle,
    harness_regression,
    quality_eval,
    replay_decision_layer,
    safety_invariants,
)
from .gateway import Gateway
from .metrics import compute_kpis, headline_value, render_report
from . import miner
from .policy import (
    LargeOnlyRouter,
    PolicyEngine,
    load_policies,
    summarize_policies,
)
from .providers import ChatRequest, ProviderError, get_provider
from .store import TraceStore
from .workload import (
    TIER_REAL,
    MockAgent,
    corpus_stats,
    llm_items,
    load_trace_corpus,
    run_workload,
)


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
    :class:`~aegis.eval.TaskOracle` (quality grading never silently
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
    gw_base.router = LargeOnlyRouter()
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
        "policies_summary": summarize_policies(policies),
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


def _arm_request_series(store) -> dict:
    """Per-request cost/latency/overhead series from an arm's recorded traces."""
    import numpy as np
    from .schema import KIND_LLM

    traces = sorted(
        list(store.all_traces()),
        key=lambda t: (t.started_at, t.ended_at or t.started_at, t.trace_id),
    )
    costs: list[float] = []
    lats: list[float] = []
    overheads: list[float] = []
    clusters: list[str] = []
    for idx, t in enumerate(traces):
        for sp in store.spans_for(t.trace_id):
            if sp.kind != KIND_LLM:
                continue
            costs.append(float(sp.cost or 0.0))
            lats.append(float(sp.latency_ms or 0.0))
            dec = store.decision_for(sp.span_id)
            overheads.append(float(getattr(dec, "cognitive_latency_ms", 0.0) or 0.0)
                             if dec is not None else 0.0)
            clusters.append(f"trace_{idx}")
    return {"costs": costs, "lats": lats, "overheads": overheads,
            "clusters": clusters}


def _actual_plane_a(base_series: dict, arm_series: dict) -> dict:
    """Plane-A-shaped dict built from ACTUAL baseline/arm recorded requests."""
    import numpy as np

    base_cost = base_series["costs"]
    arm_cost = arm_series["costs"]
    n = min(len(base_cost), len(arm_cost))
    base_cost, arm_cost = base_cost[:n], arm_cost[:n]
    base_lat = list(base_series["lats"][:n])
    arm_lat = list(arm_series["lats"][:n])
    clusters = list(base_series["clusters"][:n])
    over = list(arm_series["overheads"][:n])

    def _pct(xs, q):
        return float(np.percentile(xs, q)) if xs else 0.0

    mean_base_lat = float(np.mean(base_lat)) if base_lat else 0.0
    mean_over = float(np.mean(over)) if over else 0.0
    return {
        "n": n,
        "per_request_baseline_cost": base_cost,
        "per_request_aegis_cost": arm_cost,
        "per_request_trace_id": clusters,
        "per_request_baseline_latency": base_lat,
        "per_request_aegis_latency": arm_lat,
        "latency_p50_baseline_ms": _pct(base_lat, 50),
        "latency_p95_baseline_ms": _pct(base_lat, 95),
        "latency_p50_aegis_ms": _pct(arm_lat, 50),
        "latency_p95_aegis_ms": _pct(arm_lat, 95),
        "overhead_mean_ms": mean_over,
        "overhead_p50_ms": _pct(over, 50),
        "overhead_p95_ms": _pct(over, 95),
        "break_even_hit_rate": (mean_over / mean_base_lat) if mean_base_lat > 0 else 0.0,
        "is_latency_win": bool(arm_lat and base_lat
                               and float(np.mean(arm_lat)) < mean_base_lat),
    }


def run_arm_bench(scenarios, config, out_dir: str, *,
                  arms=("B0", "B1", "B2", "B3", "B4", "B5"),
                  label: str = "arms", oracle=None) -> dict:
    """Run the B0-B5 ablation grid on one scenario corpus (Step 6 harness).

    Studies are built from ONE baseline trace set (B0: cache off, large-only),
    then every arm runs over fresh stores with identical artifacts:

      * mined policies (``miner.run``) for B1-B5;
      * calibrated ATP artifact (``fit_and_evaluate_atp``) for B2-B5;
      * GER allowlisted lessons (``build_experience_from_store``) for B4/B5;
      * flat raw-excerpt index (``build_flat_rag_from_store``) for B3.

    Each arm writes ``<label>_<arm>_kpis.json`` + HTML report. Offline this is
    the deterministic harness check; on real provider corpora the artifacts
    should instead come from train/cal splits (never the held-out test split).
    """
    from .experience import (
        build_experience_from_store,
        build_flat_rag_from_store,
    )
    from .predictor import fit_and_evaluate_atp

    if getattr(config, "provider", "mock") != "mock" and oracle is None:
        raise RuntimeError(
            f"run_arm_bench requires an explicit TaskOracle for provider "
            f"{getattr(config, 'provider', None)!r}"
        )
    arms = [str(a).strip().upper() for a in arms if str(a).strip()]
    if not arms:
        raise ValueError("no ablation arms selected")
    for arm in arms:
        if arm not in ("B0", "B1", "B2", "B3", "B4", "B5"):
            raise ValueError(f"unknown ablation arm {arm!r}")

    os.makedirs(out_dir, exist_ok=True)
    statistics = corpus_stats(scenarios)
    quality_items = llm_items(scenarios)

    # --- shared baseline / artifact-training run (B0) ---
    base_cfg = dataclasses.replace(
        apply_arm_preset(config, "B0"), policy_enforce=False)
    base_path = os.path.join(out_dir, f"{label}_B0_baseline.sqlite")
    if os.path.exists(base_path):
        os.remove(base_path)
    base_store = TraceStore(base_path)
    gw_base = Gateway(base_cfg, base_store,
                      policy_engine=PolicyEngine([], enforce=False))
    run_workload(MockAgent(gw_base, base_store), scenarios)

    pol_path = os.path.join(out_dir, f"{label}_policies.json")
    policies = miner.run(base_store, dataclasses.replace(
        config, policy_path=pol_path))
    failure = miner.failure_report(base_store)

    atp_path = ""
    atp_info: dict = {"available": False}
    try:
        atp_res = fit_and_evaluate_atp(base_store, config=config,
                                       seed=int(getattr(config, "seed", 42)))
        atp_path = os.path.join(out_dir, f"{label}_atp.json")
        atp_res["predictor"].save(atp_path)
        atp_info = {
            "available": True,
            "calibrated": bool(getattr(atp_res["predictor"], "calibrated", False)),
            "ece_test": atp_res.get("ece_test"),
            "conformal_coverage": atp_res.get("conformal_coverage"),
            "artifact": os.path.basename(atp_path),
        }
    except Exception as exc:  # insufficient groups / fit failure -> fail closed
        atp_path = ""
        atp_info = {"available": False, "reason": f"{type(exc).__name__}: {exc}"}

    ger_info: dict = {"available": False}
    ger_path = ""
    try:
        ger_res = build_experience_from_store(base_store, config=config,
                                              namespace=getattr(config, "namespace", "default"))
        ger_path = os.path.join(out_dir, f"{label}_ger.json")
        ger_res["experience"].save(ger_path)
        ger_info = {
            "available": True,
            "admitted_traces": ger_res["admitted_traces"],
            "lessons": ger_res["lessons"],
            "rejected": ger_res["rejected"],
            "snapshot_sha256": ger_res["experience"].snapshot_sha256,
            "artifact": os.path.basename(ger_path),
        }
    except Exception as exc:
        ger_info = {"available": False, "reason": f"{type(exc).__name__}: {exc}"}

    flat_info: dict = {"available": False}
    flat_path = ""
    try:
        flat_res = build_flat_rag_from_store(
            base_store, config=config,
            namespace=getattr(config, "namespace", "default"))
        flat_path = os.path.join(out_dir, f"{label}_flat_rag.json")
        flat_res["flat_rag"].save(flat_path)
        flat_info = {
            "available": True,
            "admitted_traces": flat_res["admitted_traces"],
            "excerpts": flat_res["excerpts"],
            "rejected": flat_res["rejected"],
            "snapshot_sha256": flat_res["flat_rag"].snapshot_sha256,
            "artifact": os.path.basename(flat_path),
        }
    except Exception as exc:
        flat_info = {"available": False, "reason": f"{type(exc).__name__}: {exc}"}

    quality = quality_eval(quality_items, config, oracle=oracle)
    base_series = _arm_request_series(base_store)
    base_model_cost = float(sum(base_series["costs"]))

    artifacts = {
        "policies": len(policies),
        "atp": atp_info, "ger": ger_info, "flat_rag": flat_info,
        "failure_report": failure,
    }
    arm_results: dict = {}
    for arm in arms:
        cfg_arm = apply_arm_preset(
            dataclasses.replace(config), arm)
        cfg_arm = dataclasses.replace(
            cfg_arm,
            policy_path=pol_path,
            atp_model_path=atp_path,
            experience_path=ger_path,
            flat_rag_path=flat_path,
        )
        arm_db = os.path.join(out_dir, f"{label}_{arm}.sqlite")
        if os.path.exists(arm_db):
            os.remove(arm_db)
        arm_store = TraceStore(arm_db)
        engine = PolicyEngine(
            load_policies(pol_path),
            enforce=bool(getattr(cfg_arm, "policy_enforce", False)),
        )
        gw = Gateway(cfg_arm, arm_store, policy_engine=engine)
        run_workload(MockAgent(gw, arm_store), scenarios)

        gw_metrics = dict(gw.metrics())
        safety = safety_invariants(arm_store)
        plane_a = _actual_plane_a(base_series, _arm_request_series(arm_store))
        kpis = compute_kpis(
            base_store, arm_store, gateway_metrics=gw_metrics,
            plane_a=plane_a, quality=quality, false_hit=None, config=cfg_arm)
        spans = [s for t in arm_store.all_traces()
                 for s in arm_store.spans_for(t.trace_id)]
        context_injections = 0
        for sp in spans:
            dec = arm_store.decision_for(sp.span_id)
            if dec is not None and (dec.ger_lesson_ids or []):
                context_injections += 1
        bundle = {
            "arm": arm,
            "arm_config": {
                "default_cache_mode": cfg_arm.default_cache_mode,
                "router": cfg_arm.router,
                "policy_enforce": bool(getattr(cfg_arm, "policy_enforce", False)),
                "context_mode": cfg_arm.context_mode,
                "context_enforce": bool(cfg_arm.context_enforce),
                "ger_risk_gate": bool(cfg_arm.ger_risk_gate),
            },
            "kpis": kpis,
            "safety": safety,
            "gateway_metrics": gw_metrics,
            "plane_a": plane_a,
            "quality": quality,
            "context_injections": context_injections,
            "corpus": {
                "tier": f"{TIER_REAL} (measured duplication "
                        f"{round(statistics['natural_duplication_rate'], 4)})",
                "n_conversations": statistics["n_conversations"],
                "n_prompts": statistics["n_prompts"],
                "provider": getattr(config, "provider", "mock"),
                "embedder": getattr(config, "embedder", "hashing"),
            },
            "artifacts": artifacts,
            "baseline_cost": base_model_cost,
            "artifact_note": ("OFFLINE HARNESS MECHANISM CHECK unless built from "
                              "train/cal splits of a real benchmark; never tune "
                              "on the held-out test split."),
        }
        kpath = os.path.join(out_dir, f"{label}_{arm}_kpis.json")
        with open(kpath, "w") as fh:
            json.dump(bundle, fh, indent=2, default=str)
        try:
            bundle["report_path"] = render_report(
                bundle, os.path.join(out_dir, f"{label}_{arm}_report.html"))
        except Exception:
            bundle["report_path"] = ""
        arm_results[arm] = {
            "kpis": kpis,
            "gateway_metrics": gw_metrics,
            "context_injections": context_injections,
            "kpi_path": kpath,
            "report_path": bundle.get("report_path", ""),
        }
        arm_store.close()

    base_store.close()
    summary = {
        "label": label, "arms": arm_results, "artifacts": artifacts,
        "baseline_cost": base_model_cost,
        "note": ("Ablation harness completed. B2-B5 artifacts are trained from "
                 "the shared baseline trace set; see per-arm JSON for exact "
                 "configs and provenance."),
    }
    with open(os.path.join(out_dir, f"{label}_arms_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=str)
    return summary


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
    parser.add_argument("--arms", default=None,
                        help="comma-separated B0..B5 ablation arms (runs the "
                             "Step-6 arm grid instead of the default pipeline)")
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
    if args.arms:
        chosen = [a.strip() for a in str(args.arms).split(",") if a.strip()]
        try:
            summary = run_arm_bench(scenarios, cfg, args.out, arms=chosen,
                                    oracle=oracle)
        except (RuntimeError, ProviderError, ValueError) as exc:
            print(f"[real_bench] error: {exc}", file=sys.stderr)
            return 1
        print("\n=== AEGIS ablation arms summary ===")
        for arm, info in summary["arms"].items():
            h = info["kpis"].get("headline", {})
            print(f"  {arm}: cost_saved={headline_value(h, 'cost_saved_pct')} "
                  f"hit_rate={headline_value(h, 'cache_hit_rate')} "
                  f"context_injections={info['context_injections']} "
                  f"-> {info['kpi_path']}")
        return 0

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
    print(f"  cost saved %      : {headline_value(headline, 'cost_saved_pct')}")
    print(f"  cache hit-rate    : {headline_value(headline, 'cache_hit_rate')}  "
          f"(exact {corpus['measured_exact_hit_rate']} / semantic {corpus['measured_semantic_hit_rate']})")
    print(f"  downroute qual Δ  : {headline_value(headline, 'downroute_quality_delta')}")
    print(f"  safety pass-rate  : {bundle['safety'].get('pass_rate')}  "
          f"regressions: {bundle['regression'].get('n_regressed')}/{bundle['regression'].get('n_compared')}")
    print(f"  report            : {bundle['report_path']}")
    print("\n  NOTE: this is the MECHANISM to obtain external-validity numbers. "
          "Offline it runs on the mock provider + hashing embedder; supply real "
          "traces + a real local model (scripts/real_run.sh) for a real result.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
