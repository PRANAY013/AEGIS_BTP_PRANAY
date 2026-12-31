"""AEGIS command-line interface + the end-to-end benchmark orchestrator.

Subcommands:
  aegis bench   — run the whole pipeline (workload -> baseline -> mine -> treatment
                  -> eval planes A/B -> KPIs -> HTML report). Fully offline.
  aegis mock    — generate a workload and run it through a gateway into a db.
  aegis mine    — mine policies from a trace db and print the failure report.
  aegis report  — render an HTML dashboard from a kpis.json bundle.
  aegis gateway — serve the OpenAI-compatible gateway (needs the `serve` extra).
  aegis test    — run the test suite.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys

from .config import AegisConfig
from .datasets import llm_prompts as _prompts_from_scenarios
from .datasets import prompt_groups as _prompt_groups_from_scenarios
from .embeddings import get_embedder
from .eval_plane_a import harness_regression, replay_decision_layer, safety_invariants
from .eval_plane_b import false_hit_eval, quality_eval
from .gateway import Gateway
from .judge import judge_eval
from .metrics import compute_kpis
from . import miner
from .mock_agent import MockAgent, run_workload
from .policy import PolicyEngine, load_policies, summarize_policies
from .providers import ChatRequest, get_provider
from .report import render_report
from .router import LargeOnlyRouter
from .stats import grouped_split_three, grouped_split_two, t_crit_95 as _t_crit_95
from .store import TraceStore
from .workload import adversarial_pairs, generate_tier_b, generate_workload

# Backwards-compatible private aliases (grouped-split logic lives in stats.py).
_grouped_split = grouped_split_two
_grouped_split_three = grouped_split_three
_judge_eval = judge_eval


# ------------------------------------------------------------------ bench
def _run_corpus(cfg, scenarios, out, label, false_hit, judge):
    """Run one corpus end-to-end: baseline -> mine -> treatment -> determinism
    -> eval -> KPIs. Returns (bundle_fragment, treat_store_for_cleanup)."""
    for suffix in ("baseline", "treatment", "rerun"):
        p = os.path.join(out, f"{label}_{suffix}.sqlite")
        if os.path.exists(p):
            os.remove(p)
    pol_path = os.path.join(out, f"{label}_policies.json")
    cfg_l = dataclasses.replace(cfg, policy_path=pol_path)

    # baseline: no cache, large-only, no policy (true no-op)
    base_cfg = dataclasses.replace(cfg_l, default_cache_mode="off", policy_enforce=False)
    base_store = TraceStore(os.path.join(out, f"{label}_baseline.sqlite"))
    gw_base = Gateway(base_cfg, base_store, policy_engine=PolicyEngine([], enforce=False))
    gw_base.router = LargeOnlyRouter()
    run_workload(MockAgent(gw_base, base_store), scenarios)

    # mine policies from baseline traces
    policies = miner.run(base_store, cfg_l)
    rq1 = miner.compare_methods(base_store, cfg_l)
    failure = miner.failure_report(base_store)

    # treatment: semantic cache on, mined policies enforced
    treat_cfg = dataclasses.replace(cfg_l, default_cache_mode="semantic", policy_enforce=True)
    treat_store = TraceStore(os.path.join(out, f"{label}_treatment.sqlite"))
    gw_treat = Gateway(treat_cfg, treat_store, policy_engine=PolicyEngine(load_policies(pol_path), enforce=True))
    run_workload(MockAgent(gw_treat, treat_store), scenarios)

    # determinism / harness-regression: rerun, expect identical trajectories
    rerun_store = TraceStore(os.path.join(out, f"{label}_rerun.sqlite"))
    gw_rerun = Gateway(treat_cfg, rerun_store, policy_engine=PolicyEngine(load_policies(pol_path), enforce=True))
    run_workload(MockAgent(gw_rerun, rerun_store), scenarios)
    regression = harness_regression(treat_store, rerun_store)

    # eval
    plane_a = replay_decision_layer(base_store, cfg_l)
    safety = safety_invariants(treat_store)
    quality = quality_eval(_prompts_from_scenarios(scenarios), cfg_l)

    gw_metrics = dict(gw_treat.metrics())
    if judge is not None:
        gw_metrics["judge"] = judge
    kpis = compute_kpis(base_store, treat_store, gateway_metrics=gw_metrics,
                        plane_a=plane_a, quality=quality, false_hit=false_hit, config=cfg_l)

    fragment = {
        "kpis": kpis, "safety": safety, "regression": regression, "rq1": rq1,
        "failure_report": failure, "gateway_metrics": gw_metrics, "plane_a": plane_a,
        "policies_summary": summarize_policies(policies),
        "corpus": {
            "n_requests": plane_a.get("n"),
            "measured_exact_dup_rate": plane_a.get("exact_hit_rate"),
            "measured_semantic_hit_rate": plane_a.get("semantic_hit_rate"),
        },
    }
    base_store.close(); rerun_store.close()
    return fragment, treat_store


def _offline_mock_config(config_path: str | None, seed: int) -> AegisConfig:
    """Config for the synthetic Tier-A/B benchmark (MockAgent + MockOracle).

    The synthetic corpora and their ground truth are defined by MockProvider
    (`mock-small` degrades on hard prompts). A real provider / real model names
    from `.env` must never leak into this offline path.
    """
    return dataclasses.replace(
        AegisConfig.load(config_path),
        provider="mock",
        small_model="mock-small",
        large_model="mock-large",
        seed=seed,
    )


def cmd_bench(args) -> int:
    from .judge import load_gold

    cfg = _offline_mock_config(args.config, args.seed)
    os.makedirs(args.out, exist_ok=True)

    print(f"[1/5] generating corpora: Tier-A (mechanism, n={args.n}) + Tier-B (realistic, n={args.n})")
    tier_a = generate_workload(args.n, seed=args.seed, duplication=args.duplication,
                               hard_frac=args.hard_frac, failure_frac=args.failure_frac, tier="A")
    tier_b = generate_tier_b(args.n, seed=args.seed)

    print("[2/5] shared eval: false-hit (adversarial) + distilled judge (vs gold)")
    false_hit = false_hit_eval(adversarial_pairs(40, seed=args.seed), cfg)
    gold_map = load_gold(getattr(args, "gold", None))
    judge = _judge_eval(
        cfg, _prompts_from_scenarios(tier_b), seed=args.seed,
        gold_map=gold_map, groups=_prompt_groups_from_scenarios(tier_b),
    )

    # Tier-A gets NO shared judge/false-hit (they are corpus-independent and
    # belong to the Tier-B headline) so tier_a_kpis stays purely Tier-A.
    print("[3/5] Tier-A corpus (mechanism recovery)")
    frag_a, store_a = _run_corpus(cfg, tier_a, args.out, "tierA", None, None)
    print("[4/5] Tier-B corpus (HEADLINE — emergent/discovered duplication)")
    frag_b, store_b = _run_corpus(cfg, tier_b, args.out, "tierB", false_hit, judge)

    # Headline = Tier-B (external validity). Tier-A retained as mechanism check.
    bundle = {
        "kpis": frag_b["kpis"],
        "tier_a_kpis": frag_a["kpis"],
        "safety": frag_b["safety"],
        "regression": frag_b["regression"],
        "rq1": frag_b["rq1"],
        "failure_report": frag_a["failure_report"],  # failures are planted in Tier-A
        "gateway_metrics": frag_b["gateway_metrics"],
        "plane_a": frag_b["plane_a"],
        "policies_summary": frag_b["policies_summary"],
        "judge": judge,
        "false_hit": false_hit,
        "corpus": {
            "tier_a": {**frag_a["corpus"], "note": "planted duplication knob -> MECHANISM CHECK, not headline"},
            "tier_b": {**frag_b["corpus"], "note": "emergent Zipf duplication (discovered, not dialed) -> HEADLINE"},
        },
    }

    print("[5/5] writing artifacts + HTML report")
    with open(os.path.join(args.out, "kpis.json"), "w") as fh:
        json.dump(bundle, fh, indent=2, default=str)
    report_path = render_report(bundle, os.path.join(args.out, "report.html"))

    def _v(h, k):
        x = h.get(k)
        return x.get("value") if isinstance(x, dict) else x

    hb = frag_b["kpis"].get("headline", {})
    ha = frag_a["kpis"].get("headline", {})
    print("\n=== AEGIS bench summary ===")
    print(f"  Tier-B HEADLINE (emergent dup={bundle['corpus']['tier_b']['measured_exact_dup_rate']}):")
    print(f"    cost saved %   : {_v(hb,'cost_saved_pct')}   cache hit-rate: {_v(hb,'cache_hit_rate')}")
    print(f"    downroute qual Δ: {_v(hb,'downroute_quality_delta')}   safety: {frag_b['safety'].get('pass_rate')}   regressions: {frag_b['regression'].get('n_regressed')}/{frag_b['regression'].get('n_compared')}")
    print(f"  Tier-A mechanism : cost saved % {_v(ha,'cost_saved_pct')} (planted dup {bundle['corpus']['tier_a']['measured_exact_dup_rate']})")
    print(f"  false-hit rate   : {_v(hb,'false_hit_rate')}")
    if judge is not None:
        dg = frag_b["kpis"].get("diagnostic", {})
        print(f"  judge student-vs-gold κ (DIAGNOSTIC): {dg.get('judge_student_vs_gold')}  (student-vs-teacher κ: {dg.get('student_vs_teacher_kappa')})")
    print(f"  report           : {report_path}")

    store_a.close(); store_b.close()
    return 0


# ------------------------------------------------------------------ sweep
def cmd_sweep(args) -> int:
    """Multi-seed sweep: run the Tier-B (headline) pipeline across K seeds and
    report ACROSS-seed mean ± SD and a t-based 95% CI for the headline KPIs
    (DESIGN.md §11.4). To capture REAL workload variance (not one fixed bank),
    the corpus varies PER SEED via a seed-driven paraphrase-rate jitter and an
    intent-bank subsample. Determinism holds per (n, seed)."""
    import math
    import random

    import numpy as np

    cfg = _offline_mock_config(args.config, args.seed)
    os.makedirs(args.out, exist_ok=True)
    seeds = list(range(args.seed, args.seed + args.seeds))
    cost, hit, fh, dq = [], [], [], []
    for s in seeds:
        cfg_s = dataclasses.replace(cfg, seed=s)
        # Per-seed workload variation so across-seed CI reflects real variance.
        srng = random.Random(s)
        paraphrase_rate = 0.30 + 0.30 * srng.random()   # [0.30, 0.60)
        scen = generate_tier_b(args.n, seed=s, paraphrase_rate=paraphrase_rate,
                               intent_subsample=0.8)
        false_hit = false_hit_eval(adversarial_pairs(40, seed=s), cfg_s)
        frag, store = _run_corpus(cfg_s, scen, args.out, f"sweep_s{s}", false_hit, None)
        h = frag["kpis"]["headline"]
        cost.append(h["cost_saved_pct"]["value"])
        hit.append(h["cache_hit_rate"]["value"])
        fh.append(h["false_hit_rate"]["value"])
        dq.append(h["downroute_quality_delta"]["value"])
        store.close()
        print(f"  seed {s}: cost {cost[-1]}  hit {hit[-1]}  false-hit {fh[-1]}  qΔ {dq[-1]}")

    def agg(xs):
        """Across-seed mean ± SD with a t-based 95% CI (not a K-point bootstrap)."""
        a = np.asarray([float(x) for x in xs], dtype=float)
        k = int(a.size)
        mean = float(a.mean()) if k else 0.0
        sd = float(a.std(ddof=1)) if k > 1 else 0.0
        if k > 1 and sd > 0.0:
            half = _t_crit_95(k - 1) * sd / math.sqrt(k)
            lo, hi = mean - half, mean + half
        else:
            lo = hi = mean
        return {"mean": round(mean, 4), "sd": round(sd, 4), "lo": round(lo, 4),
                "hi": round(hi, 4), "n": k, "values": [round(float(x), 4) for x in xs],
                "ci_method": "t-based 95%"}

    def agg_constant(xs):
        """False-hit is structurally constant per seed (the adversarial minimal-pair
        traps are fixed by construction), so we report mean/SD + values and flag it
        rather than presenting a fake CI."""
        a = np.asarray([float(x) for x in xs], dtype=float)
        k = int(a.size)
        mean = float(a.mean()) if k else 0.0
        sd = float(a.std(ddof=1)) if k > 1 else 0.0
        return {"mean": round(mean, 4), "sd": round(sd, 4), "n": k,
                "values": [round(float(x), 4) for x in xs],
                "constant": bool(sd == 0.0),
                "note": ("structurally constant across seeds -- adversarial minimal-pair "
                         "traps are fixed by construction; no meaningful across-seed CI.")}

    summary = {
        "seeds": seeds, "n": args.n,
        "cost_saved_pct": agg(cost), "cache_hit_rate": agg(hit),
        "false_hit_rate": agg_constant(fh), "downroute_quality_delta": agg(dq),
        "note": ("Across-seed mean ± SD and t-based 95% CIs on the Tier-B headline "
                 "(DESIGN.md §11.4). Corpus varies per seed (paraphrase jitter + intent "
                 "subsample) so the CI reflects real workload variance."),
    }
    with open(os.path.join(args.out, "sweep.json"), "w") as fh_:
        json.dump(summary, fh_, indent=2)
    # tidy the per-seed sqlite files (kept small; artifacts dir is gitignored)
    import glob
    for p in glob.glob(os.path.join(args.out, "sweep_s*.sqlite")):
        try:
            os.remove(p)
        except OSError:
            pass
    print(f"\n=== sweep over seeds {seeds[0]}..{seeds[-1]} (n={args.n}) ===")
    print(f"  cost saved %   : {summary['cost_saved_pct']['mean']} ± {summary['cost_saved_pct']['sd']}  t-95% CI [{summary['cost_saved_pct']['lo']}, {summary['cost_saved_pct']['hi']}]")
    print(f"  cache hit-rate : {summary['cache_hit_rate']['mean']} ± {summary['cache_hit_rate']['sd']}  t-95% CI [{summary['cache_hit_rate']['lo']}, {summary['cache_hit_rate']['hi']}]")
    print(f"  false-hit rate : {summary['false_hit_rate']['mean']} ± {summary['false_hit_rate']['sd']}  (structurally constant)")
    print(f"  wrote          : {os.path.join(args.out, 'sweep.json')}")
    return 0


# ------------------------------------------------------------------ mock
def cmd_mock(args) -> int:
    cfg = AegisConfig.load(args.config)
    scenarios = generate_workload(args.n, seed=args.seed)
    store = TraceStore(args.db)
    gw = Gateway(dataclasses.replace(cfg, default_cache_mode=args.cache_mode), store)
    ids = run_workload(MockAgent(gw, store), scenarios)
    print(f"ran {len(ids)} scenarios -> {args.db}: {store.counts()}")
    store.close()
    return 0


# ------------------------------------------------------------------ mine
def cmd_mine(args) -> int:
    cfg = AegisConfig.load(args.config)
    store = TraceStore(args.db)
    policies = miner.run(store, cfg)
    print(f"mined {len(policies)} policies -> {cfg.policy_path}")
    print("failure report:", json.dumps(miner.failure_report(store), indent=2, default=str))
    store.close()
    return 0


# ------------------------------------------------------------------ report
def cmd_report(args) -> int:
    with open(args.kpis) as fh:
        bundle = json.load(fh)
    if "kpis" not in bundle:  # allow a bare kpis dict
        bundle = {"kpis": bundle}
    path = render_report(bundle, args.out)
    print(f"wrote {path}")
    return 0


# ------------------------------------------------------------------ gateway
def cmd_gateway(args) -> int:
    try:
        import uvicorn
    except ImportError:
        print("The gateway server needs the 'serve' extra: pip install -e '.[serve]'", file=sys.stderr)
        return 1
    import logging

    from .gateway import build_app

    # Surface the gateway's INFO access logs + fail-open WARNINGs to the operator.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = AegisConfig.load(args.config)
    store = TraceStore(cfg.db_path)
    app = build_app(Gateway(dataclasses.replace(cfg, default_cache_mode="semantic"), store))
    try:
        uvicorn.run(app, host=args.host, port=args.port)
    finally:
        store.close()
    return 0


# ------------------------------------------------------------------ M3 ATP / GER
def cmd_atp_fit(args) -> int:
    """Fit and audit the M3 ATP on group-disjoint splits of a recorded store."""
    from .predictor import fit_and_evaluate_atp

    cfg = AegisConfig.load(args.config)
    store = TraceStore(args.db)
    try:
        res = fit_and_evaluate_atp(store, config=cfg, seed=args.seed,
                                   alpha=args.alpha, min_groups=args.min_groups)
        # Summarize the model instead of dumping every weight to stdout;
        # full weights are written only to the --out artifact.
        out = {k: v for k, v in res.items() if k not in ("predictor", "model")}
        out["model_summary"] = {k: res["model"].get(k) for k in
                                ("trained", "calibrated", "embedder_dim",
                                 "featurizer_dim", "temperature", "q_hat", "alpha")}
        if args.out:
            res["predictor"].save(args.out)
            out["saved_to"] = args.out
        print(json.dumps(out, indent=2, default=str))
        return 0 if res["leakage_audit"]["ok"] and res["ece_test"] < 0.05 else 1
    finally:
        store.close()


def cmd_ger_build(args) -> int:
    """Build a partitioned ExperienceStore index from completed traces."""
    from .experience import build_experience_from_store

    cfg = AegisConfig.load(args.config)
    store = TraceStore(args.db)
    try:
        res = build_experience_from_store(store, config=cfg, namespace=args.namespace)
        out = {"admitted_traces": res["admitted_traces"],
               "lessons": res["lessons"], "rejected": res["rejected"],
               "snapshot_sha256": res["experience"].snapshot_sha256}
        if args.out:
            res["experience"].save(args.out)
            out["saved_to"] = args.out
        print(json.dumps(out, indent=2))
        return 0
    finally:
        store.close()


# ------------------------------------------------------------------ test
def cmd_test(args) -> int:
    import subprocess

    return subprocess.call([sys.executable, "-m", "pytest", "-q"])


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="aegis", description="AEGIS — agent efficiency infra")
    p.add_argument("--config", default="aegis.toml", help="path to aegis.toml")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("bench", help="run the full end-to-end benchmark")
    b.add_argument("--n", type=int, default=300)
    b.add_argument("--seed", type=int, default=42)
    b.add_argument("--duplication", type=float, default=0.35)
    b.add_argument("--hard-frac", dest="hard_frac", type=float, default=0.3)
    b.add_argument("--failure-frac", dest="failure_frac", type=float, default=0.12)
    b.add_argument("--gold", default=None, help="optional human gold-label file (json/csv) for the judge")
    b.add_argument("--out", default="artifacts")
    b.set_defaults(func=cmd_bench)

    sw = sub.add_parser("sweep", help="multi-seed sweep with across-seed CIs (Tier-B headline)")
    sw.add_argument("--n", type=int, default=200)
    sw.add_argument("--seed", type=int, default=42, help="first seed; sweep uses seed..seed+seeds-1")
    sw.add_argument("--seeds", type=int, default=10, help="number of seeds (>=10 recommended)")
    sw.add_argument("--out", default="artifacts")
    sw.set_defaults(func=cmd_sweep)

    m = sub.add_parser("mock", help="generate + run a workload into a db")
    m.add_argument("--n", type=int, default=200)
    m.add_argument("--seed", type=int, default=42)
    m.add_argument("--db", default="aegis.sqlite")
    m.add_argument("--cache-mode", dest="cache_mode", default="semantic")
    m.set_defaults(func=cmd_mock)

    mi = sub.add_parser("mine", help="mine policies from a trace db")
    mi.add_argument("--db", default="aegis.sqlite")
    mi.set_defaults(func=cmd_mine)

    r = sub.add_parser("report", help="render an HTML dashboard from kpis.json")
    r.add_argument("--kpis", default="artifacts/kpis.json")
    r.add_argument("--out", default="artifacts/report.html")
    r.set_defaults(func=cmd_report)

    g = sub.add_parser("gateway", help="serve the OpenAI-compatible gateway")
    g.add_argument("--host", default="127.0.0.1")
    g.add_argument("--port", type=int, default=8080)
    g.set_defaults(func=cmd_gateway)

    af = sub.add_parser("atp-fit", help="fit/audit the M3 ATP on group-disjoint splits")
    af.add_argument("--db", default="aegis.sqlite")
    af.add_argument("--config", default="aegis.toml")
    af.add_argument("--out", default="", help="save trained TrajectoryPredictor JSON here")
    af.add_argument("--seed", type=int, default=42)
    af.add_argument("--alpha", type=float, default=0.1)
    af.add_argument("--min-groups", dest="min_groups", type=int, default=8)
    af.set_defaults(func=cmd_atp_fit)

    gb = sub.add_parser("ger-build", help="build a partitioned GER experience index")
    gb.add_argument("--db", default="aegis.sqlite")
    gb.add_argument("--config", default="aegis.toml")
    gb.add_argument("--out", default="", help="save ExperienceStore JSON here")
    gb.add_argument("--namespace", default="default")
    gb.set_defaults(func=cmd_ger_build)

    t = sub.add_parser("test", help="run the test suite")
    t.set_defaults(func=cmd_test)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
