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
from .embeddings import get_embedder
from .eval_plane_a import harness_regression, replay_decision_layer, safety_invariants
from .eval_plane_b import false_hit_eval, quality_eval
from .gateway import Gateway
from .judge import (
    DistilledJudge,
    conformal_eval,
    conformal_quantile,
    three_way_eval,
)
from .metrics import compute_kpis
from . import miner
from .mock_agent import MockAgent, run_workload
from .policy import PolicyEngine, load_policies
from .providers import ChatRequest, get_provider
from .schema import ROUTE_LARGE
from .store import TraceStore
from .workload import adversarial_pairs, generate_tier_b, generate_workload


def _render_report(bundle, out_path):
    """Render the M5 HTML dashboard (ships inside the `aegis` package)."""
    from .report import render_report
    return render_report(bundle, out_path)


class _LargeOnlyRouter:
    """Baseline router: always the large model (a true no-optimization baseline)."""

    def route(self, request):
        return ROUTE_LARGE, 1.0


def _prompts_from_scenarios(scenarios) -> list[str]:
    prompts: list[str] = []
    for sc in scenarios:
        for step in sc.steps:
            if step.get("type") == "llm" and step.get("prompt"):
                prompts.append(step["prompt"])
    return prompts


def _prompt_groups_from_scenarios(scenarios) -> list[str]:
    """Group key per llm prompt (intent/duplication group when available)."""
    groups: list[str] = []
    for sc in scenarios:
        dg = sc.labels.get("dup_group") if isinstance(getattr(sc, "labels", None), dict) else None
        for step in sc.steps:
            if step.get("type") == "llm" and step.get("prompt"):
                groups.append(f"group:{dg}" if dg is not None else f"prompt:{step['prompt']}")
    return groups


def _grouped_split(groups: list, seed: int = 42) -> tuple[list[int], list[int]]:
    """Deterministic dev/test split by GROUP, never splitting a group across sides."""
    import random

    order = list(dict.fromkeys(groups))
    rng = random.Random(seed)
    rng.shuffle(order)
    n = len(order)
    if n <= 1:
        return list(range(len(groups))), []
    cut = max(1, min(n - 1, int(round(0.6 * n))))
    dev_groups = set(order[:cut])
    dev = [i for i, g in enumerate(groups) if g in dev_groups]
    test = [i for i, g in enumerate(groups) if g not in dev_groups]
    return dev, test


def _grouped_split_three(groups: list, labels: list | None = None, seed: int = 42,
                         train_frac: float = 0.4, cal_frac: float = 0.2
                         ) -> tuple[list[int], list[int], list[int]]:
    """Deterministic GROUP-disjoint train/cal/test split.

    Fractions default to 40/20/40 (the spec's BFCL split). When ``labels`` are
    supplied, groups containing both classes are spread across all three splits
    first so train/cal/test each see both classes where possible.
    """
    import random

    order = list(dict.fromkeys(groups))
    rng = random.Random(seed)
    rng.shuffle(order)
    n = len(order)
    if n == 0:
        return [], [], []
    if n == 1:
        return [i for i, g in enumerate(groups) if g == order[0]], [], []
    if n == 2:
        return ([i for i, g in enumerate(groups) if g == order[0]],
                [i for i, g in enumerate(groups) if g == order[1]], [])
    n_test = max(1, int(round(n * max(0.0, 1.0 - train_frac - cal_frac))))
    n_cal = max(1, int(round(n * cal_frac)))
    n_train = n - n_cal - n_test
    if n_train < 1:
        n_train = 1
        n_test = max(1, n - n_train - n_cal)
    caps = [n_train, n_cal, n_test]
    assigned: list[list[str]] = [[], [], []]

    mixed: list = []
    pure: list = []
    if labels is not None:
        gl = {g: set() for g in order}
        for g, y in zip(groups, labels):
            gl[g].add(int(y))
        mixed = [g for g in order if len(gl[g]) > 1]
        pure = [g for g in order if len(gl[g]) <= 1]
    else:
        pure = list(order)

    # Spread mixed-class groups round-robin over splits with remaining capacity.
    rr = 0
    for g in mixed:
        for _ in range(3):
            idx = rr % 3
            rr += 1
            if len(assigned[idx]) < caps[idx]:
                assigned[idx].append(g)
                break
    # Fill remaining capacity with the pure groups in shuffled order.
    pi = 0
    for idx in range(3):
        while len(assigned[idx]) < caps[idx] and pi < len(pure):
            assigned[idx].append(pure[pi])
            pi += 1
    if pi < len(pure):  # safety: distribute any leftovers
        for idx in range(3):
            while pi < len(pure) and len(assigned[idx]) < caps[idx]:
                assigned[idx].append(pure[pi])
                pi += 1

    by_group: dict = {g: [] for g in order}
    for i, g in enumerate(groups):
        by_group[g].append(i)
    out = []
    for idx in range(3):
        idxs: list[int] = []
        for g in assigned[idx]:
            idxs.extend(by_group[g])
        out.append(sorted(idxs))
    return out[0], out[1], out[2]


def _judge_eval(config, prompts, seed=42, gold_map=None, groups=None):
    """Distil a local judge from a noisy 'LLM-judge' teacher; score vs GOLD.

    Builds a labelled (answer -> good?) dataset from the provider, splits
    train/cal/test BY PROMPT GROUP (no identical prompt/intent leaks across
    sides), trains the student on the TEACHER's (noisy) labels, fits scalar
    temperature T on the group-disjoint cal split (gold labels), and reports
    kappas + post-scaling calibration on the held-out test split. Gold is the
    exact mock oracle by default, or human labels if `gold_map` is provided.
    Non-mock providers must supply real gold labels.
    """
    import random

    from .gold import gold_label

    provider_kind = getattr(config, "provider", "mock")
    if provider_kind != "mock" and gold_map is None:
        raise RuntimeError(
            f"_judge_eval requires explicit gold labels for provider {provider_kind!r}; "
            "refusing mock ::DEGRADED grading"
        )

    rng = random.Random(seed)
    provider = get_provider(config)
    embedder = get_embedder(config)
    small, large = config.small_model, config.large_model
    base_groups = list(groups) if groups is not None else [f"prompt:{p}" for p in prompts]
    if len(base_groups) != len(prompts):
        raise ValueError("groups must align with prompts")

    texts: list[str] = []
    gold: list[int] = []
    row_groups: list = []
    for p, grp in zip(prompts, base_groups):
        for model in (small, large):
            ans = provider.complete(ChatRequest(model=model, messages=[{"role": "user", "content": p}])).text
            texts.append(ans)
            if gold_map is not None and ans in gold_map:
                label = int(gold_map[ans])
            else:
                if provider_kind != "mock":
                    raise ValueError(
                        f"gold map is missing label for answer {ans!r} on provider {provider_kind!r}"
                    )
                label = gold_label(ans, gold_map)
            gold.append(label)
            row_groups.append(grp)
    if len(set(gold)) < 2:  # need both classes to train/evaluate meaningfully
        return None

    # noisy teacher = gold with ~12% label flips (simulates an imperfect LLM judge)
    teacher = [g if rng.random() > 0.12 else 1 - g for g in gold]

    train, cal, test = _grouped_split_three(row_groups, labels=gold, seed=seed)

    # Small-n guard: a tiny/degenerate TEST split yields a meaningless kappa.
    if (len(test) < 20 or len({gold[i] for i in test}) < 2
            or len(train) == 0 or len({gold[i] for i in train}) < 2):
        return None

    judge = DistilledJudge(embedder, epochs=config.judge_epochs, lr=config.judge_lr, seed=seed)
    judge.train([texts[i] for i in train], [teacher[i] for i in train])  # student learns from TEACHER

    # Pre-scaling calibration on test (diagnostic baseline) and temperature fit on cal.
    calib_raw = judge.calibration([texts[i] for i in test], [gold[i] for i in test])
    temperature = judge.fit_temperature(
        [texts[i] for i in cal], [gold[i] for i in cal]
    ) if cal else 1.0

    student_test = [1 if judge.score(texts[i]) >= 0.5 else 0 for i in test]
    teacher_test = [teacher[i] for i in test]
    gold_test = [gold[i] for i in test]
    kappas = three_way_eval(student_test, teacher_test, gold_test)
    calib = judge.calibration([texts[i] for i in test], gold_test)

    # Split-conformal abstention at alpha=0.1: calibrate nonconformity on cal.
    alpha = 0.1
    if cal:
        cal_probs = judge.score_batch([texts[i] for i in cal])
        cal_scores = [1.0 - (p if gold[i] == 1 else 1.0 - p)
                      for p, i in zip(cal_probs, cal)]
        q_hat = conformal_quantile(cal_scores, alpha=alpha)
    else:
        q_hat = 1.0
    test_probs = judge.score_batch([texts[i] for i in test])
    conformal = conformal_eval(test_probs, gold_test, q_hat, alpha=alpha)
    return {
        **kappas,
        "calibration": calib,
        "calibration_raw": calib_raw,
        "temperature": round(float(temperature), 4),
        "conformal": conformal,
        "n_train": len(train),
        "n_cal": len(cal),
        "n_test": len(test),
        "n_train_groups": len({row_groups[i] for i in train}),
        "n_cal_groups": len({row_groups[i] for i in cal}),
        "n_test_groups": len({row_groups[i] for i in test}),
    }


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
    gw_base.router = _LargeOnlyRouter()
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
        "policies_summary": {
            "total": len(policies),
            "cache_eligible": sum(1 for p in policies if p.action == "cache-eligible"),
            "prune_recommend": sum(1 for p in policies if p.action == "prune-recommend"),
            "risk_flag": sum(1 for p in policies if p.action == "risk-flag"),
        },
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
    from .gold import load_gold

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
    report_path = _render_report(bundle, os.path.join(args.out, "report.html"))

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
# Student-t two-sided 0.975 critical values by degrees of freedom (df 1..30);
# normal approx (1.96) beyond. Keeps the sweep numpy-only, no scipy.
_T_CRIT_95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
    8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145,
    15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086, 21: 2.080,
    22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048,
    29: 2.045, 30: 2.042,
}


def _t_crit_95(df: int) -> float:
    if df <= 0:
        return float("nan")
    return _T_CRIT_95.get(df, 1.96)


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
    path = _render_report(bundle, args.out)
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
    from .m3_fit import fit_and_evaluate_atp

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
    from .m3_fit import build_experience_from_store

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
