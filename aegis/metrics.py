"""M4 -> M5 aggregate KPIs, classified honestly (DESIGN.md §12).

KPIs are split into three clearly-labeled buckets so the dashboard can never
present a mechanism-check as a headline result:
  * headline    — Tier-B numbers, each with a CI where per-item data exists
                  (cost saved %, cache hit-rate, false-hit rate + Wilson CI,
                  down-route quality delta, modeled latency) plus a
                  Holm-Bonferroni significance block over the paired hypotheses.
  * diagnostic  — distilled-judge kappas (student-vs-gold/teacher, calibration;
                  a MECHANISM check on the mock, NOT RQ3 evidence) and
                  small/large correct rates.
  * mechanism   — Tier-A ONLY, computed solely from held-out `meta` labels:
                  planted-duplication recovery and injected-failure P/R/F1.
  * meta        — seeds, n, corpus-tier notes, hardware placeholder.
Every float is rounded to 4 dp on the way out.
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
from typing import Any, Optional

import numpy as np


def _host_spec() -> str:
    """Best-effort benchmark host spec for reproducibility (latency is simulated
    by the MockProvider, so this documents the environment, not the LLM timing)."""
    proc = platform.processor() or platform.machine() or "unknown-cpu"
    return f"{platform.system()} {platform.release()} / {proc} / Python {sys.version.split()[0]}"

from . import stats
from .schema import OUTCOME_FAIL


def _round(obj: Any, ndigits: int = 4) -> Any:
    """Recursively round floats to `ndigits` for stable, legible output."""
    if isinstance(obj, float):
        return round(obj, ndigits)
    if isinstance(obj, dict):
        return {k: _round(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round(v, ndigits) for v in obj]
    return obj


def _bootstrap_pct_ci(base: list[float], aegis: list[float], iters: int = 10000,
                      seed: int = 0, ci: float = 0.95, clusters: list | None = None) -> dict:
    """Bootstrap CI for the AGGREGATE cost-saved percentage over paired requests.

    Resamples request (or whole trace/episode cluster) indices and recomputes
    100*sum(base-aegis)/sum(base), matching the point estimate.
    """
    b = np.asarray(base, dtype=float)
    a = np.asarray(aegis, dtype=float)
    n = int(min(b.size, a.size))
    if n == 0 or b[:n].sum() <= 0:
        return {"value": 0.0, "lo": 0.0, "hi": 0.0}
    b, a = b[:n], a[:n]
    value = 100.0 * float((b - a).sum()) / float(b.sum())
    if bool(np.all(b == b[0])) and bool(np.all(a == a[0])):
        return {"value": value, "lo": value, "hi": value}
    if clusters is not None:
        cl = np.asarray(list(clusters), dtype=object)[:n]
        uniq = list(dict.fromkeys(cl.tolist()))
        b_sum = np.array([b[cl == c].sum() for c in uniq], dtype=float)
        a_sum = np.array([a[cl == c].sum() for c in uniq], dtype=float)
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(uniq), size=(iters, len(uniq)))
        bs = b_sum[idx].sum(axis=1)
        as_ = a_sum[idx].sum(axis=1)
    else:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n, size=(iters, n))
        bs = b[idx].sum(axis=1)
        as_ = a[idx].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        pct = np.where(bs > 0, 100.0 * (bs - as_) / bs, 0.0)
    alpha = (1.0 - ci) / 2.0
    return {"value": value, "lo": float(np.quantile(pct, alpha)),
            "hi": float(np.quantile(pct, 1.0 - alpha))}


def _rate_with_ci(indicators: list[int], seed: int = 0, clusters: list | None = None) -> dict:
    """A 0/1 rate reported as {value, lo, hi} via a (cluster) bootstrap CI."""
    ci = stats.bootstrap_ci([float(x) for x in indicators], seed=seed, clusters=clusters)
    return {"value": ci["mean"], "lo": ci["lo"], "hi": ci["hi"], "n": ci["n"]}


def _wilson_ci(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (95% by default).

    Preferred over the normal approximation for small n and extreme rates: it
    stays inside [0, 1] and does not collapse to a zero-width CI at p in {0, 1}.
    """
    if n <= 0:
        return 0.0, 0.0
    p = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))
    return max(0.0, center - half), min(1.0, center + half)


def _mechanism(treatment_store) -> Optional[dict]:
    """Tier-A only: score against HELD-OUT `meta` injection labels (DESIGN §11.1).

    Ground truth lives in Trace.meta and is used SOLELY here for scoring, never
    fed back into the pipeline. Returns None when no trace carries meta labels.
      * injected-failure detection: gt = meta['injected_failure'] truthy;
        prediction = trace ended FAIL or any span carries a reliability flag.
      * planted-duplication recovery: gt = meta['planted_duplicate'] truthy;
        recovered = the request's exact_key / fingerprint recurs across traces.
    """
    traces = treatment_store.all_traces()
    if not any(t.meta for t in traces):
        return None

    tp = fp = fn = 0
    planted = recovered = 0
    # Build global multisets: exact_keys / fingerprints (for cache recoverability)
    # and dup_group sizes (ground-truth duplication from held-out meta labels).
    key_counts: dict[str, int] = {}
    fp_counts: dict[str, int] = {}
    group_counts: dict = {}
    spans_by_trace: dict[str, list] = {}
    for t in traces:
        spans = treatment_store.spans_for(t.trace_id)
        spans_by_trace[t.trace_id] = spans
        dg = t.meta.get("dup_group")
        if dg is not None:
            group_counts[dg] = group_counts.get(dg, 0) + 1
        for s in spans:
            if s.exact_key:
                key_counts[s.exact_key] = key_counts.get(s.exact_key, 0) + 1
            if s.request_fingerprint:
                fp_counts[s.request_fingerprint] = fp_counts.get(s.request_fingerprint, 0) + 1

    for t in traces:
        spans = spans_by_trace[t.trace_id]
        # Ground truth uses the generator's REAL label keys: `injected_failures`
        # (a list -> truthy when non-empty) and `dup_group` (an int intent id).
        gt_fail = bool(t.meta.get("injected_failures"))
        pred_fail = (t.outcome == OUTCOME_FAIL) or any(s.flags for s in spans)
        if gt_fail and pred_fail:
            tp += 1
        elif not gt_fail and pred_fail:
            fp += 1
        elif gt_fail and not pred_fail:
            fn += 1

        # Ground truth: this request belongs to a dup_group with >1 member.
        dg = t.meta.get("dup_group")
        if dg is not None and group_counts.get(dg, 0) > 1:
            planted += 1
            # Recovered iff its exact_key actually recurs (exact cache can serve it).
            # Formatting variants share a dup_group but NOT an exact_key, so they
            # honestly lower the recovery rate below 1.0.
            recur = any(s.exact_key and key_counts.get(s.exact_key, 0) > 1 for s in spans)
            recovered += int(recur)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    out: dict[str, Any] = {"note": "Mechanism/recovery check (planted on Tier-A, emergent on Tier-B); NOT a headline result."}
    if (tp + fp + fn) > 0:
        out["injected_failure"] = {"precision": precision, "recall": recall, "f1": f1,
                                   "tp": tp, "fp": fp, "fn": fn}
    if planted > 0:
        # Accurate for both planted (Tier-A) and emergent (Tier-B) duplication.
        out["duplication_recovery"] = recovered / planted
        out["duplicates"] = planted
    return out


def compute_kpis(baseline_store, treatment_store, gateway_metrics: dict | None = None,
                 plane_a: dict | None = None, quality: dict | None = None,
                 false_hit: dict | None = None, config=None) -> dict:
    """Assemble the tiered KPI report (with CIs) consumed by the M5 dashboard."""
    gateway_metrics = gateway_metrics or {}
    seed = int(getattr(config, "seed", 42)) if config is not None else 42

    headline: dict[str, Any] = {}
    diagnostic: dict[str, Any] = {}

    # --- cost saved % + honest latency, from the free Plane-A replay ---
    n_requests = 0
    trace_clusters = None
    hit_ind: list[int] = []
    if plane_a is not None:
        base = plane_a.get("per_request_baseline_cost", [])
        aegis = plane_a.get("per_request_aegis_cost", [])
        trace_clusters = plane_a.get("per_request_trace_id")
        n_requests = int(plane_a.get("n", len(base)))
        headline["cost_saved_pct"] = _bootstrap_pct_ci(
            base, aegis, seed=seed, clusters=trace_clusters
        )
        cost_abs = dict(stats.paired_bootstrap(
            base, aegis, seed=seed, clusters=trace_clusters
        ))
        # Floor the CI-inversion pseudo-p at 1e-4 (consistent with the Holm block);
        # a bootstrap p of exactly 0.0 overstates certainty.
        if "p_two_sided" in cost_abs and cost_abs["p_two_sided"] == cost_abs["p_two_sided"]:
            cost_abs["p_two_sided"] = max(float(cost_abs["p_two_sided"]), 1e-4)
        headline["cost_saved_abs"] = cost_abs
        # per-request hit indicator: served at 0 cost while baseline paid > 0.
        hit_ind = [1 if (a == 0.0 and b > 0.0) else 0 for a, b in zip(aegis, base)]
        headline["cache_hit_rate"] = _rate_with_ci(
            hit_ind, seed=seed, clusters=trace_clusters
        )
        headline["latency"] = {
            "p50_baseline_ms": float(plane_a.get("latency_p50_baseline_ms", 0.0)),
            "p95_baseline_ms": float(plane_a.get("latency_p95_baseline_ms", 0.0)),
            "p50_aegis_ms": float(plane_a.get("latency_p50_aegis_ms", 0.0)),
            "p95_aegis_ms": float(plane_a.get("latency_p95_aegis_ms", 0.0)),
            "break_even_hit_rate": float(plane_a.get("break_even_hit_rate", 0.0)),
            "is_latency_win": bool(plane_a.get("is_latency_win", False)),
            "modeled": True,
            "overhead_p95_ms": float(plane_a.get("overhead_p95_ms", 0.0)),
            "note": ("Generation latency is MockProvider-MODELED; control-plane "
                     "overhead is MEASURED (each span's recorded Decision."
                     "cognitive_latency_ms, replayed by Plane A). End-to-end, "
                     "embedding NOT excluded: a HIT pays that overhead only; a "
                     "MISS pays it ON TOP OF full generation latency -- so AEGIS "
                     "is a net latency win only above break_even_hit_rate "
                     "(DESIGN.md §11.8)."),
        }

    # --- false-hit rate (semantic-cache correctness risk) ---
    # Wilson 95% CI computed over the number of SERVED hits (the population at
    # risk of a false hit), not over all adversarial pairs.
    false_hits_served = false_hits_count = 0
    if false_hit is not None:
        fhr = float(false_hit.get("false_hit_rate", 0.0))
        hr = float(false_hit.get("hit_rate", 0.0))
        n = int(false_hit.get("n", 0))
        # Raw integer counts (never reconstructed from rounded floats).
        if "hits" in false_hit:
            served = int(false_hit["hits"])
        else:
            served = int(round(hr * n))
        if "false_hits_count" in false_hit:
            false_count = int(false_hit["false_hits_count"])
        elif isinstance(false_hit.get("false_hits"), list):
            false_count = len(false_hit["false_hits"])
        else:
            false_count = int(round(fhr * served))
        false_hits_served, false_hits_count = served, false_count
        lo, hi = _wilson_ci(false_count, served)
        headline["false_hit_rate"] = {
            "value": fhr,
            "lo": lo,
            "hi": hi,
            "hit_rate": hr,
            "n": n,
            "hits": served,
            "false_hits": false_count,
        }

    # --- down-route quality delta (the true cost of down-routing) ---
    if quality is not None:
        degr = quality.get("degradations", [])
        headline["downroute_quality_delta"] = _rate_with_ci(degr, seed=seed) if degr else {
            "value": float(quality.get("downroute_quality_delta", 0.0)), "lo": 0.0, "hi": 0.0, "n": 0,
        }
        diagnostic["small_correct_rate"] = _rate_with_ci(quality.get("small_correct", []), seed=seed)
        diagnostic["large_correct_rate"] = _rate_with_ci(quality.get("large_correct", []), seed=seed)

    # --- token prune (only if the gateway measured it) ---
    if "token_prune" in gateway_metrics:
        headline["token_prune"] = gateway_metrics["token_prune"]

    # --- distilled judge: DIAGNOSTIC ONLY (demoted from headline) ---
    # On the deterministic MockProvider the distilled-judge kappa measures lexical
    # separability of the planted `::DEGRADED` token -- a MECHANISM check, not RQ3
    # distilled-quality evidence -- so it lives in diagnostic, never headline.
    judge = gateway_metrics.get("judge")
    if judge is not None:
        if "kappa_student_gold" in judge:
            diagnostic["judge_student_vs_gold"] = float(judge["kappa_student_gold"])
        if "calibration" in judge:
            diagnostic["judge_calibration"] = judge["calibration"]
        if "kappa_student_teacher" in judge:
            diagnostic["student_vs_teacher_kappa"] = float(judge["kappa_student_teacher"])
        if "kappa_teacher_gold" in judge:
            diagnostic["teacher_vs_gold_kappa"] = float(judge["kappa_teacher_gold"])
        diagnostic["judge_disclosure"] = (
            "On the deterministic MockProvider the distilled-judge kappa measures "
            "lexical separability of the planted `::DEGRADED` token -- a MECHANISM "
            "check, NOT RQ3 distilled-quality evidence.")

    # --- Holm-Bonferroni across the FULL family of available hypotheses ---
    # One family covers cost, cache hit-rate, latency, routed quality, and
    # false-hit rate; bootstrap p's are CI-inversion pseudo-p floored at 1e-4.
    sig_metrics: list[str] = []
    sig_pvals: list[float] = []

    def _add_sig(metric: str, p):
        if p is None or p != p:  # skip NaN/undefined
            return
        sig_metrics.append(metric)
        sig_pvals.append(max(float(p), 1e-4))

    if "cost_saved_abs" in headline:
        _add_sig("cost_saved_abs", headline["cost_saved_abs"].get("p_two_sided"))
    if plane_a is not None and hit_ind:
        hp = stats.paired_bootstrap(
            hit_ind, [0.0] * len(hit_ind), seed=seed, clusters=trace_clusters
        )
        _add_sig("cache_hit_rate", hp.get("p_two_sided"))
    if plane_a is not None:
        base_lat = plane_a.get("per_request_baseline_latency", [])
        aegis_lat = plane_a.get("per_request_aegis_latency", [])
        if base_lat and aegis_lat:
            lp = stats.paired_bootstrap(
                base_lat, aegis_lat, seed=seed, clusters=trace_clusters
            )
            _add_sig("latency_delta", lp.get("p_two_sided"))
    if quality is not None and quality.get("large_correct") and quality.get("small_correct"):
        qp = stats.paired_bootstrap(quality["large_correct"], quality["small_correct"], seed=seed)
        _add_sig("downroute_quality_delta", qp.get("p_two_sided"))
    if false_hits_served > 0:
        f_ind = [1] * false_hits_count + [0] * (false_hits_served - false_hits_count)
        fp = stats.paired_bootstrap(f_ind, [0.0] * len(f_ind), seed=seed)
        _add_sig("false_hit_rate", fp.get("p_two_sided"))
    if sig_pvals:
        headline["significance"] = {
            "metrics": sig_metrics,
            "pvalues": sig_pvals,
            "rejected": stats.holm_bonferroni(sig_pvals),
            "method": "holm-bonferroni",
            "family_size": len(sig_pvals),
            "note": "bootstrap p-values are CI-inversion pseudo-p, floored at 1e-4.",
        }

    mechanism = _mechanism(treatment_store)

    # --- pre-registration: hash the primary analysis plan for auditability ---
    prereg = {
        "primary_kpi": "cost_saved_pct",
        "corpus": "Tier-B",
        "headline_seed": seed,
        "metrics": ["cost_saved_pct", "cache_hit_rate", "false_hit_rate",
                    "downroute_quality_delta"],
    }
    prereg_sha256 = hashlib.sha256(
        json.dumps(prereg, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    report = {
        "headline": headline,
        "diagnostic": diagnostic,
        "mechanism": mechanism if mechanism is not None else {},
        "meta": {
            "seed": seed,
            "n_requests": n_requests,
            "n_baseline_traces": len(baseline_store.all_trace_ids()),
            "n_treatment_traces": len(treatment_store.all_trace_ids()),
            "corpus_tier_note": ("headline == Tier-B (emergent-structure synthetic); "
                                 "mechanism == Tier-A (planted signal, held-out labels); "
                                 "see DESIGN.md §11.1."),
            "prereg": prereg,
            "prereg_sha256": prereg_sha256,
            "hardware": _host_spec(),
        },
    }
    return _round(report)
