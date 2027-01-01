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
import html
import json
import math
import platform
import random
import sys
from typing import Any, Optional

import numpy as np

from .schema import OUTCOME_FAIL


def _host_spec() -> str:
    """Best-effort benchmark host spec for reproducibility (latency is simulated
    by the MockProvider, so this documents the environment, not the LLM timing)."""
    proc = platform.processor() or platform.machine() or "unknown-cpu"
    return f"{platform.system()} {platform.release()} / {proc} / Python {sys.version.split()[0]}"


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
    ci = bootstrap_ci([float(x) for x in indicators], seed=seed, clusters=clusters)
    return {"value": ci["mean"], "lo": ci["lo"], "hi": ci["hi"], "n": ci["n"]}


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


def headline_value(headline: dict, key: str):
    """Extract a KPI value whether the field is a scalar or {value: ...}."""
    x = headline.get(key)
    return x.get("value") if isinstance(x, dict) else x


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
        cost_abs = dict(paired_bootstrap(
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
        lo, hi = wilson_interval(false_count, served)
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
        hp = paired_bootstrap(
            hit_ind, [0.0] * len(hit_ind), seed=seed, clusters=trace_clusters
        )
        _add_sig("cache_hit_rate", hp.get("p_two_sided"))
    if plane_a is not None:
        base_lat = plane_a.get("per_request_baseline_latency", [])
        aegis_lat = plane_a.get("per_request_aegis_latency", [])
        if base_lat and aegis_lat:
            lp = paired_bootstrap(
                base_lat, aegis_lat, seed=seed, clusters=trace_clusters
            )
            _add_sig("latency_delta", lp.get("p_two_sided"))
    if quality is not None and quality.get("large_correct") and quality.get("small_correct"):
        qp = paired_bootstrap(quality["large_correct"], quality["small_correct"], seed=seed)
        _add_sig("downroute_quality_delta", qp.get("p_two_sided"))
    if false_hits_served > 0:
        f_ind = [1] * false_hits_count + [0] * (false_hits_served - false_hits_count)
        fp = paired_bootstrap(f_ind, [0.0] * len(f_ind), seed=seed)
        _add_sig("false_hit_rate", fp.get("p_two_sided"))
    if sig_pvals:
        headline["significance"] = {
            "metrics": sig_metrics,
            "pvalues": sig_pvals,
            "rejected": holm_bonferroni(sig_pvals),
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


# ---------------------------------------------------------------------------
# Statistical primitives (bootstrap/Wilson/linear-model/splits)
# ---------------------------------------------------------------------------
def wilson_interval(successes: int, n: int, z: float = 1.959963984540054
                    ) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (95% by default).

    Preferred over the normal approximation for small n and extreme rates: it
    stays inside [0, 1] and does not collapse to a zero-width CI at p in {0, 1}.
    Used by both metrics CIs and deterministic agent-tier scoring.
    """
    if n <= 0:
        return 0.0, 0.0
    p = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))
    return max(0.0, center - half), min(1.0, center + half)


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def binary_nll(logits: np.ndarray, y: np.ndarray, temperature: float = 1.0) -> float:
    """Temperature-scaled binary cross-entropy (numpy-only)."""
    s = np.asarray(logits, dtype=float) / max(float(temperature), 1e-6)
    y = np.asarray(y, dtype=float)
    loss = np.logaddexp(0.0, s) - y * s
    return float(loss.mean()) if loss.size else 0.0


def expected_calibration_error(p, y, bins: int = 10) -> float:
    """Equal-width binned ECE (p==1.0 counted in the last bin)."""
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    n = p.size
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p < hi) if i < bins - 1 else (p >= lo) & (p <= hi)
        if not np.any(mask):
            continue
        conf = float(p[mask].mean())
        acc = float(y[mask].mean())
        ece += (float(mask.sum()) / n) * abs(acc - conf)
    return float(ece)


def conformal_quantile(scores: list[float], alpha: float = 0.1) -> float:
    """Finite-sample split-conformal quantile of nonconformity scores.

    Returns the ceil((n+1)(1-alpha))-th smallest calibration score (clamped to
    the available range). ``scores`` are e.g. ``1 - p_true_label``.
    """
    vals = sorted(float(s) for s in scores)
    if not vals:
        return 1.0
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")
    k = math.ceil((len(vals) + 1) * (1.0 - alpha))
    k = max(1, min(len(vals), k))
    return vals[k - 1]


def conformal_prediction_set(prob_good: float, q_hat: float) -> tuple[int, ...]:
    """Binary split-conformal prediction set from P(label=1) and threshold q_hat.

    A label is included when its probability >= 1 - q_hat. Returns (), (0,), (1,)
    or the ambiguous set (0, 1). Callers should abstain unless the set is a
    singleton.
    """
    cutoff = 1.0 - float(q_hat)
    p1 = float(prob_good)
    p0 = 1.0 - p1
    out = []
    if p0 >= cutoff - 1e-12:
        out.append(0)
    if p1 >= cutoff - 1e-12:
        out.append(1)
    return tuple(out)


# Student-t two-sided 0.975 critical values by degrees of freedom (df 1..30);
# normal approx (1.96) beyond. Keeps the sweep numpy-only, no scipy.
_T_CRIT_95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
    8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145,
    15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086, 21: 2.080,
    22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048,
    29: 2.045, 30: 2.042,
}


def t_crit_95(df: int) -> float:
    if df <= 0:
        return float("nan")
    return _T_CRIT_95.get(df, 1.96)


def _cluster_boot_means(d: np.ndarray, clusters: np.ndarray, iters: int, seed: int) -> np.ndarray:
    """Cluster-resample (episode/trace block bootstrap) means of ``d``."""
    uniq = list(dict.fromkeys(clusters.tolist()))
    sums = np.array([d[clusters == c].sum() for c in uniq], dtype=float)
    counts = np.array([int((clusters == c).sum()) for c in uniq], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), size=(iters, len(uniq)))
    return sums[idx].sum(axis=1) / counts[idx].sum(axis=1)


def bootstrap_ci(
    data: list[float], iters: int = 10000, ci: float = 0.95, seed: int = 0,
    clusters: list | None = None,
) -> dict:
    """Mean of `data` with a percentile bootstrap CI.

    When ``clusters`` (e.g. trace/episode ids, one per observation) is supplied,
    whole clusters are resampled as blocks so correlated steps inside one trace
    are not treated as independent samples. Non-finite observations are dropped
    before resampling; constant/single-item data collapses to lo == hi == mean;
    if nothing finite remains every field is NaN with n == 0.
    """
    arr = np.asarray(list(data), dtype=float)
    cl = None
    if clusters is not None:
        cl = np.asarray(list(clusters), dtype=object)
        if cl.size != arr.size:
            raise ValueError("clusters must have the same length as data")
        mask = np.isfinite(arr)
        arr = arr[mask]
        cl = cl[mask]
    else:
        arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        nan = float("nan")
        return {"mean": nan, "lo": nan, "hi": nan, "n": 0}
    mean = float(arr.mean())
    if n == 1 or bool(np.all(arr == arr[0])):
        return {"mean": mean, "lo": mean, "hi": mean, "n": n}
    if cl is not None:
        means = _cluster_boot_means(arr, cl, iters, seed)
    else:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n, size=(iters, n))
        means = arr[idx].mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    return {
        "mean": mean,
        "lo": float(np.quantile(means, alpha)),
        "hi": float(np.quantile(means, 1.0 - alpha)),
        "n": n,
    }


def cluster_bootstrap_ci(
    data: list[float], clusters: list, iters: int = 10000, ci: float = 0.95, seed: int = 0
) -> dict:
    """Explicit trace/episode-clustered bootstrap CI (wrapper over bootstrap_ci)."""
    return bootstrap_ci(data, iters=iters, ci=ci, seed=seed, clusters=clusters)


def paired_bootstrap(
    a: list[float], b: list[float], iters: int = 10000, ci: float = 0.95, seed: int = 0,
    clusters: list | None = None,
) -> dict:
    """Paired bootstrap on the elementwise delta (a - b).

    When ``clusters`` is supplied the paired deltas are resampled by whole
    cluster (trace/episode), preserving within-episode correlation.
    `p_two_sided` is twice the smaller tail mass relative to 0.
    """
    aa = np.asarray(list(a), dtype=float)
    bb = np.asarray(list(b), dtype=float)
    n = int(min(aa.size, bb.size))
    d = aa[:n] - bb[:n]
    cl = None
    if clusters is not None:
        cl = np.asarray(list(clusters), dtype=object)
        if cl.size < n:
            raise ValueError("clusters must have at least as many entries as paired observations")
        cl = cl[:n]
        mask = np.isfinite(d)
        d = d[mask]
        cl = cl[mask]
    else:
        d = d[np.isfinite(d)]  # drop pairs with a non-finite delta before resampling
    n = int(d.size)
    if n == 0:
        nan = float("nan")
        return {"mean_delta": nan, "lo": nan, "hi": nan, "p_two_sided": nan}
    mean_delta = float(d.mean())
    if n == 1 or bool(np.all(d == d[0])):
        # No variability: a constant non-zero shift is maximally significant.
        p = 0.0 if d[0] != 0.0 else 1.0
        return {"mean_delta": mean_delta, "lo": mean_delta, "hi": mean_delta, "p_two_sided": p}
    if cl is not None:
        boot = _cluster_boot_means(d, cl, iters, seed)
    else:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n, size=(iters, n))
        boot = d[idx].mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    p_left = float(np.mean(boot <= 0.0))
    p_right = float(np.mean(boot >= 0.0))
    p = float(min(1.0, 2.0 * min(p_left, p_right)))
    return {
        "mean_delta": mean_delta,
        "lo": float(np.quantile(boot, alpha)),
        "hi": float(np.quantile(boot, 1.0 - alpha)),
        "p_two_sided": p,
    }


def cluster_paired_bootstrap(
    a: list[float], b: list[float], clusters: list, iters: int = 10000,
    ci: float = 0.95, seed: int = 0,
) -> dict:
    """Explicit trace/episode-clustered paired bootstrap wrapper."""
    return paired_bootstrap(a, b, iters=iters, ci=ci, seed=seed, clusters=clusters)


def cohen_kappa(y1: list[int], y2: list[int]) -> float:
    """Cohen's kappa: chance-corrected agreement between two label vectors.

    kappa = 1.0 for identical labels when >= 2 classes are present; ~0 for
    chance agreement. When either rater shows no variation (a single class), the
    statistic is undefined (pe == 1 => division by zero), so we return NaN rather
    than a misleadingly confident 1.0/0.0.
    """
    a = np.asarray(list(y1))
    b = np.asarray(list(y2))
    n = int(a.size)
    if n == 0 or b.size != n:
        return 0.0
    if np.unique(a).size < 2 or np.unique(b).size < 2:
        return float("nan")
    po = float(np.mean(a == b))
    labels = np.unique(np.concatenate([a, b]))
    pe = 0.0
    for lbl in labels:
        pe += float(np.mean(a == lbl)) * float(np.mean(b == lbl))
    if pe >= 1.0:
        return 1.0 if po >= 1.0 else 0.0
    return float((po - pe) / (1.0 - pe))


def holm_bonferroni(pvals: list[float], alpha: float = 0.05) -> list[bool]:
    """Holm-Bonferroni step-down correction; returns a per-hypothesis reject mask.

    Controls family-wise error across the KPI x ablation grid (DESIGN.md §11.4):
    sort p ascending, compare the k-th smallest against alpha/(m-k), and stop
    rejecting at the first failure (all larger p-values keep their nulls).
    """
    p = np.asarray(list(pvals), dtype=float)
    m = int(p.size)
    if m == 0:
        return []
    order = np.argsort(p, kind="stable")
    rejected = np.zeros(m, dtype=bool)
    for rank, i in enumerate(order):
        if p[i] <= alpha / (m - rank):
            rejected[i] = True
        else:
            break
    return [bool(x) for x in rejected]


# --- group-disjoint splits (single home for bench + judge + ATP) ---

def grouped_split_two(groups: list, seed: int = 42) -> tuple[list[int], list[int]]:
    """Deterministic dev/test split by GROUP, never splitting a group across sides."""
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


def grouped_split_three(groups: list, labels: list | None = None, seed: int = 42,
                         train_frac: float = 0.4, cal_frac: float = 0.2
                         ) -> tuple[list[int], list[int], list[int]]:
    """Deterministic GROUP-disjoint train/cal/test split.

    Fractions default to 40/20/40 (the spec's BFCL split). When ``labels`` are
    supplied, groups containing both classes are spread across all three splits
    first so train/cal/test each see both classes where possible.
    """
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


def grouped_split_map(groups: list[str], seed: int = 42) -> dict[str, str]:
    """Deterministic 40/20/40 group-disjoint split by stable group hash.

    Returns a group -> "train"|"cal"|"test" mapping (used by the ATP fit,
    where row-level group ids are already deduplicated upstream)."""
    order = sorted(groups, key=lambda g: hashlib.sha256(
        f"{seed}|{g}".encode()).hexdigest())
    n = len(order)
    n_cal = max(1, int(0.2 * n))
    n_test = max(1, int(0.4 * n))
    out: dict[str, str] = {}
    for i, g in enumerate(order):
        if i < n_cal:
            out[g] = "cal"
        elif i < n_cal + n_test:
            out[g] = "test"
        else:
            out[g] = "train"
    return out


def jaccard_similarity(a: set, b: set) -> float:
    """|a∩b|/|a∪b|; both empty report 0.0 (no evidence of agreement)."""
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


# ---------------------------------------------------------------------------
# M5 HTML dashboard rendering
# ---------------------------------------------------------------------------
def _fmt(x: Any) -> str:
    if isinstance(x, float):
        return f"{x:.4f}"
    return html.escape(str(x))


def _ci(d: dict | None) -> str:
    if not isinstance(d, dict):
        return _fmt(d)
    if "value" in d and "lo" in d:
        return f"{_fmt(d['value'])} <span class='ci'>[{_fmt(d['lo'])}, {_fmt(d['hi'])}]</span>"
    if "mean_delta" in d:
        return f"{_fmt(d['mean_delta'])} <span class='ci'>[{_fmt(d['lo'])}, {_fmt(d['hi'])}], p={_fmt(d.get('p_two_sided'))}</span>"
    if "mean" in d and "lo" in d:
        return f"{_fmt(d['mean'])} <span class='ci'>[{_fmt(d['lo'])}, {_fmt(d['hi'])}]</span>"
    return _fmt(json.dumps(d))


def _kv_table(d: dict) -> str:
    rows = "".join(
        f"<tr><td>{html.escape(str(k))}</td><td>{_ci(v) if isinstance(v, dict) else _fmt(v)}</td></tr>"
        for k, v in d.items()
    )
    return f"<table>{rows}</table>" if rows else "<p class='muted'>(none)</p>"


def render_report(bundle: dict, out_path: str) -> str:
    kpis = bundle.get("kpis", {})
    headline = kpis.get("headline", {})
    diagnostic = kpis.get("diagnostic", {})
    mechanism = kpis.get("mechanism", {})       # Tier-B emergent-duplication recovery
    meta = kpis.get("meta", {})

    safety = bundle.get("safety", {})
    regression = bundle.get("regression", {})
    rq1 = bundle.get("rq1", {})
    failure = bundle.get("failure_report", {})
    gw = bundle.get("gateway_metrics", {})
    plane_a = bundle.get("plane_a", {})
    policies = bundle.get("policies_summary", {})
    corpus = bundle.get("corpus", {})
    tier_a_kpis = bundle.get("tier_a_kpis", {})
    tier_a_mech = tier_a_kpis.get("mechanism", {})  # the REAL Tier-A ground-truth block

    css = """
    :root{color-scheme:light dark;}
    body{font:14px/1.5 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;margin:0;padding:2rem;
         background:#0f1220;color:#e8eaf2;}
    @media (prefers-color-scheme:light){body{background:#f7f8fc;color:#1a1c25;}}
    h1{font-size:1.5rem;margin:0 0 .25rem;} h2{font-size:1.05rem;margin:1.6rem 0 .5rem;border-bottom:1px solid #8884;padding-bottom:.25rem;}
    .sub{opacity:.7;margin:0 0 1rem;} .muted{opacity:.6;}
    .cards{display:flex;flex-wrap:wrap;gap:.75rem;margin:.5rem 0 1rem;}
    .card{background:#ffffff10;border:1px solid #8883;border-radius:10px;padding:.75rem 1rem;min-width:170px;}
    .card .n{font-size:1.4rem;font-weight:600;} .card .l{opacity:.7;font-size:.8rem;}
    table{border-collapse:collapse;width:100%;margin:.25rem 0;} td,th{border:1px solid #8883;padding:.35rem .6rem;text-align:left;vertical-align:top;}
    .ci{opacity:.6;font-size:.85em;} .tag{display:inline-block;font-size:.72rem;padding:.1rem .5rem;border-radius:99px;border:1px solid #8886;margin-left:.5rem;}
    .warn{background:#f5a62322;border:1px solid #f5a62366;border-radius:8px;padding:.5rem .75rem;margin:.5rem 0;font-size:.9rem;}
    code{background:#8882;padding:.05rem .3rem;border-radius:4px;}
    """

    def card(label, value):
        return f"<div class='card'><div class='n'>{value}</div><div class='l'>{html.escape(label)}</div></div>"

    cost = headline.get("cost_saved_pct", {})
    hit = headline.get("cache_hit_rate", {})
    fh = headline.get("false_hit_rate", {})
    dq = headline.get("downroute_quality_delta", {})

    cards = "".join([
        card("cost saved %", _fmt(cost.get("value", "—")) if isinstance(cost, dict) else _fmt(cost)),
        card("cache hit-rate", _fmt(hit.get("value", "—")) if isinstance(hit, dict) else _fmt(hit)),
        card("false-hit rate", _fmt(fh.get("value", "—")) if isinstance(fh, dict) else _fmt(fh)),
        card("downroute quality Δ", _fmt(dq.get("value", "—")) if isinstance(dq, dict) else _fmt(dq)),
        card("safety pass-rate", _fmt(safety.get("pass_rate", "—"))),
    ])

    ta = corpus.get("tier_a", {})
    tb = corpus.get("tier_b", {})
    tier_warn = (
        "<div class='warn'><b>Honesty note.</b> <b>Headline KPIs are Tier-B</b>, an "
        "<b>emergent-structure SYNTHETIC</b> corpus: duplication <i>emerges</i> from a fixed "
        f"intent bank under Zipf popularity (measured at <b>{_fmt(tb.get('measured_exact_dup_rate','—'))}</b>), "
        "so it is discovered rather than dialed — but it is <b>not</b> a claim of external validity. "
        "External validity requires real production traces, which are <b>not yet wired</b>. The "
        f"~{_fmt(tb.get('measured_exact_dup_rate','—'))} duplication is a property of the fixed intent bank and "
        "is <b>higher than realistic traffic</b>. Tier-A (planted duplication "
        f"{_fmt(ta.get('measured_exact_dup_rate','—'))}) is shown separately as a <b>mechanism check</b>, never as a "
        "headline. Latency is reported end-to-end (misses pay embedding overhead); it is not excluded. False-hit "
        "rate is measured on an adversarial minimal-pair set.</div>"
    )

    html_doc = f"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>AEGIS — Benchmark Report</title><style>{css}</style></head><body>
<h1>AEGIS — Benchmark Report</h1>
<p class="sub">Agent Efficiency, Graph-Intelligence &amp; Scoring · seed={_fmt(meta.get('seed','—'))} · n_requests={_fmt(meta.get('n_requests','—'))}</p>
{tier_warn}
<div class="cards">{cards}</div>

<h2>Headline KPIs <span class="tag">Tier-B headline · 95% CIs</span></h2>
{_kv_table(headline)}

<h2>Diagnostic</h2>
{_kv_table(diagnostic)}

<h2>Tier-A mechanism (planted, held-out ground truth) <span class="tag">Tier-A ground truth (held out)</span></h2>
{_kv_table(tier_a_mech)}

<h2>Tier-B emergent duplication recovery <span class="tag">Tier-B (emergent, measured)</span></h2>
{_kv_table(mechanism)}

<h2>RQ1 — graph-mined policies: interpretable vs learned</h2>
{_kv_table(rq1)}

<h2>Safety invariants (Plane A, free)</h2>
{_kv_table(safety)}

<h2>Harness regression (determinism)</h2>
{_kv_table(regression)}

<h2>Failure-mode report</h2>
{_kv_table(failure)}

<h2>Policies mined <span class="tag">applied in shadow / enforce; prune = recommend-only</span></h2>
{_kv_table(policies)}

<h2>Gateway runtime counters</h2>
{_kv_table(gw)}

<h2>Plane-A counterfactual (free replay)</h2>
{_kv_table({k: v for k, v in plane_a.items() if not isinstance(v, list)})}

<p class="muted" style="margin-top:2rem">Generated by <code>aegis.report</code>. Self-contained; no external assets.</p>
</body></html>"""

    with open(out_path, "w") as fh:
        fh.write(html_doc)
    return out_path
