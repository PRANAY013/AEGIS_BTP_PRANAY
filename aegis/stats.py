"""Statistical primitives for honest, reproducible KPIs (DESIGN.md §11.4).

Pure numpy, no scipy/statsmodels: every headline number in AEGIS ships with a
95% bootstrap CI, before->after deltas use a *paired* bootstrap on per-request
values (not an unpaired t-test), agreement uses Cohen's kappa, and the ~8
KPIs x ablations get a Holm-Bonferroni multiple-comparison correction. All
functions are deterministic given `seed` so a benchmark run reproduces exactly.
"""
from __future__ import annotations

import math

import numpy as np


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
