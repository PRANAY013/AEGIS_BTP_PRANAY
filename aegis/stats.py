"""Statistical primitives for honest, reproducible KPIs (DESIGN.md §11.4).

Pure numpy, no scipy/statsmodels: every headline number in AEGIS ships with a
95% bootstrap CI, before->after deltas use a *paired* bootstrap on per-request
values (not an unpaired t-test), agreement uses Cohen's kappa, and the ~8
KPIs x ablations get a Holm-Bonferroni multiple-comparison correction. All
functions are deterministic given `seed` so a benchmark run reproduces exactly.
"""
from __future__ import annotations

import hashlib
import math
import random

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
