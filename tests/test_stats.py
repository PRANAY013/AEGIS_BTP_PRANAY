"""Unit tests for aegis.metrics — known cases with closed-form answers."""
from __future__ import annotations

import math

import aegis.metrics as stats


def test_bootstrap_ci_constant_data():
    r = stats.bootstrap_ci([3.0, 3.0, 3.0, 3.0])
    assert r["mean"] == 3.0
    assert r["lo"] == 3.0 and r["hi"] == 3.0
    assert r["n"] == 4


def test_bootstrap_ci_empty():
    r = stats.bootstrap_ci([])
    assert r["n"] == 0
    assert math.isnan(r["mean"]) and math.isnan(r["lo"]) and math.isnan(r["hi"])


def test_bootstrap_ci_drops_non_finite():
    # NaN/inf are filtered before resampling so they can't poison the estimate.
    clean = stats.bootstrap_ci([2.0, 4.0, 6.0], iters=2000, seed=3)
    dirty = stats.bootstrap_ci([2.0, float("nan"), 4.0, float("inf"), 6.0],
                               iters=2000, seed=3)
    assert dirty == clean


def test_bootstrap_ci_all_non_finite_is_nan():
    r = stats.bootstrap_ci([float("nan"), float("inf")])
    assert r["n"] == 0
    assert math.isnan(r["mean"])


def test_bootstrap_ci_brackets_mean_and_is_deterministic():
    data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    r1 = stats.bootstrap_ci(data, iters=2000, seed=7)
    r2 = stats.bootstrap_ci(data, iters=2000, seed=7)
    assert r1 == r2  # deterministic given seed
    assert r1["lo"] <= r1["mean"] <= r1["hi"]


def test_paired_bootstrap_constant_positive_delta():
    a = [2.0, 2.0, 2.0]
    b = [1.0, 1.0, 1.0]
    r = stats.paired_bootstrap(a, b)
    assert r["mean_delta"] == 1.0
    assert r["p_two_sided"] == 0.0  # constant non-zero shift is fully significant


def test_paired_bootstrap_zero_delta():
    r = stats.paired_bootstrap([1.0, 2.0], [1.0, 2.0])
    assert r["mean_delta"] == 0.0
    assert r["p_two_sided"] == 1.0


def test_paired_bootstrap_significant_savings():
    a = [10.0, 12.0, 11.0, 9.0, 13.0]   # baseline
    b = [1.0, 2.0, 1.5, 0.5, 2.0]        # aegis
    r = stats.paired_bootstrap(a, b, iters=3000, seed=1)
    assert r["mean_delta"] > 0
    assert r["lo"] > 0                    # CI excludes 0
    assert r["p_two_sided"] < 0.05


def test_paired_bootstrap_all_non_finite_is_nan():
    r = stats.paired_bootstrap([float("nan"), float("inf")], [1.0, 2.0])
    assert math.isnan(r["mean_delta"]) and math.isnan(r["p_two_sided"])


def test_cohen_kappa_identical():
    # >= 2 classes present in both raters => genuine perfect agreement is 1.0
    assert stats.cohen_kappa([0, 1, 0, 1, 1], [0, 1, 0, 1, 1]) == 1.0


def test_cohen_kappa_single_class_is_nan():
    # A single-class rater has no variation, so kappa is undefined -> NaN,
    # NOT a misleadingly confident 1.0.
    assert math.isnan(stats.cohen_kappa([1, 1, 1], [1, 1, 1]))
    # undefined even if the other rater does vary
    assert math.isnan(stats.cohen_kappa([1, 1, 1, 1], [0, 1, 0, 1]))


def test_cohen_kappa_total_disagreement_is_negative():
    k = stats.cohen_kappa([0, 0, 1, 1], [1, 1, 0, 0])
    assert k < 0.0


def test_cluster_bootstrap_wider_than_iid_for_clustered_data():
    # 4 clusters x 5 identical observations each: i.i.d. resampling pretends
    # there are 20 independent samples; cluster bootstrap sees only 4.
    data = [0.0] * 5 + [1.0] * 5 + [0.0] * 5 + [1.0] * 5
    clusters = ["c1"] * 5 + ["c2"] * 5 + ["c3"] * 5 + ["c4"] * 5
    iid = stats.bootstrap_ci(data, iters=3000, seed=1)
    cl = stats.cluster_bootstrap_ci(data, clusters, iters=3000, seed=1)
    assert cl["mean"] == iid["mean"] == 0.5
    assert (cl["hi"] - cl["lo"]) > (iid["hi"] - iid["lo"])
    assert cl == stats.bootstrap_ci(data, iters=3000, seed=1, clusters=clusters)


def test_cluster_bootstrap_requires_aligned_clusters():
    try:
        stats.bootstrap_ci([1.0, 2.0], clusters=["only-one"])
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected ValueError for misaligned clusters")


def test_paired_cluster_bootstrap_deterministic_and_brackets_mean():
    a = [10.0, 9.0, 8.0, 3.0, 2.0, 1.0]
    b = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    clusters = ["t1", "t1", "t1", "t2", "t2", "t2"]
    r1 = stats.cluster_paired_bootstrap(a, b, clusters, iters=2000, seed=3)
    r2 = stats.cluster_paired_bootstrap(a, b, clusters, iters=2000, seed=3)
    assert r1 == r2
    assert r1["mean_delta"] == (sum(a) - sum(b)) / len(a)
    assert r1["lo"] <= r1["mean_delta"] <= r1["hi"]
    assert 0.0 <= r1["p_two_sided"] <= 1.0


def test_holm_bonferroni_basic():
    # smallest p rejected, clearly-null large p not rejected
    rejected = stats.holm_bonferroni([0.001, 0.6, 0.04], alpha=0.05)
    assert rejected[0] is True
    assert rejected[1] is False


def test_holm_bonferroni_all_null():
    assert stats.holm_bonferroni([0.9, 0.8, 0.7]) == [False, False, False]


def test_holm_bonferroni_empty():
    assert stats.holm_bonferroni([]) == []
