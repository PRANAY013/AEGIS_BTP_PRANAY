"""Offline M3 fit/audit pipeline — group-disjoint ATP training + GER building.

Everything here runs offline over a recorded ``TraceStore``. Labels come from
*completed* traces (offline supervision only); features come strictly from the
causal span prefix available before each request. Group splits are disjoint by
task/trace id so no task appears in more than one of train / cal / test.

This is a MECHANISM evaluation on the offline mock workload, not a claim of
real-world ATP accuracy. Uncalibrated artifacts fail closed in the gateway.
"""
from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Callable, Optional

import numpy as np

from .embeddings import HashingEmbedder, get_embedder
from .experience import ExperienceStore
from .predictor import (
    HEADS, N_HEADS, PrefixFeaturizer, TrajectoryPredictor,
    leakage_audit, span_request_text as _span_request_text,
)
from .providers import MockProvider, prompt_difficulty
from .schema import (
    FLAG_LOOP,
    FLAG_NO_TERMINATE,
    FLAG_SCHEMA_VIOLATION,
    KIND_LLM,
    OUTCOME_FAIL,
)


def _grouped_split(groups: list[str], seed: int = 42) -> dict[str, str]:
    """Deterministic 40/20/40 group-disjoint split by stable group hash."""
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


def build_atp_dataset(store, *, config=None, embedder=None,
                      small_label_fn: Optional[Callable[[str], float]] = None,
                      group_key: str = "task") -> dict:
    """Featurize every LLM span from its causal prefix; attach offline labels.

    ``small_label_fn(request_text) -> 1.0/0.0`` defaults to the MockProvider's
    difficulty rule (disclosed offline mechanism supervision). Pass an explicit
    label function for real-model traces; returns NaN for the ``small`` head
    when no labeling rule applies (so the predictor fails closed).
    """
    emb = (embedder or (get_embedder(config) if config is not None else None)
           or HashingEmbedder(dim=256))
    feat = PrefixFeaturizer(emb, dim=getattr(emb, "dim", 256))
    if small_label_fn is None:
        small_label_fn = lambda text: float(
            prompt_difficulty(text) < MockProvider.HARD_THRESHOLD
        )
    X: list[np.ndarray] = []
    Y: list[list[float]] = []
    groups: list[str] = []
    meta: list[dict] = []
    for tid in store.all_trace_ids():
        trace = store.get_trace(tid)
        if trace is None:
            continue
        spans = store.spans_for(tid)
        group = str(getattr(trace, group_key, "") or tid)
        future_failed = (trace.outcome == OUTCOME_FAIL) or any(
            set(s.flags or []) & {FLAG_LOOP, FLAG_SCHEMA_VIOLATION, FLAG_NO_TERMINATE}
            for s in spans
        )
        for i, span in enumerate(spans):
            if span.kind != KIND_LLM:
                continue
            prefix = spans[:i]
            text = _span_request_text(span)
            x = feat.build(prefix, text, (span.request_params or {}).get("tools") or [])
            future_red = any(
                FLAG_LOOP in (s.flags or []) for s in spans[i + 1:]
            )
            X.append(x)
            Y.append([
                float(future_failed),
                float(future_red),
                float(small_label_fn(text)),
                float(future_failed),
            ])
            groups.append(group)
            meta.append({"trace_id": tid, "span_id": span.span_id,
                         "group": group, "step_idx": i})
    if not X:
        return {"features": np.zeros((0, feat.out_dim)),
                "labels": np.zeros((0, N_HEADS)), "groups": [], "meta": []}
    return {"features": np.vstack(X), "labels": np.asarray(Y, dtype=float),
            "groups": groups, "meta": meta}


def fit_and_evaluate_atp(store, *, config=None, seed: int = 42,
                         alpha: float = 0.1, embedder=None,
                         small_label_fn=None, min_groups: int = 8) -> dict:
    """Group-disjoint train/cal/test fit + conformal + leakage/latency audit."""
    ds = build_atp_dataset(store, config=config, embedder=embedder,
                           small_label_fn=small_label_fn)
    groups = sorted(set(ds["groups"]))
    if len(groups) < min_groups:
        raise ValueError(
            f"ATP evaluation requires >= {min_groups} disjoint groups; got {len(groups)}"
        )
    split = _grouped_split(groups, seed=seed)
    sidx = {"train": [], "cal": [], "test": []}
    for i, g in enumerate(ds["groups"]):
        sidx[split[g]].append(i)

    X, Y = ds["features"], ds["labels"]
    emb = (embedder or (get_embedder(config) if config is not None else None)
           or HashingEmbedder(dim=256))
    feat = PrefixFeaturizer(emb, dim=getattr(emb, "dim", 256))
    if feat.out_dim != X.shape[1]:
        raise ValueError(f"feature width {X.shape[1]} != featurizer {feat.out_dim}")
    predictor = TrajectoryPredictor(feat, alpha=alpha)
    predictor.fit(X[sidx["train"]], Y[sidx["train"]])
    cal_info = predictor.fit_calibration(X[sidx["cal"]], Y[sidx["cal"]])

    # Calibration + conformal test evaluation on the small/safe-route head
    ht = HEADS.index("small")
    p_test = predictor.predict_proba(X[sidx["test"]])[:, ht]
    y_test = Y[sidx["test"], ht]
    cal_ece = predictor.calibration_error(X[sidx["cal"]], Y[sidx["cal"]], "small")
    test_ece = predictor.calibration_error(X[sidx["test"]], Y[sidx["test"]], "small")
    q = predictor.q_hat.get("small", 1.0)
    cutoff = 1.0 - q
    sets = []
    for p in p_test:
        s = tuple(b for b, prob in ((1, p), (0, 1.0 - p)) if prob >= cutoff - 1e-12)
        sets.append(s if len(s) == 1 else (0, 1))
    coverage = sum(int(y in s) for y, s in zip(y_test, sets)) / len(y_test)
    abstain = sum(len(s) != 1 for s in sets) / len(sets)
    downroute = sum(1 for s in sets if s == (1,)) / len(sets)

    # Measured featurizer + inference latency, one real test row at a time.
    import time

    lat = []
    spans_cache: dict[str, list] = {}
    prepared = []
    for i in sidx["test"]:
        m = ds["meta"][i]
        tid = m["trace_id"]
        if tid not in spans_cache:
            spans_cache[tid] = store.spans_for(tid)
        spans = spans_cache[tid]
        idx = int(m["step_idx"])
        prefix = spans[:idx]
        text = _span_request_text(spans[idx])
        tools = (spans[idx].request_params or {}).get("tools") or []
        prepared.append((prefix, text, tools))
    for prefix, text, tools in prepared:
        t0 = time.perf_counter()
        predictor.predict(prefix, text, tools)
        lat.append((time.perf_counter() - t0) * 1000.0)

    sample_meta = ds["meta"][sidx["test"][0]]
    sample_spans = spans_cache[sample_meta["trace_id"]][:sample_meta["step_idx"]]
    sample_text = _span_request_text(
        spans_cache[sample_meta["trace_id"]][sample_meta["step_idx"]]
    )
    leak = leakage_audit(predictor.predict, sample_spans, sample_text, [])
    return {
        "n": len(X),
        "groups": len(groups),
        "split_groups": {k: len({ds["groups"][i] for i in v}) for k, v in sidx.items()},
        "split_rows": {k: len(v) for k, v in sidx.items()},
        "model": predictor.to_dict(),
        "calibration_info": cal_info,
        "ece_cal": cal_ece,
        "ece_test": test_ece,
        "conformal": {"alpha": alpha, "q_hat": q,
                      "coverage": coverage, "abstain_rate": abstain,
                      "downroute_rate": downroute},
        "latency_ms": {"p50": float(np.percentile(lat, 50)),
                       "p95": float(np.percentile(lat, 95)),
                       "max": float(max(lat))},
        "leakage_audit": leak,
        "predictor": predictor,
    }


def build_experience_from_store(store, *, config=None, namespace: str = "default") -> dict:
    """Ingest all terminal traces (in causal ended_at order) into ExperienceStore."""
    exp = ExperienceStore(config)
    traces = [t for t in store.all_traces()]
    traces.sort(key=lambda t: (t.ended_at or t.started_at, t.trace_id))
    admitted = 0
    lessons = 0
    rejected: dict[str, int] = defaultdict(int)
    for t in traces:
        spans = store.spans_for(t.trace_id)
        tier = "standard"
        try:
            from .reputation import agent_tier_for_store
            tier = agent_tier_for_store(store, t.agent_id,
                                        before=t.ended_at).tier
        except Exception:
            pass
        ok, reason = exp._admit(t, spans, namespace, tier=tier)
        if not ok:
            rejected[reason] += 1
            continue
        out = exp.ingest_trace(store, t.trace_id, namespace=namespace,
                               now=t.ended_at or t.started_at)
        admitted += 1
        lessons += len(out)
        if not out:
            rejected["no_divergent_motif"] += 1
    return {"experience": exp, "admitted_traces": admitted,
            "lessons": lessons, "rejected": dict(rejected)}
