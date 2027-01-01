"""M3 — Local-first Agent Trajectory Prediction (ATP).

Predicts four causal risk signals from the *prefix* graph G_{1:t} (all spans
completed strictly before step t+1) and the incoming request x_{t+1}:

  p_fail  — probability the trace will hit a reliability failure
  p_red   — probability of redundant next work (wasteful repeat / loop)
  p_small — probability the small model can answer x_{t+1} acceptably
  p_coach — probability a procedural GER lesson would help

Everything is numpy-only and CPU-cheap (< 2 ms target). The featurizer combines
hash-bucketed Weisfeiler-Lehman 1/2-hop transition motifs, loop/error dynamics,
and recency-weighted prefix embeddings. No trace/task id, held-out ``meta``
label, or future span can enter the feature vector (enforced by the API and by
dedicated leakage audits; see ``leakage_audit``).

Untrained or uncalibrated predictors FAIL CLOSED: probabilities are zero
(never an uninformative 0.5) and the conformal set is ``("large",)`` so the
gateway never down-routes on an uncalibrated signal (DESIGN.md §6.2).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass
from typing import Any, Callable, Optional

import numpy as np

from .embeddings import HashingEmbedder, get_embedder
from .providers import MockProvider, content_to_text, prompt_difficulty
from .schema import (
    ALL_FLAGS,
    FLAG_LOOP,
    FLAG_NO_TERMINATE,
    FLAG_SCHEMA_VIOLATION,
    KIND_LLM,
    KIND_TOOL,
    OUTCOME_FAIL,
)
from .metrics import (
    binary_nll,
    conformal_prediction_set,
    conformal_quantile,
    expected_calibration_error,
    grouped_split_map,
    sigmoid as _sigmoid,
)

# Any injected GER coaching block must not change featurization. Matches from
# the header to the next role-labelled turn or end of text.
_ENRICHMENT_BLOCK_RE = re.compile(
    r"\[AEGIS_EXPERIENCE\].*?(?=\n(?:user|system|assistant|tool):|$)", re.S
)

WL_BUCKETS = 32
WL_DIM = 2 * WL_BUCKETS
DYN_DIM = 12
HEADS = ("fail", "red", "small", "coach")
N_HEADS = len(HEADS)


def _bucket(label_a: str, label_b: str, n: int = WL_BUCKETS) -> int:
    h = hashlib.sha1(f"{label_a}->{label_b}".encode("utf-8")).digest()
    return int.from_bytes(h[:4], "big") % n


def _schema_depth(obj: Any, depth: int = 0) -> int:
    if isinstance(obj, dict):
        return max([depth] + [_schema_depth(v, depth + 1) for v in obj.values()])
    if isinstance(obj, list):
        return max([depth] + [_schema_depth(v, depth + 1) for v in obj])
    return depth


def span_request_text(span) -> str:
    """Canonical role-labelled request text for a span (shared with m3_fit)."""
    inp = getattr(span, "input", None)
    if isinstance(inp, dict) and isinstance(inp.get("messages"), list):
        parts = []
        for m in inp["messages"]:
            if isinstance(m, dict):
                parts.append(f"{m.get('role', '')}: {content_to_text(m.get('content'))}")
        return "\n".join(parts)
    return "" if inp is None else f"{getattr(span, 'kind', '')}:{inp}"


@dataclass
class TrajectoryPrediction:
    p_fail: float
    p_red: float
    p_small: float
    p_coach: float
    risk_score: float
    conformal_set_small: tuple[str, ...]   # ("small",) | ("large",) | ("small", "large")
    conformal_set_fail: tuple[int, ...]    # conformal set for the failure head
    calibrated: bool
    temperature: float = 1.0


class PrefixFeaturizer:
    """Causal G_{1:t} -> fixed-width feature vector.

    ``prefix_spans`` MUST contain only spans completed before the candidate
    request; the featurizer never reads ``store``, ``Trace``, or ``meta``.
    """

    def __init__(self, embedder=None, *, dim: int | None = None,
                 gamma: float = 0.7, max_steps: int = 12, max_prefix_spans: int = 32):
        if embedder is None:
            self.embedder = HashingEmbedder(dim=dim or 256)
            self.dim = int(self.embedder.dim)
        else:
            self.embedder = embedder
            self.dim = int(dim if dim is not None else getattr(embedder, "dim", 256))
        self.gamma = float(gamma)
        self.max_steps = int(max_steps)
        self.max_prefix_spans = int(max_prefix_spans)
        self.wl_dim = WL_DIM
        self.dyn_dim = DYN_DIM
        self.out_dim = WL_DIM + DYN_DIM + 2 * self.dim

    @staticmethod
    def _wl_counts(labels: list[str]) -> np.ndarray:
        v = np.zeros(WL_DIM, dtype=float)
        for i, a in enumerate(labels):
            if i + 1 < len(labels):
                v[_bucket(a, labels[i + 1], WL_BUCKETS)] += 1.0
            if i + 2 < len(labels):
                v[WL_BUCKETS + _bucket(a, labels[i + 2], WL_BUCKETS)] += 1.0
        n = max(1, len(labels))
        return v / n

    @staticmethod
    def _dyn_features(prefix_spans: list, tools: list[dict]) -> np.ndarray:
        labels = [s.node_label() for s in prefix_spans]
        tool_labels = [s.node_label() for s in prefix_spans
                       if getattr(s, "kind", "") == KIND_TOOL]
        consecutive_repeats = sum(
            1 for a, b in zip(tool_labels, tool_labels[1:]) if a == b
        )
        rep_ratio = consecutive_repeats / max(1, len(tool_labels))
        edges = [(a, b) for a, b in zip(labels, labels[1:])]
        cycles = max(0, len(edges) - len(set(edges))) / max(1, len(edges))
        flag_counts = [sum(f in (s.flags or []) for s in prefix_spans)
                       for f in ALL_FLAGS]
        n = max(1, len(prefix_spans))
        depth = len(prefix_spans) / max(1, 12)
        remaining = max(0.0, 1.0 - depth)
        n_tools = len(tools or []) / 10.0
        schema_depth = max([_schema_depth(tools or [])] + [0]) / 6.0
        llm_ratio = sum(1 for s in prefix_spans
                        if getattr(s, "kind", "") == KIND_LLM) / n
        out = [rep_ratio, cycles] + [min(1.0, c / 3.0) for c in flag_counts]
        out += [min(1.0, depth), remaining, min(1.0, n_tools),
                min(1.0, schema_depth), llm_ratio]
        assert len(out) == DYN_DIM
        return np.asarray(out, dtype=float)

    def _prefix_embedding(self, prefix_spans: list) -> np.ndarray:
        acc = np.zeros(self.dim, dtype=float)
        weight_sum = 0.0
        tail = prefix_spans[-self.max_prefix_spans:]
        n = len(tail)
        for i, span in enumerate(tail):
            emb = getattr(span, "embedding", None)
            if emb is None:
                continue
            v = np.asarray(emb, dtype=float).reshape(-1)
            if v.shape[0] != self.dim:
                continue
            w = self.gamma ** (n - 1 - i)
            acc += w * v
            weight_sum += w
        return acc / weight_sum if weight_sum > 0 else acc

    def build(self, prefix_spans: list, request_text: str,
              tools: Optional[list[dict]] = None,
              request_embedding: Optional[np.ndarray] = None) -> np.ndarray:
        prefix_spans = list(prefix_spans or [])
        # Defense-in-depth: strip any injected GER coaching block so enriched
        # and pre-enrichment prompts compile to identical features.
        raw = request_text or ""
        request_text = _ENRICHMENT_BLOCK_RE.sub("", raw).rstrip()
        labels = [s.node_label() for s in prefix_spans]
        wl = self._wl_counts(labels)
        dyn = self._dyn_features(prefix_spans, tools or [])
        if request_embedding is not None and request_text == raw:
            # Reuse the gateway's embedding when featurization sees the exact
            # same text (no GER block strip / trailing-space change).
            req_v = np.asarray(request_embedding, dtype=float).reshape(-1)
        else:
            req_v = np.asarray(self.embedder.embed(request_text or ""),
                               dtype=float).reshape(-1)
        if req_v.shape[0] != self.dim:
            req_v = np.pad(req_v[:self.dim], (0, max(0, self.dim - req_v.shape[0])))
        pref_v = self._prefix_embedding(prefix_spans)
        return np.concatenate([wl, dyn, req_v, pref_v]).astype(np.float64)


class TrajectoryPredictor:
    """Multi-head L2-regularized logistic ATP with temperature + conformal sets."""

    MOMENTUM = 0.9

    def __init__(self, featurizer: Optional[PrefixFeaturizer] = None, *,
                 l2: float = 1e-4, epochs: int = 1000, lr: float = 0.8,
                 alpha: float = 0.1):
        self.featurizer = featurizer or PrefixFeaturizer()
        self.l2 = float(l2)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.alpha = float(alpha)
        d = self.featurizer.out_dim
        self.W = np.zeros((d, N_HEADS), dtype=float)
        self.b = np.zeros(N_HEADS, dtype=float)
        self.temperature = np.ones(N_HEADS, dtype=float)
        self.q_hat: dict[str, float] = {}   # {"small": q, "fail": q, ...}
        self._trained = False

    @property
    def calibrated(self) -> bool:
        return bool(self._trained and "small" in self.q_hat)

    def fit(self, features: np.ndarray, labels: np.ndarray) -> "TrajectoryPredictor":
        """Deterministic full-batch momentum GD; labels (n, 4), NaN = missing."""
        X = np.asarray(features, dtype=float)
        Y = np.asarray(labels, dtype=float)
        if X.ndim != 2 or X.shape[0] == 0:
            return self
        if Y.shape != (X.shape[0], N_HEADS):
            raise ValueError(f"labels must have shape ({X.shape[0]}, {N_HEADS})")
        if X.shape[1] != self.W.shape[0]:
            raise ValueError(
                f"features have width {X.shape[1]}, expected {self.W.shape[0]}"
            )
        mask = ~np.isnan(Y)
        Y0 = np.nan_to_num(Y, nan=0.0)
        self.W = np.zeros((X.shape[1], N_HEADS), dtype=float)
        self.b = np.zeros(N_HEADS, dtype=float)
        vW = np.zeros_like(self.W)
        vb = np.zeros_like(self.b)
        denom = np.maximum(1.0, mask.sum(axis=0).astype(float))
        for _ in range(self.epochs):
            err = (_sigmoid(X @ self.W + self.b) - Y0) * mask
            gW = (X.T @ err) / denom + self.l2 * self.W
            gb = err.sum(axis=0) / denom
            vW = self.MOMENTUM * vW + gW
            vb = self.MOMENTUM * vb + gb
            self.W -= self.lr * vW
            self.b -= self.lr * vb
        self._trained = True
        return self

    def fit_calibration(self, features: np.ndarray, labels: np.ndarray) -> dict:
        """Fit per-head temperature (min NLL) + split-conformal quantiles on cal."""
        X = np.asarray(features, dtype=float)
        Y = np.asarray(labels, dtype=float)
        if not self._trained or X.shape[0] == 0:
            return {"temperature": self.temperature.tolist(), "q_hat": {}}
        z = X @ self.W + self.b
        grid = np.exp(np.linspace(math.log(0.05), math.log(20.0), 61))
        for h, name in enumerate(HEADS):
            mask = ~np.isnan(Y[:, h])
            if mask.sum() < 2 or len(np.unique(Y[mask, h])) < 2:
                self.temperature[h] = 1.0
                continue
            z_h = z[mask, h]
            y = Y[mask, h]
            vals = [binary_nll(z_h, y, t) for t in grid]
            self.temperature[h] = float(grid[int(np.argmin(vals))])
            p = _sigmoid(z_h / self.temperature[h])
            # nonconformity of the TRUE label under a binary score
            nonconf = np.where(y > 0.5, 1.0 - p, p)
            self.q_hat[name] = float(conformal_quantile(nonconf.tolist(), self.alpha))
        return {"temperature": self.temperature.tolist(), "q_hat": dict(self.q_hat)}

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        X = np.asarray(features, dtype=float)
        if not self._trained:
            # Fail closed: untrained model never expresses confidence.
            return np.zeros((X.shape[0] if X.ndim == 2 else 1, N_HEADS), dtype=float)
        if X.ndim == 1:
            X = X[None, :]
        z = X @ self.W + self.b
        return _sigmoid(z / self.temperature)

    def predict(self, prefix_spans: list, request_text: str,
                tools: Optional[list[dict]] = None,
                request_embedding: Optional[np.ndarray] = None) -> TrajectoryPrediction:
        x = self.featurizer.build(prefix_spans, request_text, tools,
                                  request_embedding=request_embedding)
        p = self.predict_proba(x[None, :])[0]
        p_fail, p_red, p_small, p_coach = (float(v) for v in p)
        if self.calibrated:
            small_bits = conformal_prediction_set(p_small, self.q_hat["small"])
            cset_small = tuple("small" if b == 1 else "large" for b in small_bits)
            # empty or ambiguous -> abstain to large (fail-closed)
            if len(cset_small) != 1:
                cset_small = ("small", "large")
            fail_bits = conformal_prediction_set(
                p_fail, self.q_hat.get("fail", 1.0)
            )
        else:
            p_fail = p_red = p_small = p_coach = 0.0
            cset_small = ("large",)
            fail_bits = (0, 1)
        return TrajectoryPrediction(
            p_fail=p_fail, p_red=p_red, p_small=p_small, p_coach=p_coach,
            risk_score=p_fail, conformal_set_small=cset_small,
            conformal_set_fail=fail_bits, calibrated=self.calibrated,
            temperature=float(np.mean(self.temperature)),
        )

    def calibration_error(self, features: np.ndarray, labels: np.ndarray,
                          head: str = "small", bins: int = 10) -> float:
        """10-bin ECE for one head on a group-disjoint test split."""
        h = HEADS.index(head)
        Y = np.asarray(labels, dtype=float)
        mask = ~np.isnan(Y[:, h])
        if not np.any(mask):
            return 0.0
        p = self.predict_proba(np.asarray(features, dtype=float))[mask, h]
        y = Y[mask, h]
        return expected_calibration_error(p, y, bins)

    def to_dict(self) -> dict:
        return {
            "trained": self._trained,
            "calibrated": self.calibrated,
            "embedder_dim": int(self.featurizer.dim),
            "featurizer_dim": int(self.featurizer.out_dim),
            "featurizer_gamma": self.featurizer.gamma,
            "featurizer_max_steps": self.featurizer.max_steps,
            "temperature": self.temperature.tolist(),
            "q_hat": dict(self.q_hat),
            "alpha": self.alpha,
            "l2": self.l2,
            "epochs": self.epochs,
            "lr": self.lr,
            "W": self.W.tolist(),
            "b": self.b.tolist(),
        }

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2, sort_keys=True)

    @classmethod
    def load(cls, path: str, embedder=None) -> "TrajectoryPredictor":
        """Load a saved predictor; its featurizer width is part of the artifact.

        A caller-provided embedder is reused only when its dimension matches the
        trained model. Otherwise the deterministic hashing embedder of the saved
        dimension is reconstructed so the feature vector shape can never drift.
        """
        with open(path, "r", encoding="utf-8") as fh:
            d = json.load(fh)
        saved_embedder_dim = d.get("embedder_dim")
        if saved_embedder_dim is None and "featurizer_dim" in d:
            saved_embedder_dim = (int(d["featurizer_dim"]) - WL_DIM - DYN_DIM) // 2
        if not saved_embedder_dim or int(saved_embedder_dim) <= 0:
            raise ValueError("ATP artifact missing embedder_dim")
        saved_embedder_dim = int(saved_embedder_dim)
        if embedder is not None and int(getattr(embedder, "dim", -1)) == saved_embedder_dim:
            emb = embedder
        else:
            emb = HashingEmbedder(dim=saved_embedder_dim)
        feat = PrefixFeaturizer(
            emb, dim=saved_embedder_dim,
            gamma=d.get("featurizer_gamma", 0.7),
            max_steps=d.get("featurizer_max_steps", 12),
        )
        obj = cls(feat, l2=d.get("l2", 1e-4), epochs=d.get("epochs", 1000),
                  lr=d.get("lr", 0.8), alpha=d.get("alpha", 0.1))
        W = np.asarray(d["W"], dtype=float)
        b = np.asarray(d["b"], dtype=float)
        temp = np.asarray(d["temperature"], dtype=float)
        if W.shape != (feat.out_dim, N_HEADS):
            raise ValueError(
                f"ATP weight shape {W.shape} != expected {(feat.out_dim, N_HEADS)}"
            )
        if b.shape != (N_HEADS,) or temp.shape != (N_HEADS,):
            raise ValueError("ATP bias/temperature shape mismatch")
        obj.W, obj.b, obj.temperature = W, b, temp
        obj.q_hat = dict(d.get("q_hat", {}))
        obj._trained = bool(d.get("trained", False))
        return obj


def leakage_audit(predict, prefix_spans: list, request_text: str, tools: list,
                  future_spans: Optional[list] = None) -> dict:
    """Audit the three forbidden M3 signals in a prediction callable.

    (a) **Temporal:** ``predict(prefix, request, tools)`` has no parameter for
        future spans (so they are structurally impossible to read). If a caller
        supplies ``future_spans``, they are passed only to a ``future_spans=``
        kwarg and must be ignored; mutating their flags/outputs cannot change
        the prediction. (Appending a future span to ``prefix`` would make it a
        legitimate causal prefix for a *later* step, so that is NOT the audit.)
    (b) **Task identity:** ``trace_id`` / ``task_id`` on prefix spans are ignored.
    (c) **Enrichment:** an ``[AEGIS_EXPERIENCE]`` coaching block in the prompt is
        stripped before featurization.
    """
    import copy
    import inspect

    base = predict(prefix_spans, request_text, tools)
    prefix = [copy.deepcopy(s) for s in prefix_spans]

    sig = inspect.signature(predict)
    accepts_future = "future_spans" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if future_spans:
        poisoned = [copy.deepcopy(s) for s in future_spans]
        for s in poisoned:
            s.flags = list(ALL_FLAGS)
            s.output = "FUTURE-LEAK-SENTINEL"
            s.model = "FUTURE-LEAK-MODEL"
        p_future = (predict(prefix, request_text, tools, future_spans=poisoned)
                    if accepts_future else base)
    else:
        p_future = base

    with_id = copy.deepcopy(prefix)
    for s in with_id:
        s.trace_id = "tr_LEAK_SENTINEL"
        s.request_params = dict(s.request_params or {}, task_id="LEAK_TASK_SENTINEL")
    p_id = predict(with_id, request_text, tools)

    p_enriched = predict(
        prefix, request_text + "\n[AEGIS_EXPERIENCE] motif=tool:calc a+=tool:calc", tools
    )

    def _same(a, b) -> bool:
        return (a.p_fail, a.p_red, a.p_small, a.p_coach,
                a.conformal_set_small) == (b.p_fail, b.p_red, b.p_small, b.p_coach,
                                          b.conformal_set_small)

    checks = {
        "future_span_invariant": _same(base, p_future),
        "task_id_invariant": _same(base, p_id),
        "enrichment_invariant": _same(base, p_enriched),
    }
    checks["ok"] = all(checks.values())
    return checks


# ---------------------------------------------------------------------------
# Offline M3 ATP fit/audit pipeline
# ---------------------------------------------------------------------------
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
            text = span_request_text(span)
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
    split = grouped_split_map(groups, seed=seed)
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
    sets = []
    for p in p_test:
        s = conformal_prediction_set(float(p), q)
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
        text = span_request_text(spans[idx])
        tools = (spans[idx].request_params or {}).get("tools") or []
        prepared.append((prefix, text, tools))
    for prefix, text, tools in prepared:
        t0 = time.perf_counter()
        predictor.predict(prefix, text, tools)
        lat.append((time.perf_counter() - t0) * 1000.0)

    sample_meta = ds["meta"][sidx["test"][0]]
    sample_spans = spans_cache[sample_meta["trace_id"]][:sample_meta["step_idx"]]
    sample_text = span_request_text(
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
