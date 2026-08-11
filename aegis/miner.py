"""M3 — TraceGraph Miner (offline, the novel core / RQ1).

Turns the *observed* structure of past agent trajectories into runtime policies
**without any LLM call** (DESIGN.md §7 M3, §2 RQ1). It reads only store data
(spans/edges/flags) — never ``trace.meta`` ground-truth labels, which are held
out so the pipeline is graded honestly rather than grading its own homework.

Two arms are provided so RQ1 ("does a learned graph representation beat a
trivial interpretable baseline?") can be answered honestly either way:

* ``mine_policies`` — the interpretable primary method: exact fingerprint
  frequency (cache-eligible), consecutive-identical tool subpaths
  (prune-recommend), and flag co-occurrence (risk-flag). Every output is a
  human-readable :class:`~aegis.policy.Policy`.
* ``node2vec_ablation`` — the learned arm: Node2Vec + clustering *iff*
  ``networkx``/``node2vec`` import, else a numpy structural-embedding fallback,
  reported with cluster-validity metrics. It runs with neither installed.

``compare_methods`` puts the two side by side (policy counts + overlap).
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from .policy import Policy, save_policies
from .schema import (
    ACTION_CACHE_ELIGIBLE,
    ACTION_PRUNE_RECOMMEND,
    ACTION_RISK_FLAG,
    ALL_FLAGS,
    KIND_TOOL,
    Span,
    new_id,
)

_RISK_RATE = 0.5  # a node is "risky" if >= this fraction of its spans carry a flag

# ---------------------------------------------------------------------------
# store traversal helpers
# ---------------------------------------------------------------------------

def _ordered_spans(store, trace_id: str) -> list[Span]:
    """Spans of a trace in true execution order.

    Reconstructed from the edge chain (insertion-ordered, unambiguous) so it is
    robust to equal timestamps; falls back to ts order if a trace has no edges.
    """
    spans = {s.span_id: s for s in store.spans_for(trace_id)}
    edges = store.edges_for(trace_id)
    if not edges:
        return list(spans.values())
    order = [edges[0].from_span] + [e.to_span for e in edges]
    ordered = [spans[sid] for sid in order if sid in spans]
    # include any span not on the chain (defensive) to never drop data
    seen = {s.span_id for s in ordered}
    ordered.extend(s for sid, s in spans.items() if sid not in seen)
    return ordered


def _iter_traces_spans(store):
    for tid in store.all_trace_ids():
        yield tid, _ordered_spans(store, tid)


def _consecutive_tool_subpaths(spans: list[Span]) -> list[tuple[str, str]]:
    """Consecutive identical tool node-labels within one trace (prune targets)."""
    out: list[tuple[str, str]] = []
    for a, b in zip(spans, spans[1:]):
        if a.kind == KIND_TOOL and b.kind == KIND_TOOL:
            la, lb = a.node_label(), b.node_label()
            if la == lb:
                out.append((la, lb))
    return out


# ---------------------------------------------------------------------------
# graph builder
# ---------------------------------------------------------------------------

def build_graph(store) -> dict:
    """Aggregate trajectory graph across all traces.

    Nodes are ``span.node_label()`` with occurrence counts; edges are directed
    label->label transitions with counts. This is the shared substrate both
    mining arms operate on.
    """
    nodes: Counter = Counter()
    edges: Counter = Counter()
    n_traces = 0
    for tid, spans in _iter_traces_spans(store):
        n_traces += 1
        by_id = {s.span_id: s for s in spans}
        for s in spans:
            nodes[s.node_label()] += 1
        for e in store.edges_for(tid):
            a, b = by_id.get(e.from_span), by_id.get(e.to_span)
            if a is not None and b is not None:
                edges[(a.node_label(), b.node_label())] += 1
    return {
        "n_traces": n_traces,
        "nodes": dict(nodes),
        "edges": {f"{a}->{b}": c for (a, b), c in edges.items()},
    }


# ---------------------------------------------------------------------------
# interpretable policy mining (primary method)
# ---------------------------------------------------------------------------

def mine_policies(store, min_support: int = 3) -> list[Policy]:
    """Interpretable graph mining -> cache/prune/risk policies (RQ1 baseline)."""
    policies: list[Policy] = []

    # --- cache-eligible: request fingerprints seen >= min_support ---
    fp_counts: Counter = Counter()
    fp_cost: dict[str, float] = defaultdict(float)
    for s in store.iter_llm_spans():
        if not s.request_fingerprint:
            continue
        fp_counts[s.request_fingerprint] += 1
        fp_cost[s.request_fingerprint] += float(s.cost or 0.0)
    for fp, count in fp_counts.items():
        if count < min_support:
            continue
        avg_cost = fp_cost[fp] / count
        policies.append(Policy(
            policy_id=new_id("pol_cache_"),
            scope=f"fingerprint:{fp[:8]}",
            condition={"request_fingerprint": fp},
            action=ACTION_CACHE_ELIGIBLE,
            expected_effect={
                "seen": count,
                # all but the first occurrence become a 0-token cache hit
                "est_cost_saved": round(avg_cost * (count - 1), 6),
            },
            confidence=round(count / (count + 1.0), 4),
        ))

    # --- prune-recommend: consecutive identical tool subpaths >= min_support ---
    subpath_counts: Counter = Counter()
    for _tid, spans in _iter_traces_spans(store):
        for sp in _consecutive_tool_subpaths(spans):
            subpath_counts[sp] += 1
    for (la, lb), count in subpath_counts.items():
        if count < min_support:
            continue
        policies.append(Policy(
            policy_id=new_id("pol_prune_"),
            scope=f"subpath:{la}->{lb}",
            condition={"tool_subpath": [la, lb]},
            action=ACTION_PRUNE_RECOMMEND,
            expected_effect={"seen": count, "note": "redundant consecutive tool call"},
            confidence=round(count / (count + 1.0), 4),
        ))

    # --- risk-flag: node labels whose spans carry reliability flags often ---
    total_by_label: Counter = Counter()
    flagged_by_label: Counter = Counter()
    flagkinds_by_label: dict[str, Counter] = defaultdict(Counter)
    for _tid, spans in _iter_traces_spans(store):
        for s in spans:
            label = s.node_label()
            total_by_label[label] += 1
            if s.flags:
                flagged_by_label[label] += 1
                for f in s.flags:
                    flagkinds_by_label[label][f] += 1
    for label, total in total_by_label.items():
        flagged = flagged_by_label[label]
        if total < min_support or flagged == 0:
            continue
        rate = flagged / total
        if rate < _RISK_RATE:
            continue
        policies.append(Policy(
            policy_id=new_id("pol_risk_"),
            scope=f"node:{label}",
            condition={"node_label": label},
            action=ACTION_RISK_FLAG,
            expected_effect={
                "seen": total,
                "flagged": flagged,
                "flag_rate": round(rate, 4),
                "flags": {k: v for k, v in flagkinds_by_label[label].items()},
            },
            confidence=round(rate, 4),
        ))

    return policies


def run(store, config) -> list[Policy]:
    """Mine policies and persist them to ``config.policy_path`` (M3 entrypoint)."""
    policies = mine_policies(store)
    save_policies(config.policy_path, policies)
    return policies


# ---------------------------------------------------------------------------
# failure report
# ---------------------------------------------------------------------------

def failure_report(store) -> dict:
    """Reliability summary: per-flag counts, risky node labels, redundant subpaths."""
    flag_counts: Counter = Counter({f: 0 for f in ALL_FLAGS})
    risky: Counter = Counter()
    redundant: Counter = Counter()
    for _tid, spans in _iter_traces_spans(store):
        for s in spans:
            for f in s.flags or []:
                flag_counts[f] += 1
                risky[s.node_label()] += 1
        for (la, lb) in _consecutive_tool_subpaths(spans):
            redundant[f"{la}->{lb}"] += 1
    return {
        "flag_counts": dict(flag_counts),
        "risky_subpaths": [
            {"node": node, "flagged": n}
            for node, n in risky.most_common()
        ],
        "redundant_subpaths": dict(redundant),
    }


# ---------------------------------------------------------------------------
# numpy primitives for the learned ablation (no sklearn/scipy)
# ---------------------------------------------------------------------------

def _kmeans(X: np.ndarray, k: int, seed: int, iters: int = 50):
    """Minimal deterministic Lloyd's k-means (numpy only)."""
    n = X.shape[0]
    if n == 0:
        return np.zeros(0, dtype=int)
    k = max(1, min(k, n))
    rng = np.random.default_rng(seed)
    centers = X[rng.choice(n, size=k, replace=False)].astype(float).copy()
    labels = np.zeros(n, dtype=int)
    for it in range(iters):
        d = np.linalg.norm(X[:, None, :] - centers[None, :, :], axis=2)
        new = np.argmin(d, axis=1)
        if it > 0 and np.array_equal(new, labels):
            labels = new
            break
        labels = new
        for c in range(k):
            m = labels == c
            centers[c] = X[m].mean(axis=0) if m.any() else X[rng.integers(n)]
    return labels


def _silhouette(X: np.ndarray, labels: np.ndarray) -> float:
    """Mean silhouette coefficient (numpy). 0.0 if a single cluster/degenerate."""
    n = X.shape[0]
    uniq = np.unique(labels)
    if n < 2 or uniq.size < 2:
        return 0.0
    D = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)
    s = np.zeros(n)
    for i in range(n):
        same = labels == labels[i]
        same[i] = False
        a = D[i, same].mean() if same.any() else 0.0
        b = np.inf
        for c in uniq:
            if c == labels[i]:
                continue
            mask = labels == c
            if mask.any():
                b = min(b, D[i, mask].mean())
        s[i] = 0.0 if max(a, b) == 0 else (b - a) / max(a, b)
    return float(s.mean())


def _adjusted_rand_index(a: np.ndarray, b: np.ndarray) -> float:
    """Adjusted Rand Index between two labelings (numpy contingency form)."""
    n = a.shape[0]
    if n < 2:
        return 1.0
    ca = {v: i for i, v in enumerate(np.unique(a))}
    cb = {v: i for i, v in enumerate(np.unique(b))}
    cont = np.zeros((len(ca), len(cb)), dtype=float)
    for x, y in zip(a, b):
        cont[ca[x], cb[y]] += 1

    def comb2(x):
        return x * (x - 1.0) / 2.0

    sum_ij = comb2(cont).sum()
    sum_a = comb2(cont.sum(axis=1)).sum()
    sum_b = comb2(cont.sum(axis=0)).sum()
    total = comb2(np.array([float(n)]))[0]
    expected = sum_a * sum_b / total if total else 0.0
    max_index = 0.5 * (sum_a + sum_b)
    denom = max_index - expected
    if denom == 0:
        return 1.0
    return float((sum_ij - expected) / denom)


# ---------------------------------------------------------------------------
# learned ablation
# ---------------------------------------------------------------------------

def _trace_ids_ordered(store) -> list[str]:
    return list(store.all_trace_ids())


def _structural_features(store, trace_ids: list[str]):
    """Per-trace node-bigram count vectors over a shared vocabulary (fallback)."""
    vocab: dict[tuple[str, str], int] = {}
    per_trace: list[Counter] = []
    for tid in trace_ids:
        spans = _ordered_spans(store, tid)
        c: Counter = Counter()
        for x, y in zip(spans, spans[1:]):
            key = (x.node_label(), y.node_label())
            c[key] += 1
            vocab.setdefault(key, len(vocab))
        per_trace.append(c)
    dim = max(1, len(vocab))
    X = np.zeros((len(trace_ids), dim), dtype=float)
    for i, c in enumerate(per_trace):
        for key, v in c.items():
            X[i, vocab[key]] = v
    return X


def _node2vec_trace_features(store, trace_ids: list[str], dim: int, seed: int):
    """Node2Vec node embeddings averaged per trace (only when the deps exist)."""
    import networkx as nx  # type: ignore
    from node2vec import Node2Vec  # type: ignore

    graph = build_graph(store)
    g = nx.DiGraph()
    for label, cnt in graph["nodes"].items():
        g.add_node(label)
    for edge, cnt in graph["edges"].items():
        a, b = edge.split("->", 1)
        g.add_edge(a, b, weight=cnt)
    if g.number_of_nodes() == 0:
        return np.zeros((len(trace_ids), dim), dtype=float)
    n2v = Node2Vec(g, dimensions=dim, walk_length=8, num_walks=20,
                   workers=1, seed=seed, quiet=True)
    model = n2v.fit(window=5, min_count=1, seed=seed, workers=1)
    node_vec = {node: np.asarray(model.wv[node], dtype=float) for node in g.nodes()}
    X = np.zeros((len(trace_ids), dim), dtype=float)
    for i, tid in enumerate(trace_ids):
        spans = _ordered_spans(store, tid)
        vecs = [node_vec[s.node_label()] for s in spans if s.node_label() in node_vec]
        if vecs:
            X[i] = np.mean(vecs, axis=0)
    return X


def node2vec_ablation(
    store,
    dim: int = 32,
    k_clusters: int | None = None,
    seed: int = 42,
    n_seeds: int = 10,
    k_min: int = 2,
    k_max: int = 6,
) -> dict:
    """Learned arm: cluster per-trace embeddings + report cluster validity.

    Uses Node2Vec if ``networkx``+``node2vec`` import; otherwise a numpy
    structural (node-bigram) embedding. Either way it clusters *traces* so the
    output is comparable. K is chosen by maximising the silhouette over
    ``[k_min, k_max]`` (data-driven, not hardcoded) unless ``k_clusters`` is
    given explicitly. Stability is the mean pairwise Adjusted Rand Index across
    ``n_seeds`` (>= 10) independently seeded k-means restarts, which is far less
    noisy than the old 2-seed estimate. Runs with neither optional dependency.
    """
    trace_ids = _trace_ids_ordered(store)
    method = "node2vec"
    try:
        X = _node2vec_trace_features(store, trace_ids, dim, seed)
    except Exception:
        method = "fallback_ngram"
        X = _structural_features(store, trace_ids)

    n = X.shape[0]

    # --- choose K: explicit override, else silhouette over a small range ---
    if k_clusters is not None:
        best_k = max(1, min(k_clusters, n))
    elif n < 3:
        best_k = max(1, n)
    else:
        best_k, best_sil = 2, -2.0
        hi = min(k_max, n - 1)
        for k in range(max(2, k_min), hi + 1):
            sil = _silhouette(X, _kmeans(X, k, seed))
            if sil > best_sil:
                best_sil, best_k = sil, k

    labels = _kmeans(X, best_k, seed)

    # --- stability: mean pairwise ARI across >= 10 seeded restarts ---
    n_seeds = max(10, int(n_seeds))
    seed_labels = [_kmeans(X, best_k, seed + i) for i in range(n_seeds)]
    aris = [
        _adjusted_rand_index(seed_labels[i], seed_labels[j])
        for i in range(n_seeds)
        for j in range(i + 1, n_seeds)
    ]
    stability = float(np.mean(aris)) if aris else 1.0

    return {
        "method": method,
        "n_items": int(n),
        "n_clusters": int(np.unique(labels).size) if n else 0,
        "k_selected": int(best_k),
        "n_stability_seeds": int(n_seeds),
        "dim": int(X.shape[1]) if n else 0,
        "assignments": {tid: int(lbl) for tid, lbl in zip(trace_ids, labels)},
        "silhouette": _silhouette(X, labels),
        "stability_ari": stability,
    }


# ---------------------------------------------------------------------------
# honest RQ1 comparison
# ---------------------------------------------------------------------------

def _interpretable_signal_sets(store, min_support: int):
    """Fingerprints (cache) and subpaths (prune) the interpretable arm surfaces."""
    fp_counts: Counter = Counter()
    for s in store.iter_llm_spans():
        if s.request_fingerprint:
            fp_counts[s.request_fingerprint] += 1
    cache = {fp for fp, c in fp_counts.items() if c >= min_support}

    sub_counts: Counter = Counter()
    for _tid, spans in _iter_traces_spans(store):
        for sp in _consecutive_tool_subpaths(spans):
            sub_counts[sp] += 1
    prune = {sp for sp, c in sub_counts.items() if c >= min_support}
    return cache, prune


def _ablation_signal_sets(store, assignments: dict, min_support: int):
    """Signals the *clustering* surfaces: fingerprints/subpaths concentrated in
    a single cluster (majority-cluster purity >= 0.5) with enough support.

    This lets us ask, honestly, whether the learned grouping recovers the same
    cacheable/prunable structure the interpretable rule finds directly.
    """
    # fingerprint -> Counter(cluster -> occurrences)
    fp_clusters: dict[str, Counter] = defaultdict(Counter)
    for s in store.iter_llm_spans():
        if s.request_fingerprint and s.trace_id in assignments:
            fp_clusters[s.request_fingerprint][assignments[s.trace_id]] += 1
    cache = set()
    for fp, cc in fp_clusters.items():
        total = sum(cc.values())
        if total >= min_support and max(cc.values()) / total >= 0.5:
            cache.add(fp)

    sub_clusters: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for tid, spans in _iter_traces_spans(store):
        cl = assignments.get(tid)
        if cl is None:
            continue
        for sp in _consecutive_tool_subpaths(spans):
            sub_clusters[sp][cl] += 1
    prune = set()
    for sp, cc in sub_clusters.items():
        total = sum(cc.values())
        if total >= min_support and max(cc.values()) / total >= 0.5:
            prune.add(sp)
    return cache, prune


def _jaccard(a: set, b: set) -> float:
    # Both empty => no signals surfaced by either arm; that is *no* evidence of
    # agreement, so report 0.0 (a vacuous 1.0 would falsely read as perfect
    # RQ1 overlap on an empty store).
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def compare_methods(store, config, min_support: int = 3) -> dict:
    """Descriptive RQ1 *proxy*: policy-set agreement + cluster stability.

    Reports how many cache/prune signals each arm surfaces, their Jaccard
    overlap (policy-set agreement between the interpretable and learned arms),
    and the learned arm's silhouette + multi-seed cluster stability. This is a
    PROXY that characterises whether the learned grouping recovers the same
    cacheable/prunable structure as the interpretable baseline; set-overlap is
    NOT a significance test. The decisive RQ1 evidence is the separate,
    stronger downstream paired-utility test (paired bootstrap on per-request
    cost/latency, see stats.paired_bootstrap + DESIGN.md §2, §11.6). High
    overlap with the learned arm no better than the interpretable baseline is a
    *valid* RQ1 result and is reported as such.
    """
    policies = mine_policies(store, min_support=min_support)
    by_action: Counter = Counter(p.action for p in policies)

    ablation = node2vec_ablation(
        store, dim=getattr(config, "embedding_dim", 32),
        seed=getattr(config, "seed", 42),  # K auto-selected by silhouette
    )

    i_cache, i_prune = _interpretable_signal_sets(store, min_support)
    a_cache, a_prune = _ablation_signal_sets(store, ablation["assignments"], min_support)

    return {
        "min_support": min_support,
        "interpretable": {
            "cache": by_action.get(ACTION_CACHE_ELIGIBLE, 0),
            "prune": by_action.get(ACTION_PRUNE_RECOMMEND, 0),
            "risk": by_action.get(ACTION_RISK_FLAG, 0),
            "total": len(policies),
        },
        "ablation": {
            "method": ablation["method"],
            "n_clusters": ablation["n_clusters"],
            "silhouette": ablation["silhouette"],
            "stability_ari": ablation["stability_ari"],
            "cache": len(a_cache),
            "prune": len(a_prune),
        },
        "overlap": {
            "cache_jaccard": _jaccard(i_cache, a_cache),
            "prune_jaccard": _jaccard(i_prune, a_prune),
        },
    }
