"""M4 evaluation planes — free deterministic replay (plane A) and bounded quality/false-hit (plane B)."""
from __future__ import annotations

import time
from typing import Any, Optional

import numpy as np

from .cache import HeuristicVerifier
from .embeddings import get_embedder
from .providers import ChatRequest, canonical_answer, content_to_text, get_provider
from .schema import (
    FLAG_HALLUCINATED_TOOL,
    FLAG_LOOP,
    FLAG_NO_TERMINATE,
    FLAG_SCHEMA_VIOLATION,
    KIND_TOOL,
    OUTCOME_FAIL,
)

# Control-plane overhead is MEASURED, not assumed (DESIGN.md §6.1): replay uses
# each span's recorded ``Decision.cognitive_latency_ms`` from the gateway run.
# Legacy/hand-built spans without a decision fall back to the median measured
# overhead in the same store, or (when no decision exists at all) a locally
# timed embed of that span's text. There is deliberately no fixed constant.


def _span_text(span) -> str:
    """Best-effort text for embedding a recorded request.

    Prefer the stored request messages; fall back to a stringified input so the
    replay never crashes on an oddly-shaped span.
    """
    inp = span.input
    if isinstance(inp, dict):
        msgs = inp.get("messages")
        if isinstance(msgs, list):
            parts = []
            for m in msgs:
                if isinstance(m, dict) and m.get("content"):
                    parts.append(f"{m.get('role', '')}: {m.get('content')}")
            if parts:
                return "\n".join(parts)
        return str(inp)
    return "" if inp is None else str(inp)


def replay_decision_layer(baseline_store, config) -> dict:
    """Replay a safe exact + semantic cache over recorded LLM spans, in ts order.

    For each request: an exact_key already seen is an exact hit; otherwise a
    prior request within `config.similarity_threshold` cosine is a semantic hit.
    Hits serve at 0 cost; overhead latency is the span's MEASURED gateway
    ``Decision.cognitive_latency_ms`` (see module note). Misses fall through to
    the recorded cost/latency plus that overhead and seed both caches.
    Per-request cost arrays are returned so downstream stats can run a PAIRED
    bootstrap.
    """
    from .cache import HeuristicVerifier  # verifier-gate semantic hits (honest, matches the gateway)

    embedder = get_embedder(config)
    threshold = float(getattr(config, "similarity_threshold", 0.83))
    verifier = HeuristicVerifier()

    # Measured overheads recorded by the gateway for these exact spans.
    measured_overhead: dict[str, float] = {}
    try:
        decisions = baseline_store.all_decisions()
    except Exception:
        decisions = []
    for dec in decisions or []:
        cog = float(getattr(dec, "cognitive_latency_ms", 0.0) or 0.0)
        if cog > 0:
            measured_overhead[str(dec.span_id)] = cog
    measured_values = sorted(measured_overhead.values())
    median_measured = (
        float(np.median(measured_values)) if measured_values else None
    )
    overhead_source_counts = {"measured_decision": 0, "fallback_median": 0,
                              "fallback_timed_embed": 0}
    per_overhead: list[float] = []

    def _overhead_for(span) -> float:
        cog = measured_overhead.get(str(span.span_id))
        if cog is not None:
            overhead_source_counts["measured_decision"] += 1
            per_overhead.append(cog)
            return cog
        if median_measured is not None:
            overhead_source_counts["fallback_median"] += 1
            per_overhead.append(median_measured)
            return median_measured
        t = time.perf_counter()
        embedder.embed(_span_text(span))
        timed = (time.perf_counter() - t) * 1000.0
        overhead_source_counts["fallback_timed_embed"] += 1
        per_overhead.append(timed)
        return timed

    exact_seen: set[str] = set()
    sem_ids: list[str] = []
    sem_texts: list[str] = []            # request text per stored row (for the verifier)
    sem_mat: np.ndarray | None = None    # rows are L2-normalized embeddings

    per_request_trace_id: list[str] = []
    per_base_cost: list[float] = []
    per_aegis_cost: list[float] = []
    per_base_lat: list[float] = []
    per_aegis_lat: list[float] = []
    base_lat = 0.0
    aegis_lat = 0.0
    exact_hits = 0
    sem_hits = 0
    n = 0

    def _vec(span) -> np.ndarray:
        if span.embedding is not None:
            v = np.asarray(span.embedding, dtype=np.float32).reshape(-1)
        else:
            v = np.asarray(embedder.embed(_span_text(span)), dtype=np.float32).reshape(-1)
        nrm = float(np.linalg.norm(v))
        return v / nrm if nrm else v

    for span in baseline_store.iter_llm_spans():
        n += 1
        per_request_trace_id.append(span.trace_id)
        base_cost = float(span.cost or 0.0)
        base_latency = float(span.latency_ms or 0.0)
        per_base_cost.append(base_cost)
        per_base_lat.append(base_latency)
        base_lat += base_latency

        overhead = _overhead_for(span)
        ekey = span.exact_key
        if ekey is not None and ekey in exact_seen:
            exact_hits += 1
            per_aegis_cost.append(0.0)
            per_aegis_lat.append(overhead)
            aegis_lat += overhead
            continue

        v = _vec(span)
        cur_text = _span_text(span)
        is_sem_hit = False
        if sem_mat is not None and sem_mat.shape[1] == v.shape[0]:
            sims = sem_mat @ v
            best = int(np.argmax(sims))
            # Only a hit if it clears the threshold AND passes the minimal-pair
            # verifier -- identical gate to the runtime gateway. Without this the
            # replay over-matches templated prompts and inflates savings (C1).
            if float(sims[best]) >= threshold and verifier.verify(cur_text, sem_texts[best]):
                is_sem_hit = True

        if is_sem_hit:
            sem_hits += 1
            per_aegis_cost.append(0.0)
            per_aegis_lat.append(overhead)
            aegis_lat += overhead
        else:
            # A MISS pays the measured control-plane overhead ON TOP OF full
            # generation latency -- so AEGIS can be a net latency regression
            # at low hit-rates.
            per_aegis_cost.append(base_cost)
            per_aegis_lat.append(base_latency + overhead)
            aegis_lat += base_latency + overhead

        # A miss (or first sight) seeds both caches for later requests.
        if ekey is not None:
            exact_seen.add(ekey)
        row = v[None, :]
        sem_mat = row if sem_mat is None or sem_mat.shape[1] != v.shape[0] else np.vstack([sem_mat, row])
        sem_ids.append(span.span_id)
        sem_texts.append(cur_text)

    baseline_cost = float(sum(per_base_cost))
    aegis_cost = float(sum(per_aegis_cost))
    cost_saved = baseline_cost - aegis_cost
    cost_saved_pct = (100.0 * cost_saved / baseline_cost) if baseline_cost > 0 else 0.0
    hit_rate = ((exact_hits + sem_hits) / n) if n else 0.0
    mean_base_lat = float(np.mean(per_base_lat)) if per_base_lat else 0.0
    mean_overhead = float(np.mean(per_overhead)) if per_overhead else 0.0
    # AEGIS is a net latency win only above this hit-rate (mean measured
    # overhead / avg gen latency).
    break_even_hit_rate = (mean_overhead / mean_base_lat) if mean_base_lat > 0 else 0.0
    return {
        "n": n,
        "exact_hit_rate": (exact_hits / n) if n else 0.0,
        "semantic_hit_rate": (sem_hits / n) if n else 0.0,
        "baseline_cost": baseline_cost,
        "aegis_cost": aegis_cost,
        "cost_saved": cost_saved,
        "cost_saved_pct": cost_saved_pct,
        "latency_p50_baseline_ms": float(np.percentile(per_base_lat, 50)) if per_base_lat else 0.0,
        "latency_p95_baseline_ms": float(np.percentile(per_base_lat, 95)) if per_base_lat else 0.0,
        "latency_p50_aegis_ms": float(np.percentile(per_aegis_lat, 50)) if per_aegis_lat else 0.0,
        "latency_p95_aegis_ms": float(np.percentile(per_aegis_lat, 95)) if per_aegis_lat else 0.0,
        "break_even_hit_rate": break_even_hit_rate,
        "is_latency_win": hit_rate > break_even_hit_rate,
        "overhead_mean_ms": mean_overhead,
        "overhead_p50_ms": float(np.percentile(per_overhead, 50)) if per_overhead else 0.0,
        "overhead_p95_ms": float(np.percentile(per_overhead, 95)) if per_overhead else 0.0,
        "overhead_source_counts": overhead_source_counts,
        "per_request_overhead_ms": per_overhead,
        "per_request_baseline_latency": per_base_lat,
        "per_request_aegis_latency": per_aegis_lat,
        "baseline_latency_total": base_lat,
        "aegis_latency_total": aegis_lat,
        "per_request_trace_id": per_request_trace_id,
        "per_request_baseline_cost": per_base_cost,
        "per_request_aegis_cost": per_aegis_cost,
    }


def safety_invariants(store) -> dict:
    """Count safety-invariant violations across all recorded traces.

    Invariants (DESIGN.md §7 M4 Plane A): no illegal (hallucinated) tool, no
    schema violation, the run terminates, no loop. `pass_rate` is the fraction of
    traces that violate none of these AND did not end in OUTCOME_FAIL.
    """
    traces = store.all_traces()
    n = len(traces)
    illegal_tool = schema_violation = no_terminate = loop = 0
    clean = 0
    for t in traces:
        spans = store.spans_for(t.trace_id)
        flags = {f for s in spans for f in (s.flags or [])}
        t_illegal = any(
            (s.kind == KIND_TOOL and FLAG_HALLUCINATED_TOOL in (s.flags or [])) for s in spans
        )
        t_schema = FLAG_SCHEMA_VIOLATION in flags
        t_noterm = (FLAG_NO_TERMINATE in flags) or (t.outcome == OUTCOME_FAIL)
        t_loop = FLAG_LOOP in flags
        illegal_tool += int(t_illegal)
        schema_violation += int(t_schema)
        no_terminate += int(t_noterm)
        loop += int(t_loop)
        if not (t_illegal or t_schema or t_noterm or t_loop):
            clean += 1
    return {
        "n_traces": n,
        "illegal_tool": illegal_tool,
        "schema_violation": schema_violation,
        "non_terminate": no_terminate,
        "loop": loop,
        "pass_rate": (clean / n) if n else 1.0,
    }


def _label_sequence(store, trace_id: str) -> list[str]:
    """Normalized node-label trajectory (typed labels, ts order) for a trace."""
    return [s.node_label() for s in store.spans_for(trace_id)]


def _norm_levenshtein(a: list[Any], b: list[Any]) -> float:
    """Normalized Levenshtein distance in [0, 1] over two label sequences.

    0.0 == identical sequences; 1.0 == fully different. This is the defined
    trajectory diff (NOT byte equality) that tolerates non-reproducible
    provider outputs while still catching structural regressions.
    """
    la, lb = len(a), len(b)
    if la == 0 and lb == 0:
        return 0.0
    if la == 0 or lb == 0:
        return 1.0
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[lb] / max(la, lb)


def harness_regression(store_a, store_b, tolerance: float = 0.0) -> dict:
    """Compare normalized trajectory sequences between two runs of one workload.

    Traces are aligned BY ORDER (i-th trace of each store, started_at order), not
    by trace_id -- reruns get fresh ids, so id-matching would compare nothing.
    A trace has "regressed" when its normalized trajectory diff exceeds
    `tolerance`. This is the determinism / harness-regression check.
    """
    ids_a = store_a.all_trace_ids()
    ids_b = store_b.all_trace_ids()
    n = min(len(ids_a), len(ids_b))
    regressions: list[str] = []
    for i in range(n):
        dist = _norm_levenshtein(_label_sequence(store_a, ids_a[i]),
                                 _label_sequence(store_b, ids_b[i]))
        if dist > tolerance:
            regressions.append(ids_a[i])
    return {
        "n_compared": n,
        "n_regressed": len(regressions),
        "regressions": regressions,
        "unpaired": abs(len(ids_a) - len(ids_b)),
    }


# ---------------------------------------------------------------------------
# Plane B — bounded quality + false-hit evaluation
# ---------------------------------------------------------------------------


class TaskOracle:
    """Pluggable grader: ``score(item, response_text) -> (passed, details)``.

    A real deployment MUST provide an oracle matched to the benchmark (JSON
    schema/tool AST check, sandboxed code execution, exact match, etc.). There
    is deliberately no default that inspects mock-only ``::DEGRADED`` markers
    for real providers.
    """

    def score(self, item: Any, response_text: str) -> tuple[bool, dict]:
        raise NotImplementedError


def _messages_for(item: Any) -> list[dict]:
    """Full chat messages for an eval item (preserving multi-turn context)."""
    if isinstance(item, dict):
        msgs = item.get("messages")
        if isinstance(msgs, list) and msgs:
            return [m for m in msgs if isinstance(m, dict)]
    return [{"role": "user", "content": _prompt_str(item)}]


class MockOracle(TaskOracle):
    """Exact oracle for the deterministic MockProvider (unit tests / offline bench)."""

    def score(self, item: Any, response_text: str) -> tuple[bool, dict]:
        from .providers import prompt_text

        expected = canonical_answer(prompt_text(ChatRequest(
            model="mock-oracle", messages=_messages_for(item)
        )))
        passed = response_text == expected
        return passed, {"expected": expected}


class ExactMatchOracle(TaskOracle):
    """Compare the response text against an expected answer on the item."""

    def score(self, item: Any, response_text: str) -> tuple[bool, dict]:
        expected = None
        if isinstance(item, dict):
            expected = item.get("expected") or item.get("answer")
        passed = expected is not None and response_text.strip() == str(expected).strip()
        return passed, {"expected": expected}


def _prompt_str(item: Any) -> str:
    """Normalize a scenario/prompt item to a single prompt string."""
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        direct = item.get("prompt") or item.get("text") or item.get("input")
        if direct:
            return str(direct)
        msgs = item.get("messages")
        if isinstance(msgs, list) and msgs:
            for m in reversed(msgs):
                if isinstance(m, dict) and m.get("role") in ("user", "human"):
                    text = content_to_text(m.get("content"))
                    if text:
                        return text
    return str(item) if not isinstance(item, dict) else ""


def _generate(provider, model: str, item: Any) -> str:
    req = ChatRequest(model=model, messages=_messages_for(item))
    return provider.complete(req).text


def quality_eval(scenarios_or_prompts, config, provider=None, oracle: Optional[TaskOracle] = None) -> dict:
    """Measure the quality delta of down-routing: generate on small AND large.

    Grades each answer through a pluggable :class:`TaskOracle`. Only the mock
    provider gets the built-in exact :class:`MockOracle`; any real provider must
    pass an explicit oracle (otherwise this raises instead of silently reporting
    a bogus ``0.0`` quality delta via mock-only markers).
    """
    provider = provider or get_provider(config)
    if oracle is None:
        if getattr(config, "provider", "mock") != "mock":
            raise RuntimeError(
                f"quality_eval requires an explicit TaskOracle for provider "
                f"{getattr(config, 'provider', None)!r}; refusing mock ::DEGRADED grading"
            )
        oracle = MockOracle()
    elif not isinstance(oracle, TaskOracle) and not hasattr(oracle, "score"):
        raise TypeError("oracle must implement score(item, response_text) -> (passed, details)")

    small_model = getattr(config, "small_model", "mock-small")
    large_model = getattr(config, "large_model", "mock-large")

    small_correct: list[int] = []
    large_correct: list[int] = []
    degradations: list[int] = []
    for item in scenarios_or_prompts:
        s_text = _generate(provider, small_model, item)
        l_text = _generate(provider, large_model, item)
        s_lab = int(bool(oracle.score(item, s_text)[0]))
        l_lab = int(bool(oracle.score(item, l_text)[0]))
        small_correct.append(s_lab)
        large_correct.append(l_lab)
        degradations.append(int(l_lab == 1 and s_lab == 0))

    n = len(degradations)
    return {
        "n": n,
        "downroute_quality_delta": (sum(degradations) / n) if n else 0.0,
        "small_correct_rate": (sum(small_correct) / n) if n else 0.0,
        "large_correct_rate": (sum(large_correct) / n) if n else 0.0,
        "small_correct": small_correct,
        "large_correct": large_correct,
        "degradations": degradations,
        "oracle": type(oracle).__name__,
    }


def _run_verifier(verifier, a: str, b: str) -> bool:
    if hasattr(verifier, "verify"):
        return bool(verifier.verify(a, b))
    return bool(verifier(a, b))


def false_hit_eval(pairs, config, verifier=None) -> dict:
    """Measure the semantic cache's correctness risk on adversarial pairs.

    `pairs` = list[(promptA, promptB, same_answer: bool)]. A HIT is served when
    cosine sim >= threshold AND the verifier passes; a FALSE HIT is a served hit
    where the true answers differ (`same_answer is False`). `false_hit_rate` is
    reported over served hits -- the KPI that quantifies cache correctness risk.
    """
    embedder = get_embedder(config)
    threshold = float(getattr(config, "similarity_threshold", 0.83))
    verifier = verifier if verifier is not None else HeuristicVerifier()

    hits = 0
    false_hits: list[tuple] = []
    n = 0
    for a, b, same in pairs:
        n += 1
        va = np.asarray(embedder.embed(a), dtype=np.float32).reshape(-1)
        vb = np.asarray(embedder.embed(b), dtype=np.float32).reshape(-1)
        sim = float(va @ vb)  # embeddings are L2-normalized -> cosine
        if sim >= threshold and _run_verifier(verifier, a, b):
            hits += 1
            if not same:
                false_hits.append((a, b))

    return {
        "n": n,
        "hits": int(hits),
        "false_hits_count": int(len(false_hits)),
        "hit_rate": (hits / n) if n else 0.0,
        "false_hit_rate": (len(false_hits) / hits) if hits else 0.0,
        "false_hits": false_hits,
    }
