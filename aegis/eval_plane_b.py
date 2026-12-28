"""M4 Plane B — BOUNDED, paid-once evaluation (DESIGN.md §7 M4 / §11).

Any output-CHANGING optimization (down-routing, semantic hits) cannot be scored
from old recorded outputs, so Plane B pays a one-time generation budget: it runs
the models once and measures the true quality cost. On the MockProvider this is
free and deterministic, so it also serves as the unit-test oracle.

Two measurements:
  * quality_eval   — the real quality cost of down-routing (small vs large).
  * false_hit_eval — the correctness risk of the semantic cache: a served hit on
                     a near-duplicate-but-different pair is a FALSE HIT (C1/T7).
"""
from __future__ import annotations

import re
from typing import Any, Optional

import numpy as np

from .embeddings import get_embedder
from .providers import ChatRequest, canonical_answer, content_to_text, get_provider

_NEG_WORDS = {"not", "no", "never", "n't", "without", "cannot", "can't"}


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
        from .providers import _prompt_text

        expected = canonical_answer(_prompt_text(ChatRequest(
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


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9']+", (text or "").lower()))


class _MinimalPairVerifier:
    """Fallback second-stage verifier when aegis.cache is unavailable.

    Implements the minimal-pair guard from DESIGN.md §7 M2: block a semantic hit
    when the two requests differ on numbers or on negation, since those are
    exactly the near-duplicate-but-different cases that produce false hits.
    """

    def verify(self, text_a: str, text_b: str) -> bool:
        nums_a = set(re.findall(r"\d+(?:\.\d+)?", text_a or ""))
        nums_b = set(re.findall(r"\d+(?:\.\d+)?", text_b or ""))
        if nums_a != nums_b:
            return False
        neg_a = _tokens(text_a) & _NEG_WORDS
        neg_b = _tokens(text_b) & _NEG_WORDS
        if neg_a != neg_b:
            return False
        return True


def _resolve_verifier(verifier):
    """Use the supplied verifier, else aegis.cache.HeuristicVerifier, else fallback."""
    if verifier is not None:
        return verifier
    try:  # M2 may or may not be present; stay import-safe and offline.
        from .cache import HeuristicVerifier  # type: ignore
        return HeuristicVerifier()
    except Exception:
        return _MinimalPairVerifier()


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
    verifier = _resolve_verifier(verifier)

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
