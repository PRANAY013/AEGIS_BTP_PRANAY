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
from .judge import quality_label_from_answer
from .providers import ChatRequest, get_provider

_NEG_WORDS = {"not", "no", "never", "n't", "without", "cannot", "can't"}


def _prompt_str(item: Any) -> str:
    """Normalize a scenario/prompt item to a single prompt string."""
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        return str(item.get("prompt") or item.get("text") or item.get("input") or "")
    return str(item)


def _generate(provider, model: str, prompt: str) -> str:
    req = ChatRequest(model=model, messages=[{"role": "user", "content": prompt}])
    return provider.complete(req).text


def quality_eval(scenarios_or_prompts, config, provider=None) -> dict:
    """Measure the quality delta of down-routing: generate on small AND large.

    Labels come from `quality_label_from_answer` (1 == canonical). A per-prompt
    "degradation" is a case the large model got right but the small model did
    not -- i.e. the honest quality cost paid to down-route that prompt.
    """
    provider = provider or get_provider(config)
    small_model = getattr(config, "small_model", "mock-small")
    large_model = getattr(config, "large_model", "mock-large")

    small_correct: list[int] = []
    large_correct: list[int] = []
    degradations: list[int] = []
    for item in scenarios_or_prompts:
        prompt = _prompt_str(item)
        s_lab = quality_label_from_answer(_generate(provider, small_model, prompt))
        l_lab = quality_label_from_answer(_generate(provider, large_model, prompt))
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
        "hit_rate": (hits / n) if n else 0.0,
        "false_hit_rate": (len(false_hits) / hits) if hits else 0.0,
        "false_hits": false_hits,
    }
