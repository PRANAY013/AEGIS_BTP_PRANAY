"""M2 router: pick the cheap small model when a request looks easy.

v1 is a transparent, zero-LLM heuristic (DESIGN.md §7 M2). It scores a request on
two cheap signals — prompt length and the presence of "hard" reasoning cue words —
and routes "easy" requests to the small model. It CANNOT see the provider's hidden
per-prompt difficulty, so it will sometimes mis-route; that is intended and honest,
and the mis-route rate is a first-class KPI (DESIGN.md §12). ``JudgeGatedRouter``
adds an escalate-on-uncertainty gate: when the heuristic is unsure it defaults to
the safe (large) model rather than risk a quality regression.
"""
from __future__ import annotations

import re

from .normalize import semantic_text
from .providers import ChatRequest
from .schema import ROUTE_LARGE, ROUTE_SMALL

# Cue phrases that suggest a request needs the stronger model. Substring match on
# lowercased text keeps this cheap and catches morphological variants
# ("complex" -> "complexity").
_CUE_WORDS = (
    "explain", "why", "prove", "proof", "analyze", "analyse", "reason",
    "derive", "compare", "evaluate", "design", "implement", "step by step",
    "step-by-step", "detail", "complex", "multi-step", "summarize", "summarise",
    "because", "therefore", "critique", "trade-off", "tradeoff", "optimize",
)

_WORD_RE = re.compile(r"[a-z0-9']+")


class HeuristicRouter:
    """Route by a hardness score in [0, 1]; confidence reflects the margin."""

    # a request needs ~60 words to max out the length signal on its own
    LENGTH_SATURATION = 60.0
    # ~3 distinct cue hits max out the cue signal
    CUE_SATURATION = 3.0

    def _hardness(self, request: ChatRequest) -> float:
        text = semantic_text(request).lower()
        word_count = len(_WORD_RE.findall(text))
        cue_count = sum(1 for c in _CUE_WORDS if c in text)
        length_score = min(word_count / self.LENGTH_SATURATION, 1.0)
        cue_score = min(cue_count / self.CUE_SATURATION, 1.0)
        # cue words are the stronger signal of genuine reasoning difficulty
        return 0.6 * cue_score + 0.4 * length_score

    def route(self, request: ChatRequest) -> tuple[str, float]:
        hardness = self._hardness(request)
        route = ROUTE_LARGE if hardness >= 0.5 else ROUTE_SMALL
        confidence = min(1.0, abs(hardness - 0.5) * 2.0)
        return route, confidence


class JudgeGatedRouter:
    """Wrap a base router and escalate low-confidence SMALL routes to LARGE.

    "Safe by default": when the heuristic is uncertain (confidence below the
    threshold) about sending a request to the small model, we pay for the large
    model rather than risk serving a degraded answer.
    """

    def __init__(self, base: HeuristicRouter, escalate_on_uncertainty: bool = True,
                 threshold: float = 0.5):
        self.base = base
        self.escalate_on_uncertainty = escalate_on_uncertainty
        self.threshold = float(threshold)

    def route(self, request: ChatRequest) -> tuple[str, float]:
        route, confidence = self.base.route(request)
        if (self.escalate_on_uncertainty and route == ROUTE_SMALL
                and confidence < self.threshold):
            return ROUTE_LARGE, confidence
        return route, confidence


def get_router(config):
    """Factory. Default is the plain heuristic router (DESIGN.md §7 M2).

    Unknown/unimplemented routers fail loudly instead of silently substituting
    the heuristic router.
    """
    kind = getattr(config, "router", "heuristic")
    base = HeuristicRouter()
    if kind == "heuristic":
        return base
    if kind == "judge_gated":
        return JudgeGatedRouter(
            base, escalate_on_uncertainty=getattr(config, "router_escalate_on_uncertainty", True)
        )
    raise ValueError(
        f"unknown router {kind!r}: supported values are 'heuristic' and 'judge_gated'"
    )
