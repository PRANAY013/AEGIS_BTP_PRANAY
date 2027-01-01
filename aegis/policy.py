"""Policy model + engine (shared contract between M3 miner and M2 gateway).

M3 (miner) PRODUCES policies; M2 (gateway) CONSUMES them. Both import `Policy`
from here so the schema never drifts. Policies are applied in SHADOW mode by
default (logged, not enforced); enforcement requires config.policy_enforce=True
and each policy carries its own `enabled` kill-switch (DESIGN.md §7 M3, §9.3).
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from typing import Optional

from .schema import (
    ACTION_CACHE_ELIGIBLE,
    ACTION_DOWNROUTE,
    ACTION_ENRICH,
    ACTION_PRUNE_RECOMMEND,
    ACTION_RISK_FLAG,
    OUTCOME_OK,
    ROUTE_LARGE,
    ROUTE_SMALL,
)
from .cache import semantic_text
from .providers import ChatRequest
from .metrics import wilson_interval


@dataclass
class Policy:
    policy_id: str
    scope: str                       # human-readable scope, e.g. "fingerprint:ab12" / "subpath:tool:x->tool:y"
    condition: dict                  # matcher, e.g. {"request_fingerprint": "..."} or {"tool_subpath": ["tool:x","tool:y"]}
    action: str                      # one of ACTION_*
    expected_effect: dict = field(default_factory=dict)  # {"cost_saved":.., "note":..}
    confidence: float = 0.0
    enabled: bool = True             # per-policy kill-switch

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Policy":
        known = {"policy_id", "scope", "condition", "action",
                 "expected_effect", "confidence", "enabled"}
        return cls(**{k: v for k, v in d.items() if k in known})


def summarize_policies(policies: list[Policy]) -> dict:
    """Action counts shared by the synthetic and real-trace benches."""
    return {
        "total": len(policies),
        "cache_eligible": sum(1 for p in policies if p.action == ACTION_CACHE_ELIGIBLE),
        "prune_recommend": sum(1 for p in policies if p.action == ACTION_PRUNE_RECOMMEND),
        "risk_flag": sum(1 for p in policies if p.action == ACTION_RISK_FLAG),
    }


def load_policies(path: str) -> list[Policy]:
    if not path or not os.path.exists(path):
        return []
    with open(path) as fh:
        try:
            data = json.load(fh)
        except json.JSONDecodeError as e:
            raise ValueError(f"invalid policies file {path}: {e}")
    if isinstance(data, list):
        items = data
    elif isinstance(data, dict):
        items = data.get("policies", [])
    else:
        items = []
    if not isinstance(items, list):
        raise ValueError(f"invalid policies file {path}: expected a list of policies")
    return [Policy.from_dict(d) for d in items]


def save_policies(path: str, policies: list[Policy]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as fh:
        json.dump({"policies": [p.to_dict() for p in policies]}, fh, indent=2)


@dataclass
class PolicyDecision:
    cache_eligible: bool = False
    downroute: bool = False
    risk: bool = False
    prune_subpaths: list = field(default_factory=list)
    enrich: bool = False      # recorded only; GER is shadow-only in M3
    applied_ids: list = field(default_factory=list)


class PolicyEngine:
    """Matches policies against a request/context and aggregates their actions."""

    def __init__(self, policies: Optional[list[Policy]] = None, enforce: bool = False):
        self.policies = policies or []
        self.enforce = enforce

    @classmethod
    def from_config(cls, config) -> "PolicyEngine":
        return cls(load_policies(getattr(config, "policy_path", "")),
                   enforce=getattr(config, "policy_enforce", False))

    def _matches(self, policy: Policy, context: dict) -> bool:
        if not policy.enabled:
            return False
        for k, v in policy.condition.items():
            if context.get(k) != v:
                return False
        return True

    def decide(self, context: dict) -> PolicyDecision:
        """context typically holds {'request_fingerprint': ...} and/or
        {'tool_subpath': [...]}. Returns aggregated actions across matches."""
        d = PolicyDecision()
        for p in self.policies:
            if not self._matches(p, context):
                continue
            d.applied_ids.append(p.policy_id)
            if p.action == ACTION_CACHE_ELIGIBLE:
                d.cache_eligible = True
            elif p.action == ACTION_DOWNROUTE:
                d.downroute = True
            elif p.action == ACTION_RISK_FLAG:
                d.risk = True
            elif p.action == ACTION_PRUNE_RECOMMEND:
                d.prune_subpaths.append(p.condition.get("tool_subpath"))
            elif p.action == ACTION_ENRICH:
                # Shadow-only: never mutates the prompt in the gateway.
                d.enrich = True
        return d


# ---------------------------------------------------------------------------
# Deterministic agent performance tiering (promotion / quarantine)
# ---------------------------------------------------------------------------
# Agents earn trust from *completed* traces only. The policy is deliberately
# conservative and deterministic (Wilson confidence bounds, no random seeds):
#   * probation  - severe punishment/quarantine. Triggered immediately by a
#     security flag (hallucinated tool / injection / secret exposure) in the
#     recent window, or once enough completed traces exist and the
#     clean-success rate falls below probation_rate. Probation agents are
#     routed to the large model only, receive no GER coaching, lose semantic
#     and small-origin exact cache privileges, and their traces are blocked
#     from GER admission.
#   * trusted    - promoted after enough clean traces whose Wilson 95% lower
#     bound clears promote_lcb; keeps full gateway privileges and is marked as
#     trusted in results/metrics.
#   * standard   - default for new or inconclusive agents (fail-safe, no
#     privileges revoked and no promotion claimed).
# These are operational trust tiers for AEGIS behavior, not a claim that an
# agent is generally "good"; the evidence is always the recent trace window.

PROBATION = "probation"
STANDARD = "standard"
TRUSTED = "trusted"

SECURITY_FLAGS = frozenset({"hallucinated_tool", "injection", "secret_exposure"})


@dataclass(frozen=True)
class AgentTier:
    tier: str
    n: int
    successes: int
    success_rate: float
    lcb: float
    ucb: float
    security_events: int
    reason: str


def evaluate_agent_tier(records: list[dict], *, min_promote: int = 8,
                        promote_lcb: float = 0.65, min_probation: int = 5,
                        probation_rate: float = 0.5) -> AgentTier:
    """Map recent completed-trace records to a deterministic trust tier."""
    n = len(records)
    if n == 0:
        return AgentTier(STANDARD, 0, 0, 0.0, 0.0, 0.0, 0, "no_history")
    successes = 0
    security_events = 0
    for rec in records:
        flags = {str(f) for f in (rec.get("flags") or [])}
        if flags & SECURITY_FLAGS or any("inject" in f.lower() for f in flags):
            security_events += 1
        clean = (rec.get("outcome") == OUTCOME_OK) and not flags
        successes += int(clean)
    rate = successes / n
    lcb, ucb = wilson_interval(successes, n)
    if security_events > 0:
        return AgentTier(PROBATION, n, successes, rate, lcb, ucb,
                         security_events, "security_flag")
    if n >= min_probation and rate < probation_rate:
        return AgentTier(PROBATION, n, successes, rate, lcb, ucb,
                         0, "low_success_rate")
    if n >= min_promote and lcb >= promote_lcb:
        return AgentTier(TRUSTED, n, successes, rate, lcb, ucb, 0, "trusted")
    return AgentTier(STANDARD, n, successes, rate, lcb, ucb, 0, "warming_up")


def agent_tier_for_store(store, agent_id: str, *, before: float | None = None,
                         limit: int = 50, min_promote: int = 8,
                         promote_lcb: float = 0.65, min_probation: int = 5,
                         probation_rate: float = 0.5) -> AgentTier:
    """Evaluate an agent from the trace store (optionally strictly causal)."""
    getter = getattr(store, "recent_agent_records", None)
    if not callable(getter):
        return evaluate_agent_tier([], min_promote=min_promote,
                                   promote_lcb=promote_lcb,
                                   min_probation=min_probation,
                                   probation_rate=probation_rate)
    records = getter(agent_id, limit=limit, before=before)
    return evaluate_agent_tier(
        records, min_promote=min_promote, promote_lcb=promote_lcb,
        min_probation=min_probation, probation_rate=probation_rate,
    )


# ---------------------------------------------------------------------------
# M2 request routers (heuristic / judge-gated / conformal ATP / baseline)
# ---------------------------------------------------------------------------
_CUE_WORDS = (
    "explain", "why", "prove", "proof", "analyze", "analyse", "reason",
    "derive", "compare", "evaluate", "design", "implement", "step by step",
    "step-by-step", "detail", "complex", "multi-step", "summarize", "summarise",
    "because", "therefore", "critique", "trade-off", "tradeoff", "optimize",
)

_WORD_RE = re.compile(r"[a-z0-9']+")


class LargeOnlyRouter:
    """Baseline router: always the large model (a true no-optimization baseline)."""

    def route(self, request):
        return ROUTE_LARGE, 1.0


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


class ConformalATPRouter:
    """M3 conformal router: down-route ONLY on a singleton {small} conformal set.

    Uncalibrated, ambiguous, or empty prediction sets abstain to ROUTE_LARGE
    (DESIGN.md §5.3 CRC / §6.2 fail-closed).
    """

    def __init__(self, predictor=None):
        self.predictor = predictor

    def decide(self, prefix_spans: list, request_text: str,
               tools: Optional[list[dict]] = None,
               request_embedding=None):
        from .predictor import TrajectoryPrediction

        if self.predictor is None or not self.predictor.calibrated:
            return ROUTE_LARGE, TrajectoryPrediction(
                p_fail=0.0, p_red=0.0, p_small=0.0, p_coach=0.0,
                risk_score=0.0, conformal_set_small=("large",),
                conformal_set_fail=(0, 1), calibrated=False,
            )
        pred = self.predictor.predict(prefix_spans, request_text, tools,
                                      request_embedding=request_embedding)
        route = ROUTE_SMALL if pred.conformal_set_small == ("small",) else ROUTE_LARGE
        return route, pred

    def route(self, request: ChatRequest) -> tuple[str, float]:
        # ChatRequest-only interface has no prefix graph; fail closed to large.
        return ROUTE_LARGE, 0.0


def get_router(config, predictor=None):
    """Factory. Default is the plain heuristic router (DESIGN.md §7 M2/M3).

    Unknown/unimplemented routers fail loudly instead of silently substituting
    the heuristic router.
    """
    kind = getattr(config, "router", "heuristic")
    if kind == "large_only":
        return LargeOnlyRouter()
    if kind == "atp_conformal":
        return ConformalATPRouter(predictor)
    base = HeuristicRouter()
    if kind == "heuristic":
        return base
    if kind == "judge_gated":
        return JudgeGatedRouter(
            base, escalate_on_uncertainty=getattr(config, "router_escalate_on_uncertainty", True)
        )
    raise ValueError(
        "unknown router {!r}: supported values are 'large_only', 'heuristic', "
        "'judge_gated', 'atp_conformal'".format(kind)
    )
