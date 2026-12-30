"""Deterministic agent performance tiering (promotion / quarantine).

Agents earn trust from *completed* traces only. The policy is deliberately
conservative and deterministic (Wilson confidence bounds, no random seeds):

  * **probation** — severe punishment/quarantine. Triggered immediately by a
    security flag (hallucinated tool / injection / secret exposure) in the
    recent window, or once enough completed traces exist and the clean-success
    rate falls below ``probation_rate``. Probation agents are routed to the
    large model only, receive no GER coaching, lose semantic-cache privileges,
    and their traces are blocked from GER admission.
  * **trusted** — promoted after enough clean traces whose Wilson 95% lower
    bound clears ``promote_lcb``; trusted agents keep full gateway privileges
    and are marked as trusted in results/metrics.
  * **standard** — default for new or inconclusive agents (fail-safe, no
    privileges revoked and no promotion claimed).

These are operational trust tiers for AEGIS behavior, not a claim that an
agent is generally "good"; the evidence is always the recent trace window.
"""
from __future__ import annotations

from dataclasses import dataclass

from .schema import OUTCOME_OK
from .stats import wilson_interval

PROBATION = "probation"
STANDARD = "standard"
TRUSTED = "trusted"
TIERS = (PROBATION, STANDARD, TRUSTED)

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
