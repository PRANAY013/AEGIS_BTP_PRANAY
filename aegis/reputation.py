"""Backwards-compatible shim: agent trust tiers live in ``aegis.policy``."""
from __future__ import annotations

from .policy import (
    PROBATION,
    SECURITY_FLAGS,
    STANDARD,
    TRUSTED,
    AgentTier,
    agent_tier_for_store,
    evaluate_agent_tier,
)

__all__ = [
    "PROBATION", "SECURITY_FLAGS", "STANDARD", "TRUSTED", "AgentTier",
    "agent_tier_for_store", "evaluate_agent_tier",
]
