"""Policy model + engine (shared contract between M3 miner and M2 gateway).

M3 (miner) PRODUCES policies; M2 (gateway) CONSUMES them. Both import `Policy`
from here so the schema never drifts. Policies are applied in SHADOW mode by
default (logged, not enforced); enforcement requires config.policy_enforce=True
and each policy carries its own `enabled` kill-switch (DESIGN.md §7 M3, §9.3).
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Optional

from .schema import (
    ACTION_CACHE_ELIGIBLE,
    ACTION_DOWNROUTE,
    ACTION_ENRICH,
    ACTION_PRUNE_RECOMMEND,
    ACTION_RISK_FLAG,
)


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


def load_policies(path: str) -> list[Policy]:
    if not path or not os.path.exists(path):
        return []
    with open(path) as fh:
        try:
            data = json.load(fh)
        except json.JSONDecodeError as e:
            raise ValueError(f"invalid policies file {path}: {e}")
    return [Policy.from_dict(d) for d in data.get("policies", data if isinstance(data, list) else [])]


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

    def any_applied(self) -> bool:
        return bool(self.applied_ids)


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
