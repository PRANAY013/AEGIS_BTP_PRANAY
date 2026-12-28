"""Unit tests for the M2 heuristic + judge-gated router."""
from __future__ import annotations

import pytest

from aegis.config import AegisConfig
from aegis.providers import ChatRequest
from aegis.router import HeuristicRouter, JudgeGatedRouter, get_router
from aegis.schema import ROUTE_LARGE, ROUTE_SMALL


def _req(content: str) -> ChatRequest:
    return ChatRequest(model="m", messages=[{"role": "user", "content": content}])


def test_easy_prompt_routes_small_with_confidence():
    route, conf = HeuristicRouter().route(_req("hi there"))
    assert route == ROUTE_SMALL
    assert 0.0 <= conf <= 1.0
    assert conf > 0.5  # a trivially easy prompt is a confident small route


def test_hard_prompt_routes_large():
    hard = ("Explain in detail why this proof works, step by step, and analyze "
            "the complexity and trade-offs of each approach.")
    route, conf = HeuristicRouter().route(_req(hard))
    assert route == ROUTE_LARGE
    assert 0.0 <= conf <= 1.0


def test_confidence_in_unit_interval():
    for text in ["", "a", "why prove analyze derive compare " * 5]:
        _route, conf = HeuristicRouter().route(_req(text))
        assert 0.0 <= conf <= 1.0


class _StubRouter:
    def __init__(self, route, conf):
        self._out = (route, conf)

    def route(self, request):
        return self._out


def test_judge_gate_escalates_low_confidence_small():
    gated = JudgeGatedRouter(_StubRouter(ROUTE_SMALL, 0.2), escalate_on_uncertainty=True,
                             threshold=0.5)
    route, conf = gated.route(_req("x"))
    assert route == ROUTE_LARGE  # escalated
    assert conf == 0.2


def test_judge_gate_keeps_confident_small():
    gated = JudgeGatedRouter(_StubRouter(ROUTE_SMALL, 0.9), escalate_on_uncertainty=True,
                             threshold=0.5)
    route, _conf = gated.route(_req("x"))
    assert route == ROUTE_SMALL


def test_judge_gate_disabled_does_not_escalate():
    gated = JudgeGatedRouter(_StubRouter(ROUTE_SMALL, 0.1), escalate_on_uncertainty=False)
    route, _conf = gated.route(_req("x"))
    assert route == ROUTE_SMALL


def test_get_router_factory():
    assert isinstance(get_router(AegisConfig(router="heuristic")), HeuristicRouter)
    assert isinstance(get_router(AegisConfig(router="judge_gated")), JudgeGatedRouter)
    # unknown/unimplemented routers fail loudly rather than silently substituting
    with pytest.raises(ValueError):
        get_router(AegisConfig(router="learned"))
    with pytest.raises(ValueError):
        get_router(AegisConfig(router="bogus"))
