"""Shared test fixtures: an in-test FakeGateway honoring the M2 chat contract.

The mock agent (M0) depends only on ``gateway.chat(...) -> ChatResult`` (it uses
``result.span_id`` and ``result.response``), so a tiny fake lets us test M0/M3
without the real gateway. The fake appends a minimal LLM span to the store — with
the ``request_fingerprint`` the miner keys on — exactly as the real gateway does.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Optional

import pytest

from aegis.normalize import request_fingerprint
from aegis.providers import ChatResponse, canonical_answer
from aegis.schema import KIND_LLM, Span, new_id

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_REPO_DOTENV = os.path.join(_REPO_ROOT, ".env")


@pytest.fixture(autouse=True)
def _isolate_aegis_env(monkeypatch):
    """Keep tests hermetic even when a developer has a real ``.env`` in repo root.

    Clears AEGIS_* env vars and skips loading the repo-root ``.env`` (a test that
    exercises dotenv loading writes its own ``.env`` in ``tmp_path`` and chdirs
    there, which still works).
    """
    for key in list(os.environ):
        if key.startswith("AEGIS_"):
            monkeypatch.delenv(key, raising=False)
    import aegis.config as config_mod

    config_mod._DOTENV_INJECTED.clear()
    real_load = config_mod._load_dotenv

    def _load_dotenv_without_repo_file(path: str = ".env") -> None:
        if os.path.abspath(path) == _REPO_DOTENV:
            return
        real_load(path)

    monkeypatch.setattr(config_mod, "_load_dotenv", _load_dotenv_without_repo_file)


@dataclass
class FakeChatResult:
    response: ChatResponse
    span_id: str
    cache_result: str = "miss"
    route_chosen: str = "large"
    similarity: float = 0.0
    verifier_pass: Optional[bool] = None
    fail_open: bool = False
    policy_applied: Optional[str] = None


class FakeGateway:
    """Deterministic stand-in for M2: writes the llm span, returns its id."""

    def __init__(self, store, model: str = "mock-large"):
        self.store = store
        self.model = model
        self._clock = time.time()

    def chat(self, messages, *, trace_id, session_id, agent_id,
             requested_model=None, parent_id=None, cache_mode=None, tools=None):
        model = requested_model or self.model
        req = {"messages": messages, "tools": tools or []}
        fp = request_fingerprint(req)
        prompt = "\n".join(m.get("content", "") for m in messages)
        answer = canonical_answer(prompt)
        self._clock += 1e-3
        span = Span(
            span_id=new_id("sp_"), trace_id=trace_id, kind=KIND_LLM,
            parent_id=parent_id, model=model, request_fingerprint=fp,
            input=messages, output=answer, tokens_in=len(prompt) // 4 + 1,
            tokens_out=len(answer) // 4 + 1, cost=0.01, latency_ms=800.0,
            ts=self._clock,
        )
        self.store.add_span(span)
        resp = ChatResponse(text=answer, model=model, tokens_in=span.tokens_in,
                            tokens_out=span.tokens_out, cost=span.cost,
                            latency_ms=span.latency_ms)
        return FakeChatResult(response=resp, span_id=span.span_id)


def fp_for(prompt: str) -> str:
    """The request fingerprint the FakeGateway/agent will store for a prompt."""
    return request_fingerprint({"messages": [{"role": "user", "content": prompt}],
                                "tools": []})
