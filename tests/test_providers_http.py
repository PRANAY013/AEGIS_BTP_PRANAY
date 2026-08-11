"""Verify the real HTTP provider paths (OpenAI-compatible + local LLM) against a
fake server via httpx.MockTransport -- proves the mechanism works with no network."""
from __future__ import annotations

import httpx
import pytest

from aegis.providers import (
    ChatRequest,
    LocalLLMProvider,
    OpenAICompatibleProvider,
    canonical_answer,
    normalize_prompt,
)


def _handler(request: httpx.Request) -> httpx.Response:
    # Emulate an OpenAI-compatible chat endpoint.
    assert request.url.path.endswith("/chat/completions")
    body = __import__("json").loads(request.content)
    prompt = body["messages"][-1]["content"]
    return httpx.Response(200, json={
        "choices": [{"message": {"role": "assistant", "content": f"echo:{prompt}"},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 7},
    })


def _client(base="http://test.local/v1"):
    return httpx.Client(base_url=base, transport=httpx.MockTransport(_handler))


def test_openai_compatible_provider_parses_and_prices():
    p = OpenAICompatibleProvider(base_url="http://test.local/v1", api_key="k", client=_client())
    r = p.complete(ChatRequest(model="mock-large", messages=[{"role": "user", "content": "hi there"}]))
    assert r.text == "echo:hi there"
    assert r.tokens_in == 11 and r.tokens_out == 7
    assert r.cost > 0.0  # hosted -> priced


def test_local_llm_provider_is_free():
    p = LocalLLMProvider(base_url="http://localhost:11434/v1", client=_client("http://localhost:11434/v1"))
    r = p.complete(ChatRequest(model="qwen2.5:1.5b", messages=[{"role": "user", "content": "hi"}]))
    assert r.text == "echo:hi"
    assert r.cost == 0.0  # local model -> negligible runtime cost


def test_http_error_propagates_to_caller():
    def boom(request):
        return httpx.Response(500, json={"error": "down"})

    c = httpx.Client(base_url="http://x/v1", transport=httpx.MockTransport(boom))
    p = OpenAICompatibleProvider(base_url="http://x/v1", client=c)
    with pytest.raises(httpx.HTTPStatusError):
        p.complete(ChatRequest(model="m", messages=[{"role": "user", "content": "q"}]))


def test_provider_close_releases_client():
    c = _client()
    p = OpenAICompatibleProvider(base_url="http://test.local/v1", client=c)
    p.close()
    assert c.is_closed
    p.close()  # idempotent — second close must not raise


def test_provider_context_manager_closes_on_exit():
    c = _client()
    with OpenAICompatibleProvider(base_url="http://test.local/v1", client=c) as p:
        r = p.complete(ChatRequest(model="m", messages=[{"role": "user", "content": "hi"}]))
        assert r.text == "echo:hi"
    assert c.is_closed


def test_local_provider_inherits_close():
    c = _client("http://localhost:11434/v1")
    with LocalLLMProvider(base_url="http://localhost:11434/v1", client=c) as p:
        assert p.complete(ChatRequest(model="m", messages=[{"role": "user", "content": "x"}])).cost == 0.0
    assert c.is_closed


def test_formatting_variants_share_answer_but_entities_do_not():
    # formatting-only variants -> same canonical answer (safe to semantically cache)
    assert canonical_answer("Explain gravity.") == canonical_answer("explain   gravity")
    assert normalize_prompt("Explain  Gravity ??") == "explain gravity"
    # genuinely different question -> different answer
    assert canonical_answer("capital of France") != canonical_answer("capital of Germany")
