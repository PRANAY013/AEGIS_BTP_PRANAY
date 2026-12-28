"""Verify the real HTTP provider paths (OpenAI-compatible + local LLM) against a
fake server via httpx.MockTransport -- proves the mechanism works with no network."""
from __future__ import annotations

import httpx
import pytest

from aegis.config import AegisConfig
from aegis.providers import (
    ChatRequest,
    LocalLLMProvider,
    OpenAICompatibleProvider,
    canonical_answer,
    get_provider,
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


def test_optional_params_forwarded_and_tool_call_content_null_parsed():
    import json as _json

    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(_json.loads(request.content))
        return httpx.Response(200, json={
            "model": "m",
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": "call_1", "type": "function",
                        "function": {"name": "lookup", "arguments": "{}"},
                    }],
                },
                "finish_reason": "tool_calls",
            }],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3},
        })

    client = httpx.Client(base_url="http://test.local/v1",
                          transport=httpx.MockTransport(handler))
    p = OpenAICompatibleProvider(base_url="http://test.local/v1", client=client)
    tools = [{"type": "function", "function": {"name": "lookup", "parameters": {}}}]
    req = ChatRequest(
        model="m",
        messages=[{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
        tools=tools,
        tool_choice={"type": "function", "function": {"name": "lookup"}},
        temperature=0.3,
        top_p=0.8,
        max_tokens=99,
        stop=["DONE"],
        response_format={"type": "json_object"},
        seed=11,
    )
    r = p.complete(req)
    assert r.text == ""
    assert r.tool_calls == [{
        "id": "call_1", "type": "function",
        "function": {"name": "lookup", "arguments": "{}"},
    }]
    assert r.finish_reason == "tool_calls"
    assert seen["tools"] == tools
    assert seen["tool_choice"] == req.tool_choice
    assert seen["temperature"] == 0.3
    assert seen["top_p"] == 0.8
    assert seen["max_tokens"] == 99
    assert seen["stop"] == ["DONE"]
    assert seen["response_format"] == {"type": "json_object"}
    assert seen["seed"] == 11
    assert seen["messages"][0]["content"] == [{"type": "text", "text": "hi"}]


def test_content_parts_response_text_extracted():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "hello"},
                                {"type": "text", "text": "world"}],
                },
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 2, "completion_tokens": 2},
        })

    client = httpx.Client(base_url="http://test.local/v1",
                          transport=httpx.MockTransport(handler))
    p = OpenAICompatibleProvider(base_url="http://test.local/v1", client=client)
    r = p.complete(ChatRequest(model="m", messages=[{"role": "user", "content": "q"}]))
    assert r.text == "hello\nworld"


def test_unknown_provider_and_missing_base_url_fail_loudly(monkeypatch):
    monkeypatch.delenv("AEGIS_BASE_URL", raising=False)
    with pytest.raises(ValueError, match="unknown provider"):
        get_provider(AegisConfig(provider="bogus"))
    with pytest.raises(ValueError, match="requires AEGIS_BASE_URL"):
        get_provider(AegisConfig(provider="openai", provider_base_url=""))


def test_formatting_variants_share_answer_but_entities_do_not():
    # formatting-only variants -> same canonical answer (safe to semantically cache)
    assert canonical_answer("Explain gravity.") == canonical_answer("explain   gravity")
    assert normalize_prompt("Explain  Gravity ??") == "explain gravity"
    # genuinely different question -> different answer
    assert canonical_answer("capital of France") != canonical_answer("capital of Germany")
