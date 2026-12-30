"""Verify the real HTTP provider paths (OpenAI-compatible + local LLM) against a
fake server via httpx.MockTransport -- proves the mechanism works with no network."""
from __future__ import annotations

import httpx
import pytest

from aegis.config import AegisConfig
from aegis.providers import (
    ChatRequest,
    ChatResponse,
    DualProvider,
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


def test_http_error_propagates_to_caller_after_bounded_retries():
    calls = []
    sleeps = []

    def boom(request):
        calls.append(1)
        return httpx.Response(500, json={"error": "down"})

    c = httpx.Client(base_url="http://x/v1", transport=httpx.MockTransport(boom))
    p = OpenAICompatibleProvider(
        base_url="http://x/v1", client=c, max_retries=2,
        retry_backoff_s=0.1, sleep=sleeps.append, rand=lambda: 0.0,
    )
    with pytest.raises(httpx.HTTPStatusError):
        p.complete(ChatRequest(model="m", messages=[{"role": "user", "content": "q"}]))
    assert len(calls) == 3  # 1 initial + 2 bounded retries
    assert len(sleeps) == 2


def test_429_retry_then_success_uses_jittered_backoff():
    calls = []
    sleeps = []

    def flaky(request):
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(429, json={"error": "rate limited"})
        return httpx.Response(200, json={
            "choices": [{"message": {"role": "assistant", "content": "ok"},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        })

    c = httpx.Client(base_url="http://x/v1", transport=httpx.MockTransport(flaky))
    p = OpenAICompatibleProvider(
        base_url="http://x/v1", client=c, max_retries=3,
        retry_backoff_s=0.5, sleep=sleeps.append, rand=lambda: 1.0,
    )
    r = p.complete(ChatRequest(model="m", messages=[{"role": "user", "content": "q"}]))
    assert r.text == "ok"
    assert len(calls) == 2
    assert len(sleeps) == 1 and 0.0 < sleeps[0] <= 0.5


def test_4xx_other_than_429_is_not_retried():
    calls = []

    def bad_request(request):
        calls.append(1)
        return httpx.Response(400, json={"error": "bad"})

    c = httpx.Client(base_url="http://x/v1", transport=httpx.MockTransport(bad_request))
    sleeps = []
    p = OpenAICompatibleProvider(
        base_url="http://x/v1", client=c, max_retries=3,
        retry_backoff_s=0.1, sleep=sleeps.append,
    )
    with pytest.raises(httpx.HTTPStatusError):
        p.complete(ChatRequest(model="m", messages=[{"role": "user", "content": "q"}]))
    assert len(calls) == 1
    assert sleeps == []


def test_timeout_is_retried_then_succeeds():
    calls = []

    def slow_once(request):
        calls.append(1)
        if len(calls) == 1:
            raise httpx.TimeoutException("slow", request=request)
        return httpx.Response(200, json={
            "choices": [{"message": {"role": "assistant", "content": "ok"},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        })

    c = httpx.Client(base_url="http://x/v1", transport=httpx.MockTransport(slow_once))
    sleeps = []
    p = OpenAICompatibleProvider(
        base_url="http://x/v1", client=c, max_retries=2,
        retry_backoff_s=0.1, sleep=sleeps.append, rand=lambda: 0.0,
    )
    assert p.complete(ChatRequest(model="m", messages=[{"role": "user", "content": "q"}])).text == "ok"
    assert len(calls) == 2
    assert len(sleeps) == 1


def test_retry_after_header_is_honoured_and_capped():
    calls = []

    def limited(request):
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(429, headers={"Retry-After": "60"}, json={"error": "slow down"})
        return httpx.Response(200, json={
            "choices": [{"message": {"role": "assistant", "content": "ok"},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        })

    c = httpx.Client(base_url="http://x/v1", transport=httpx.MockTransport(limited))
    sleeps = []
    p = OpenAICompatibleProvider(
        base_url="http://x/v1", client=c, max_retries=1,
        retry_backoff_s=0.1, retry_max_s=2.0, sleep=sleeps.append,
    )
    p.complete(ChatRequest(model="m", messages=[{"role": "user", "content": "q"}]))
    assert sleeps == [2.0]  # capped by retry_max_s


def test_provider_retry_config_is_wired_from_env(monkeypatch):
    monkeypatch.setenv("AEGIS_PROVIDER", "openai")
    monkeypatch.setenv("AEGIS_BASE_URL", "http://test.local/v1")
    monkeypatch.setenv("AEGIS_API_KEY", "k")
    monkeypatch.setenv("AEGIS_PROVIDER_MAX_RETRIES", "5")
    monkeypatch.setenv("AEGIS_PROVIDER_RETRY_BACKOFF_S", "0.25")
    monkeypatch.setenv("AEGIS_PROVIDER_RETRY_MAX_S", "4")
    cfg = AegisConfig.load(None)
    p = get_provider(cfg)
    try:
        assert p.max_retries == 5
        assert p.retry_backoff_s == 0.25
        assert p.retry_max_s == 4.0
    finally:
        p.close()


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
        reasoning_effort="none",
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
    assert seen["reasoning_effort"] == "none"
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


class _RecordingProvider:
    def __init__(self, tag):
        self.tag = tag
        self.requests = []
        self.closed = 0

    def complete(self, request):
        self.requests.append(request)
        return ChatResponse(text=self.tag, model=request.model)

    def close(self):
        self.closed += 1


def test_dual_provider_routes_by_route_then_model():
    small, large = _RecordingProvider("S"), _RecordingProvider("L")
    dual = DualProvider(small, large, small_model="sm", large_model="lm")
    req_small_model = ChatRequest(model="sm", messages=[{"role": "user", "content": "x"}])
    req_large_model = ChatRequest(model="lm", messages=[{"role": "user", "content": "x"}])
    assert dual.complete(req_small_model).text == "S"
    assert dual.complete(req_large_model).text == "L"
    # explicit route wins over model-name matching
    assert dual.complete_route(req_large_model, route="small").text == "S"
    assert dual.complete_route(req_small_model, route="large").text == "L"
    dual.close()
    dual.close()  # idempotent enough: each underlying closed once per call set
    assert small.closed >= 1 and large.closed >= 1


def test_dual_provider_close_shared_provider_once():
    shared = _RecordingProvider("X")
    dual = DualProvider(shared, shared, small_model="a", large_model="b")
    dual.close()
    assert shared.closed == 1


def test_get_provider_dual_hybrid_local_plus_cloud(monkeypatch):
    monkeypatch.delenv("AEGIS_LOCAL_BASE_URL", raising=False)
    monkeypatch.delenv("AEGIS_BASE_URL", raising=False)
    monkeypatch.setenv("AEGIS_API_KEY", "k")
    cfg = AegisConfig(
        provider="mock",
        small_provider="local", large_provider="openai",
        small_base_url="http://localhost:8001/v1",
        large_base_url="https://api.example.com/v1",
        small_model="qwen2.5:1.5b", large_model="openai/gpt-oss-120b",
    )
    p = get_provider(cfg)
    try:
        assert isinstance(p, DualProvider)
        assert isinstance(p.small, LocalLLMProvider)
        assert isinstance(p.large, OpenAICompatibleProvider)
        assert not isinstance(p.large, LocalLLMProvider)
        assert p.small.base_url == "http://localhost:8001/v1"
        assert p.large.base_url == "https://api.example.com/v1"
        assert p.small_model == "qwen2.5:1.5b"
        assert p.large_model == "openai/gpt-oss-120b"
    finally:
        p.close()


def test_config_pricing_overrides_builtin_table():
    c = _client()
    p = OpenAICompatibleProvider(
        base_url="http://test.local/v1", client=c,
        pricing={"mock-large": (0.01, 0.02), "custom/model": (0.001, 0.003)},
    )
    # _handler reports 11 in / 7 out tokens
    r = p.complete(ChatRequest(model="mock-large", messages=[{"role": "user", "content": "hi"}]))
    assert r.cost == pytest.approx(11 / 1000 * 0.01 + 7 / 1000 * 0.02)
    r2 = p.complete(ChatRequest(model="custom/model", messages=[{"role": "user", "content": "hi"}]))
    assert r2.cost == pytest.approx(11 / 1000 * 0.001 + 7 / 1000 * 0.003)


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
