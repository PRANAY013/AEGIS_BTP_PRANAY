"""HTTP-layer tests for the FastAPI wrapper built by ``build_app``.

These prove the production-hardening contract of the gateway's HTTP surface:
malformed input yields 4xx (never a 500 and never a fail-open 200 that masks a
bad request), streaming is rejected, oversized bodies are capped, the admin
endpoint is auth-gated + validated, and metrics are exposed in Prometheus text.
"""
from __future__ import annotations

import os

import pytest

from aegis.config import AegisConfig
from aegis.gateway import Gateway, build_app
from aegis.providers import ChatResponse
from aegis.store import TraceStore

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402


def _client(tmp_path, *, max_request_chars=None, provider=None,
            allow_insecure_local_admin=False):
    cfg = AegisConfig(db_path=os.path.join(tmp_path, "t.sqlite"))
    if max_request_chars is not None:
        cfg.max_request_chars = max_request_chars
    if allow_insecure_local_admin:
        cfg.allow_insecure_local_admin = True
    gw = Gateway(cfg, TraceStore(cfg.db_path), provider=provider)
    return TestClient(build_app(gw)), gw


def _valid_body(text="hello"):
    return {"messages": [{"role": "user", "content": text}]}


# ---------------------------------------------------------------- happy path
def test_valid_request_returns_openai_shape(tmp_path):
    c, _ = _client(tmp_path)
    r = c.post("/v1/chat/completions", json=_valid_body())
    assert r.status_code == 200
    data = r.json()
    assert data["object"] == "chat.completion"
    assert data["choices"][0]["message"]["role"] == "assistant"
    assert data["choices"][0]["message"]["content"]
    assert "aegis" in data and "cache_result" in data["aegis"]


def test_model_optional_defaults_to_large(tmp_path):
    c, gw = _client(tmp_path)
    r = c.post("/v1/chat/completions", json=_valid_body("route me"))
    assert r.status_code == 200
    # no model supplied -> served by a real model (router may down-route on a miss)
    assert r.json()["model"] in (gw.config.small_model, gw.config.large_model)


# ---------------------------------------------------------------- validation
@pytest.mark.parametrize("body", [
    {},                                                   # no messages
    {"messages": []},                                     # empty list
    {"messages": "hi"},                                   # not a list
    {"messages": [42]},                                   # non-dict item
    {"messages": [{"role": "user"}]},                     # missing content
    {"messages": [{"content": "hi"}]},                    # missing role
    {"messages": [{"role": 1, "content": "hi"}]},         # non-string role
    {"messages": [{"role": "user", "content": 5}]},       # non-string content
    {"messages": [{"role": "user", "content": [123]}]},   # bad content part
    {"messages": [{"role": "assistant", "content": None, "tool_calls": "bad"}]},
])
def test_malformed_input_returns_400_not_500_or_200(tmp_path, body):
    c, gw = _client(tmp_path)
    r = c.post("/v1/chat/completions", json=body)
    assert r.status_code == 400, r.text
    assert "error" in r.json()
    # crucially: the gateway was NEVER invoked (no fail-open masking bad input)
    assert gw.metrics()["requests"] == 0


def test_content_parts_and_null_tool_call_content_accepted(tmp_path):
    c, _ = _client(tmp_path)
    body = {"messages": [
        {"role": "user", "content": [{"type": "text", "text": "what is the weather?"}]},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_1", "type": "function",
             "function": {"name": "weather", "arguments": "{}"}}
        ]},
        {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
        {"role": "user", "content": "thanks"},
    ]}
    r = c.post("/v1/chat/completions", json=body)
    assert r.status_code == 200, r.text


def test_decoding_params_tools_and_tool_calls_roundtrip(tmp_path):
    class _RecordingProvider:
        def __init__(self):
            self.requests = []

        def complete(self, request):
            self.requests.append(request)
            return ChatResponse(
                text="",
                model=request.model,
                tool_calls=[{
                    "id": "call_1", "type": "function",
                    "function": {"name": "lookup", "arguments": "{\"q\":\"x\"}"},
                }],
                finish_reason="tool_calls",
            )

    provider = _RecordingProvider()
    c, _ = _client(tmp_path, provider=provider)
    tools = [{"type": "function", "function": {"name": "lookup", "parameters": {}}}]
    body = {
        "messages": [{"role": "user", "content": "find x"}],
        "tools": tools,
        "tool_choice": {"type": "function", "function": {"name": "lookup"}},
        "temperature": 0.2,
        "top_p": 0.9,
        "max_tokens": 123,
        "stop": ["END"],
        "response_format": {"type": "json_object"},
        "seed": 7,
    }
    r = c.post("/v1/chat/completions", json=body)
    assert r.status_code == 200, r.text
    choice = r.json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["content"] is None
    assert choice["message"]["tool_calls"] == [{
        "id": "call_1", "type": "function",
        "function": {"name": "lookup", "arguments": "{\"q\":\"x\"}"},
    }]
    sent = provider.requests[0]
    assert sent.tools == tools
    assert sent.tool_choice == body["tool_choice"]
    assert sent.temperature == 0.2
    assert sent.top_p == 0.9
    assert sent.max_tokens == 123
    assert sent.stop == ["END"]
    assert sent.response_format == {"type": "json_object"}
    assert sent.seed == 7


def test_stream_true_is_rejected(tmp_path):
    c, _ = _client(tmp_path)
    r = c.post("/v1/chat/completions", json={"stream": True, **_valid_body()})
    assert r.status_code == 400
    assert r.json() == {"error": "streaming not supported"}


def test_body_size_cap_returns_413(tmp_path):
    c, gw = _client(tmp_path, max_request_chars=50)
    r = c.post("/v1/chat/completions", json=_valid_body("x" * 100))
    assert r.status_code == 413
    assert "error" in r.json()
    assert gw.metrics()["requests"] == 0  # rejected before any work


def test_body_under_cap_is_served(tmp_path):
    c, _ = _client(tmp_path, max_request_chars=1000)
    r = c.post("/v1/chat/completions", json=_valid_body("x" * 100))
    assert r.status_code == 200


def test_body_cap_counts_tools_and_other_fields(tmp_path):
    c, gw = _client(tmp_path, max_request_chars=300)
    body = _valid_body("hi")
    body["tools"] = [{"type": "function", "function": {
        "name": "lookup", "description": "y" * 1000, "parameters": {}}}]
    r = c.post("/v1/chat/completions", json=body)
    assert r.status_code == 413
    assert "error" in r.json()
    assert gw.metrics()["requests"] == 0


# ---------------------------------------------------------------- fail-open only for internal faults
class _RaisingProvider:
    def complete(self, request):
        raise RuntimeError("provider down")


def test_upstream_provider_failure_returns_502_or_503(tmp_path):
    # Upstream failure is fail-loud: never masked as a 200 with empty content.
    c, gw = _client(tmp_path, provider=_RaisingProvider())
    r = c.post("/v1/chat/completions", json=_valid_body("anything"))
    assert r.status_code in (502, 503)
    assert "error" in r.json()


def test_internal_aegis_fault_fails_open_to_200(tmp_path):
    c, gw = _client(tmp_path)
    def _boom(_request):
        raise RuntimeError("internal router bug")
    gw.router.route = _boom
    r = c.post("/v1/chat/completions", json=_valid_body("anything"))
    assert r.status_code == 200
    assert r.json()["aegis"]["fail_open"] is True
    assert gw.metrics()["fail_open_count"] == 1


# ---------------------------------------------------------------- metrics
def test_metrics_prometheus_exposition(tmp_path):
    c, _ = _client(tmp_path)
    c.post("/v1/chat/completions", json=_valid_body("m"))
    r = c.get("/metrics")
    assert r.status_code == 200
    assert "version=0.0.4" in r.headers["content-type"]
    text = r.text
    for name in ("aegis_requests", "aegis_exact_hits", "aegis_semantic_hits",
                 "aegis_misses", "aegis_fail_open_count", "aegis_fail_open_rate",
                 "aegis_cache_hit_rate", "aegis_cost_saved"):
        assert f"# TYPE {name} gauge" in text
        assert any(line.startswith(name + " ") for line in text.splitlines())


def test_stats_returns_json_metrics(tmp_path):
    c, _ = _client(tmp_path)
    c.post("/v1/chat/completions", json=_valid_body("s"))
    r = c.get("/stats")
    assert r.status_code == 200
    data = r.json()
    assert data["requests"] == 1
    assert "fail_open_rate" in data and "cache_hit_rate" in data


def test_app_version_matches_package(tmp_path):
    import aegis
    c, gw = _client(tmp_path)
    app = build_app(gw)
    assert app.version == aegis.__version__


def test_health_endpoint_ok_without_generation(tmp_path):
    c, gw = _client(tmp_path)
    r = c.get("/health")
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["status"] == "ok"
    assert data["small_model"] == gw.config.small_model
    assert data["large_model"] == gw.config.large_model
    assert data["cognitive_budget_ms"] == 15.0
    assert len(data["backends"]) == 1
    assert data["backends"][0]["reachable"] is True  # mock offline backend
    assert gw.metrics()["requests"] == 0  # health never calls generation


def test_models_endpoint_lists_auto_small_large(tmp_path):
    c, gw = _client(tmp_path)
    r = c.get("/v1/models")
    assert r.status_code == 200
    data = r.json()
    assert data["object"] == "list"
    ids = [d["id"] for d in data["data"]]
    assert ids[0] == "aegis-auto"
    assert gw.config.small_model in ids
    assert gw.config.large_model in ids


def test_models_endpoint_dedupes_when_small_equals_large(tmp_path):
    c, gw = _client(tmp_path, provider=None)
    gw.config.small_model = gw.config.large_model = "qwen/qwen3.8-27b"
    r = c.get("/v1/models")
    ids = [d["id"] for d in r.json()["data"]]
    assert ids == ["aegis-auto", "qwen/qwen3.8-27b"]


def test_chat_response_carries_cognitive_fields(tmp_path):
    c, _ = _client(tmp_path)
    r = c.post("/v1/chat/completions", json=_valid_body("cognitive please"))
    assert r.status_code == 200
    aegis_block = r.json()["aegis"]
    assert aegis_block["cognitive_latency_ms"] >= 0.0
    assert aegis_block["budget_exceeded"] is False
    assert "embed_ms" in aegis_block["stage_latency_ms"]


def test_metrics_include_cognitive_gauges(tmp_path):
    c, _ = _client(tmp_path)
    c.post("/v1/chat/completions", json=_valid_body("m2"))
    text = c.get("/metrics").text
    for name in ("aegis_cognitive_latency_p95_ms",
                 "aegis_budget_exceeded_count", "aegis_budget_exceeded_rate"):
        assert any(line.startswith(name + " ") for line in text.splitlines())


# ---------------------------------------------------------------- admin/policies
_POLICY = {
    "policy_id": "p1", "scope": "fingerprint:x",
    "condition": {"request_fingerprint": "x"}, "action": "downroute",
}


def test_get_policies_is_open(tmp_path):
    c, _ = _client(tmp_path)
    r = c.get("/admin/policies")
    assert r.status_code == 200
    assert "enforce" in r.json() and "policies" in r.json()


def test_post_policies_fails_closed_without_token(tmp_path, monkeypatch):
    monkeypatch.delenv("AEGIS_ADMIN_TOKEN", raising=False)
    c, gw = _client(tmp_path)
    before = len(gw.policy_engine.policies)
    r = c.post("/admin/policies", json=[_POLICY])
    assert r.status_code == 401
    assert len(gw.policy_engine.policies) == before


def test_post_policies_open_when_local_opt_in(tmp_path, monkeypatch):
    monkeypatch.delenv("AEGIS_ADMIN_TOKEN", raising=False)
    c, gw = _client(tmp_path, allow_insecure_local_admin=True)
    r = c.post("/admin/policies", json=[_POLICY])
    assert r.status_code == 200
    assert r.json() == {"ok": True, "count": 1}
    assert len(gw.policy_engine.policies) == 1


def test_post_policies_accepts_wrapped_dict(tmp_path, monkeypatch):
    monkeypatch.delenv("AEGIS_ADMIN_TOKEN", raising=False)
    c, gw = _client(tmp_path, allow_insecure_local_admin=True)
    r = c.post("/admin/policies", json={"policies": [_POLICY]})
    assert r.status_code == 200
    assert len(gw.policy_engine.policies) == 1


def test_post_policies_invalid_payload_returns_400(tmp_path, monkeypatch):
    monkeypatch.delenv("AEGIS_ADMIN_TOKEN", raising=False)
    c, _ = _client(tmp_path, allow_insecure_local_admin=True)
    # missing required fields for Policy.from_dict -> 400, never 500
    r = c.post("/admin/policies", json=[{"scope": "only"}])
    assert r.status_code == 400
    assert "error" in r.json()


def test_post_policies_non_object_items_returns_400(tmp_path, monkeypatch):
    monkeypatch.delenv("AEGIS_ADMIN_TOKEN", raising=False)
    c, _ = _client(tmp_path, allow_insecure_local_admin=True)
    r = c.post("/admin/policies", json=[1, 2, 3])
    assert r.status_code == 400


def test_post_policies_requires_token_when_set(tmp_path, monkeypatch):
    monkeypatch.setenv("AEGIS_ADMIN_TOKEN", "secret")
    c, _ = _client(tmp_path)
    assert c.post("/admin/policies", json=[_POLICY]).status_code == 401
    assert c.post("/admin/policies", json=[_POLICY],
                  headers={"Authorization": "Bearer wrong"}).status_code == 401
    ok = c.post("/admin/policies", json=[_POLICY],
                headers={"Authorization": "Bearer secret"})
    assert ok.status_code == 200
