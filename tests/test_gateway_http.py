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


def _client(tmp_path, *, max_request_chars=None, provider=None):
    cfg = AegisConfig(db_path=os.path.join(tmp_path, "t.sqlite"))
    if max_request_chars is not None:
        cfg.max_request_chars = max_request_chars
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
])
def test_malformed_input_returns_400_not_500_or_200(tmp_path, body):
    c, gw = _client(tmp_path)
    r = c.post("/v1/chat/completions", json=body)
    assert r.status_code == 400, r.text
    assert "error" in r.json()
    # crucially: the gateway was NEVER invoked (no fail-open masking bad input)
    assert gw.metrics()["requests"] == 0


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


# ---------------------------------------------------------------- fail-open only for internal faults
class _RaisingProvider:
    def complete(self, request):
        raise RuntimeError("provider down")


def test_wellformed_request_still_fails_open_to_200(tmp_path):
    # A WELL-FORMED request whose provider fails internally must still 200
    # (fail-open), proving fail-open is preserved for internal faults only.
    c, gw = _client(tmp_path, provider=_RaisingProvider())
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


def test_post_policies_open_when_no_token(tmp_path, monkeypatch):
    monkeypatch.delenv("AEGIS_ADMIN_TOKEN", raising=False)
    c, gw = _client(tmp_path)
    r = c.post("/admin/policies", json=[_POLICY])
    assert r.status_code == 200
    assert r.json() == {"ok": True, "count": 1}
    assert len(gw.policy_engine.policies) == 1


def test_post_policies_accepts_wrapped_dict(tmp_path, monkeypatch):
    monkeypatch.delenv("AEGIS_ADMIN_TOKEN", raising=False)
    c, gw = _client(tmp_path)
    r = c.post("/admin/policies", json={"policies": [_POLICY]})
    assert r.status_code == 200
    assert len(gw.policy_engine.policies) == 1


def test_post_policies_invalid_payload_returns_400(tmp_path, monkeypatch):
    monkeypatch.delenv("AEGIS_ADMIN_TOKEN", raising=False)
    c, _ = _client(tmp_path)
    # missing required fields for Policy.from_dict -> 400, never 500
    r = c.post("/admin/policies", json=[{"scope": "only"}])
    assert r.status_code == 400
    assert "error" in r.json()


def test_post_policies_non_object_items_returns_400(tmp_path, monkeypatch):
    monkeypatch.delenv("AEGIS_ADMIN_TOKEN", raising=False)
    c, _ = _client(tmp_path)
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
