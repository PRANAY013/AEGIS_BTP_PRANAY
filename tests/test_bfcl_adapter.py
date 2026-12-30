from __future__ import annotations

import sys
import types

from benchmarks.bfcl import aegis_bfcl


class _FakeOpenAIHandler:
    def __init__(self, model_name, temperature):
        self.model_name = model_name
        self.temperature = temperature


class _FakeOpenAI:
    captured = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        _FakeOpenAI.captured.append(kwargs)


def _patch_bfcl(monkeypatch):
    monkeypatch.setattr(aegis_bfcl, "_import_bfcl", lambda: ({}, object, _FakeOpenAIHandler))
    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=_FakeOpenAI))
    _FakeOpenAI.captured.clear()


def test_aegis_handler_ignores_upstream_base_url(monkeypatch):
    _patch_bfcl(monkeypatch)
    monkeypatch.setenv("AEGIS_BASE_URL", "https://api.groq.com/openai/v1")
    monkeypatch.delenv("AEGIS_BFCL_BASE_URL", raising=False)
    monkeypatch.delenv("AEGIS_GATEWAY_API_KEY", raising=False)

    handler_cls = aegis_bfcl._make_handler(
        ("AEGIS_BFCL_BASE_URL",),
        ("AEGIS_GATEWAY_API_KEY",),
        "http://127.0.0.1:8080/v1",
        "openai/gpt-oss-120b",
    )
    handler = handler_cls("groq-openai-gpt-oss-120b-aegis-FC", 0.001)

    assert _FakeOpenAI.captured[0]["base_url"] == "http://127.0.0.1:8080/v1"
    assert _FakeOpenAI.captured[0]["api_key"] == "dummy"
    assert handler.api_model == "openai/gpt-oss-120b"


def test_register_models_supports_qwen_preset(monkeypatch):
    _patch_bfcl(monkeypatch)
    mapping = {}
    monkeypatch.setattr(
        aegis_bfcl, "_import_bfcl",
        lambda: (mapping, lambda **kw: types.SimpleNamespace(**kw), _FakeOpenAIHandler),
    )
    monkeypatch.delenv("AEGIS_BFCL_MODEL", raising=False)
    monkeypatch.setenv("AEGIS_LARGE_MODEL", "openai/gpt-oss-120b")
    monkeypatch.setenv("AEGIS_MODEL_PRESET", "qwen")
    names = aegis_bfcl.register_models()
    assert "groq-qwen-qwen3-8-27b-direct-FC" in names
    assert "groq-qwen-qwen3-8-27b-aegis-FC" in names


def test_direct_handler_uses_upstream_base_url(monkeypatch):
    _patch_bfcl(monkeypatch)
    monkeypatch.setenv("AEGIS_BASE_URL", "https://api.groq.com/openai/v1")
    monkeypatch.setenv("AEGIS_API_KEY", "test-key-only")
    monkeypatch.delenv("GROQ_BASE_URL", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    handler_cls = aegis_bfcl._make_handler(
        ("GROQ_BASE_URL", "AEGIS_BASE_URL", "OPENAI_BASE_URL"),
        ("GROQ_API_KEY", "AEGIS_API_KEY", "OPENAI_API_KEY"),
        "https://api.groq.com/openai/v1",
        "openai/gpt-oss-120b",
    )
    handler_cls("groq-openai-gpt-oss-120b-direct-FC", 0.001)

    assert _FakeOpenAI.captured[0]["base_url"] == "https://api.groq.com/openai/v1"
    assert _FakeOpenAI.captured[0]["api_key"] == "test-key-only"
