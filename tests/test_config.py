"""Unit tests for aegis.config: env overlay, type coercion, bad-TOML handling."""
from __future__ import annotations

import pytest

from aegis.config import AegisConfig


def _write(tmp_path, text: str) -> str:
    p = tmp_path / "aegis.toml"
    p.write_text(text)
    return str(p)


def test_defaults_when_no_path():
    cfg = AegisConfig.load(None)
    assert cfg.cache_store == "memory"
    assert cfg.provider == "mock"


def test_missing_file_returns_defaults(tmp_path):
    cfg = AegisConfig.load(str(tmp_path / "nope.toml"))
    assert cfg.cache_store == "memory"


def test_bad_toml_raises_valueerror(tmp_path):
    path = _write(tmp_path, "this is = = not valid toml [[[")
    with pytest.raises(ValueError, match="invalid TOML"):
        AegisConfig.load(path)


def test_type_coercion_from_string_values(tmp_path):
    # values written as strings must be coerced to their annotated types
    path = _write(tmp_path, """
embedding_dim = "128"
similarity_threshold = "0.9"
policy_enforce = "true"
cache_ttl_s = "60"
""")
    cfg = AegisConfig.load(path)
    assert cfg.embedding_dim == 128 and isinstance(cfg.embedding_dim, int)
    assert cfg.similarity_threshold == 0.9 and isinstance(cfg.similarity_threshold, float)
    assert cfg.policy_enforce is True
    assert cfg.cache_ttl_s == 60.0 and isinstance(cfg.cache_ttl_s, float)


def test_type_coercion_failure_raises_valueerror(tmp_path):
    path = _write(tmp_path, 'embedding_dim = "not-an-int"\n')
    with pytest.raises(ValueError, match="invalid config field 'embedding_dim'"):
        AegisConfig.load(path)


def test_env_overlay_wins_over_toml(tmp_path, monkeypatch):
    path = _write(tmp_path, 'cache_store = "memory"\nprovider = "mock"\n')
    monkeypatch.setenv("AEGIS_CACHE_STORE", "redis")
    monkeypatch.setenv("AEGIS_PROVIDER", "local")
    monkeypatch.setenv("AEGIS_REDIS_URL", "redis://cache:6379/1")
    monkeypatch.setenv("AEGIS_LOCAL_BASE_URL", "http://host:1234/v1")
    monkeypatch.setenv("AEGIS_BASE_URL", "https://api.example.com")
    cfg = AegisConfig.load(path)
    assert cfg.cache_store == "redis"          # docker-compose override takes effect
    assert cfg.provider == "local"
    assert cfg.redis_url == "redis://cache:6379/1"
    assert cfg.local_base_url == "http://host:1234/v1"
    assert cfg.provider_base_url == "https://api.example.com"


def test_dotenv_is_loaded_without_overriding_env(tmp_path, monkeypatch):
    for k in ("AEGIS_PROVIDER", "AEGIS_SMALL_MODEL", "AEGIS_LARGE_MODEL"):
        monkeypatch.delenv(k, raising=False)
    (tmp_path / ".env").write_text(
        'AEGIS_PROVIDER=openai\n'
        'AEGIS_SMALL_MODEL="openai/gpt-oss-20b"\n'
        'AEGIS_LARGE_MODEL=openai/gpt-oss-120b  # inline comment\n'
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AEGIS_PROVIDER", "mock")
    cfg = AegisConfig.load("")
    assert cfg.provider == "mock"
    assert cfg.small_model == "openai/gpt-oss-20b"
    assert cfg.large_model == "openai/gpt-oss-120b"


def test_env_overlay_models(monkeypatch):
    monkeypatch.setenv("AEGIS_SMALL_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setenv("AEGIS_LARGE_MODEL", "openai/gpt-oss-120b")
    cfg = AegisConfig.load("")
    assert cfg.small_model == "openai/gpt-oss-20b"
    assert cfg.large_model == "openai/gpt-oss-120b"


def test_env_overlay_applies_without_toml(monkeypatch):
    monkeypatch.setenv("AEGIS_CACHE_STORE", "redis")
    # no file given, but env should still overlay onto the defaults
    cfg = AegisConfig.load("")
    assert cfg.cache_store == "redis"


def test_model_preset_swaps_gpt_to_qwen_and_env_model_wins(tmp_path, monkeypatch):
    path = _write(tmp_path, """
provider = "openai"
small_model = "mock-small"
large_model = "mock-large"
""")
    monkeypatch.setenv("AEGIS_MODEL_PRESET", "qwen")
    cfg = AegisConfig.load(path)
    assert cfg.model_preset == "qwen"
    assert cfg.small_model == "qwen/qwen3.8-27b"
    assert cfg.large_model == "qwen/qwen3.8-27b"
    assert cfg.reasoning_effort == "none"

    # explicit per-field env models win over the preset
    monkeypatch.setenv("AEGIS_SMALL_MODEL", "openai/gpt-oss-20b")
    cfg2 = AegisConfig.load(path)
    assert cfg2.small_model == "openai/gpt-oss-20b"
    assert cfg2.large_model == "qwen/qwen3.8-27b"


def test_dotenv_model_preset_swaps_dotenv_models_but_not_shell_explicit(tmp_path, monkeypatch):
    for k in ("AEGIS_SMALL_MODEL", "AEGIS_LARGE_MODEL", "AEGIS_MODEL_PRESET", "AEGIS_PROVIDER"):
        monkeypatch.delenv(k, raising=False)
    (tmp_path / ".env").write_text(
        "AEGIS_PROVIDER=openai\n"
        "AEGIS_SMALL_MODEL=openai/gpt-oss-20b\n"
        "AEGIS_LARGE_MODEL=openai/gpt-oss-120b\n"
    )
    monkeypatch.chdir(tmp_path)
    # AEGIS_MODEL_PRESET set in the caller's shell wins over .env's model lines.
    monkeypatch.setenv("AEGIS_MODEL_PRESET", "qwen")
    cfg = AegisConfig.load("")
    assert cfg.small_model == "qwen/qwen3.8-27b"
    assert cfg.large_model == "qwen/qwen3.8-27b"
    # A shell-explicit model var still wins per field.
    monkeypatch.setenv("AEGIS_LARGE_MODEL", "openai/gpt-oss-20b")
    cfg2 = AegisConfig.load("")
    assert cfg2.small_model == "qwen/qwen3.8-27b"
    assert cfg2.large_model == "openai/gpt-oss-20b"


def test_invalid_model_preset_fails_loud(monkeypatch):
    monkeypatch.setenv("AEGIS_MODEL_PRESET", "mystery")
    with pytest.raises(ValueError, match="unknown model preset"):
        AegisConfig.load("")


def test_dual_serving_defaults_empty():
    cfg = AegisConfig()
    assert cfg.small_provider == "" and cfg.large_provider == ""
    assert cfg.small_base_url == "" and cfg.large_base_url == ""
    assert cfg.pricing == {}
    assert cfg.cognitive_budget_ms == 15.0


def test_dual_serving_env_overlay(monkeypatch):
    monkeypatch.setenv("AEGIS_SMALL_PROVIDER", "local")
    monkeypatch.setenv("AEGIS_LARGE_PROVIDER", "openai")
    monkeypatch.setenv("AEGIS_SMALL_BASE_URL", "http://localhost:8001/v1")
    monkeypatch.setenv("AEGIS_LARGE_BASE_URL", "https://api.example.com/v1")
    monkeypatch.setenv("AEGIS_COGNITIVE_BUDGET_MS", "7.5")
    cfg = AegisConfig.load("")
    assert cfg.small_provider == "local"
    assert cfg.large_provider == "openai"
    assert cfg.small_base_url == "http://localhost:8001/v1"
    assert cfg.large_base_url == "https://api.example.com/v1"
    assert cfg.cognitive_budget_ms == 7.5


def test_pricing_table_array_and_dict_forms(tmp_path):
    path = _write(tmp_path, """
[pricing]
"model/a" = [0.001, 0.002]
"model/b" = { input = 0.003, output = 0.004 }
""")
    cfg = AegisConfig.load(path)
    assert cfg.pricing == {"model/a": (0.001, 0.002), "model/b": (0.003, 0.004)}


def test_pricing_table_invalid_entry_fails_loud(tmp_path):
    path = _write(tmp_path, """
[pricing]
"model/a" = "free"
""")
    with pytest.raises(ValueError, match="invalid \\[pricing\\]"):
        AegisConfig.load(path)


def test_qwen_pricing_present():
    from aegis.providers import PRICING
    assert "qwen/qwen3.8-27b" in PRICING
    assert PRICING["qwen/qwen3.8-27b"][0] > 0.0 and PRICING["qwen/qwen3.8-27b"][1] > 0.0
