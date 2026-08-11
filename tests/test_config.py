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


def test_env_overlay_applies_without_toml(monkeypatch):
    monkeypatch.setenv("AEGIS_CACHE_STORE", "redis")
    # no file given, but env should still overlay onto the defaults
    cfg = AegisConfig.load("")
    assert cfg.cache_store == "redis"
