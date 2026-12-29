"""AEGIS configuration (single source of truth, loaded from aegis.toml).

Everything has a sensible default so the whole system runs with zero config.
"""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, fields
from typing import Any, get_type_hints


# env var -> config field name (docker-compose et al. overlay these at runtime)
_ENV_OVERLAY = {
    "AEGIS_PROVIDER": "provider",
    "AEGIS_CACHE_STORE": "cache_store",
    "AEGIS_REDIS_URL": "redis_url",
    "AEGIS_LOCAL_BASE_URL": "local_base_url",
    "AEGIS_BASE_URL": "provider_base_url",
    "AEGIS_SMALL_MODEL": "small_model",
    "AEGIS_LARGE_MODEL": "large_model",
    "AEGIS_PROVIDER_MAX_RETRIES": "provider_max_retries",
    "AEGIS_PROVIDER_RETRY_BACKOFF_S": "provider_retry_backoff_s",
    "AEGIS_PROVIDER_RETRY_MAX_S": "provider_retry_max_s",
    "AEGIS_NAMESPACE": "namespace",
    "AEGIS_EMBEDDER": "embedder",
    "AEGIS_ALLOW_INSECURE_LOCAL_ADMIN": "allow_insecure_local_admin",
}


def _load_dotenv(path: str = ".env") -> None:
    """Load KEY=VALUE pairs from a .env file; existing env vars win."""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            lines = fh.readlines()
    except OSError:
        return
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        else:
            value = value.split(" #", 1)[0].strip()
        if key and key not in os.environ:
            os.environ[key] = value


def _coerce(name: str, value: Any, typ: type) -> Any:
    """Coerce a raw config value to its dataclass-annotated type."""
    try:
        if typ is bool:
            if isinstance(value, bool):
                return value
            if isinstance(value, str):
                s = value.strip().lower()
                if s in ("true", "1", "yes", "on"):
                    return True
                if s in ("false", "0", "no", "off"):
                    return False
                raise ValueError(f"cannot parse bool from {value!r}")
            return bool(value)
        if typ is int:
            return int(value)
        if typ is float:
            return float(value)
        if typ is str:
            return str(value)
        return value
    except (ValueError, TypeError) as e:
        raise ValueError(f"invalid config field '{name}': {e}")


@dataclass
class AegisConfig:
    # --- storage ---
    db_path: str = "aegis.sqlite"
    artifacts_dir: str = "artifacts"

    # --- embeddings / ANN ---
    embedder: str = "hashing"       # "hashing" (default, no deps) | "st" (sentence-transformers)
    embedding_dim: int = 256
    ann: str = "brute"              # "brute" (default) | "hnsw"

    # --- cache ---
    cache_store: str = "memory"     # "memory" (default) | "redis"
    redis_url: str = "redis://localhost:6379/0"
    namespace: str = "default"      # cache isolation namespace
    default_cache_mode: str = "exact"   # per-route default: "off" | "exact" | "semantic"
    similarity_threshold: float = 0.83  # tuned on DEV split only (see DESIGN.md §11.3)
    cache_ttl_s: float = 3600.0
    cache_max_entries: int = 10000
    allow_insecure_local_admin: bool = False  # explicit dev opt-in for /admin writes

    # --- models / provider ---
    provider: str = "mock"          # "mock" (offline) | "local"/"ollama" | "openai"/"anthropic"/"azure"
    provider_base_url: str = ""     # for hosted OpenAI-compatible endpoints
    local_base_url: str = "http://localhost:11434/v1"  # local LLM server (Ollama/LM Studio/llama.cpp/vLLM)
    small_model: str = "mock-small"
    large_model: str = "mock-large"
    # bounded retry for transient upstream failures (429 / 5xx / timeout)
    provider_max_retries: int = 3
    provider_retry_backoff_s: float = 0.5
    provider_retry_max_s: float = 8.0

    # --- router ---
    router: str = "heuristic"       # "heuristic" (default) | "judge_gated" | "learned"(stretch)
    router_escalate_on_uncertainty: bool = True

    # --- policy engine ---
    policy_path: str = "artifacts/policies.json"
    policy_enforce: bool = False    # SHADOW by default (DESIGN.md §7 M2, §9.3)

    # --- judge (M4 Plane B) ---
    judge_dim: int = 256
    judge_epochs: int = 200
    judge_lr: float = 0.5

    # --- reproducibility ---
    seed: int = 42

    @classmethod
    def load(cls, path: str | None = None) -> "AegisConfig":
        """Load from a TOML file if present, else return defaults."""
        _load_dotenv()
        data: dict[str, Any] = {}
        if path:
            try:
                with open(path, "rb") as fh:
                    data = tomllib.load(fh)
            except FileNotFoundError:
                data = {}
            except tomllib.TOMLDecodeError as e:
                raise ValueError(f"invalid TOML {path}: {e}")
        # flatten one level of [section] tables into the flat dataclass
        flat: dict[str, Any] = {}
        for k, v in data.items():
            if isinstance(v, dict):
                flat.update(v)
            else:
                flat[k] = v
        # env overlay: env vars win over the TOML file (docker-compose etc.)
        for env_key, field_name in _ENV_OVERLAY.items():
            if env_key in os.environ:
                flat[field_name] = os.environ[env_key]
        # keep only known fields and type-coerce each to its annotated type
        hints = get_type_hints(cls)
        return cls(**{
            k: _coerce(k, v, hints[k])
            for k, v in flat.items()
            if k in hints
        })

    def to_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}
