"""AEGIS configuration (single source of truth, loaded from aegis.toml).

Everything has a sensible default so the whole system runs with zero config.
"""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, fields
from typing import Any, get_type_hints


# Named model presets so a single env/flag swaps the GPT-OSS pair for Qwen.
# Explicit AEGIS_SMALL_MODEL / AEGIS_LARGE_MODEL env vars still win per field.
MODEL_PRESETS: dict[str, dict[str, str]] = {
    "gpt-oss": {
        "small_model": "openai/gpt-oss-20b",
        "large_model": "openai/gpt-oss-120b",
        "reasoning_effort": "",
    },
    "qwen": {
        "small_model": "qwen/qwen3.8-27b",
        "large_model": "qwen/qwen3.8-27b",
        # Qwen3.8 on Groq emits malformed native tool calls on forced tool_choice
        # unless reasoning effort is disabled; "none" is supported by this model.
        "reasoning_effort": "none",
    },
}
_DOTENV_INJECTED: dict[str, str] = {}
_PRESET_ALIASES = {
    "gpt": "gpt-oss",
    "gpt-oss": "gpt-oss",
    "gptoss": "gpt-oss",
    "qwen": "qwen",
    "qwen3": "qwen",
}


def resolve_model_preset(preset: str | None) -> str:
    key = _PRESET_ALIASES.get(str(preset or "").strip().lower())
    if not key:
        raise ValueError(
            f"unknown model preset {preset!r}: supported values are "
            f"{', '.join(sorted(MODEL_PRESETS))}"
        )
    return key


def apply_model_preset(config, preset: str | None):
    """Apply a named model preset to a config object in place and return it."""
    if not str(preset or "").strip():
        return config
    key = resolve_model_preset(preset)
    for field_name, value in MODEL_PRESETS[key].items():
        setattr(config, field_name, value)
    config.model_preset = key
    return config


# env var -> config field name (docker-compose et al. overlay these at runtime)
_ENV_OVERLAY = {
    "AEGIS_PROVIDER": "provider",
    "AEGIS_MODEL_PRESET": "model_preset",
    "AEGIS_CACHE_STORE": "cache_store",
    "AEGIS_REDIS_URL": "redis_url",
    "AEGIS_LOCAL_BASE_URL": "local_base_url",
    "AEGIS_BASE_URL": "provider_base_url",
    "AEGIS_SMALL_MODEL": "small_model",
    "AEGIS_LARGE_MODEL": "large_model",
    "AEGIS_REASONING_EFFORT": "reasoning_effort",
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
            _DOTENV_INJECTED[key] = value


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
    model_preset: str = ""          # "" | "gpt-oss" | "qwen" (see MODEL_PRESETS)
    reasoning_effort: str = ""      # forwarded to provider if non-empty (e.g. "none")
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
        # Remember which env vars the caller set explicitly (vs. values we are
        # about to inject from .env), so an explicit AEGIS_MODEL_PRESET can swap
        # .env's model defaults while shell-explicit model vars still win.
        shell_env = {
            k for k, v in os.environ.items() if _DOTENV_INJECTED.get(k) != v
        }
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
        shell_env_fields = {
            field_name for env_key, field_name in _ENV_OVERLAY.items()
            if env_key in shell_env
        }
        # env overlay: env vars win over the TOML file (docker-compose etc.)
        for env_key, field_name in _ENV_OVERLAY.items():
            if env_key in os.environ:
                flat[field_name] = os.environ[env_key]
        # named model preset (applies before type-coercion; explicit shell env
        # vars still win per field so users can mix e.g. qwen small + gpt large)
        preset_raw = flat.get("model_preset", "")
        if str(preset_raw).strip():
            key = resolve_model_preset(preset_raw)
            flat["model_preset"] = key
            for field_name, value in MODEL_PRESETS[key].items():
                if field_name not in shell_env_fields:
                    flat[field_name] = value
        # keep only known fields and type-coerce each to its annotated type
        hints = get_type_hints(cls)
        return cls(**{
            k: _coerce(k, v, hints[k])
            for k, v in flat.items()
            if k in hints
        })

    def to_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}
