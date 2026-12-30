"""LLM provider interface + a deterministic MockProvider.

The MockProvider makes the ENTIRE platform runnable offline, for free, and
reproducibly (no API keys, no network, zero cost). It encodes a hidden, stable
notion of per-prompt "difficulty" and "answer" so that:
  * exact/semantic cache hits are verifiable (same prompt -> same answer),
  * down-routing to the small model has a MEASURABLE quality cost on hard
    prompts (the small model degrades on hard prompts; the large model does not),
enabling honest Plane-B quality evaluation (DESIGN.md §7 M4).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import re
import time
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol

# price per 1k tokens (input, output)
PRICING: dict[str, tuple[float, float]] = {
    "mock-large": (0.005, 0.015),     # plausible 10x small/large split (offline mock only)
    "mock-small": (0.0005, 0.0015),
    # Groq official rates, USD per 1M tokens (checked 2026-12-28):
    #   https://console.groq.com/docs/model/openai/gpt-oss-20b   ($0.17 in / $0.36 out)
    #   https://console.groq.com/docs/model/openai/gpt-oss-120b  ($0.33 in / $0.71 out)
    # Unknown real models still fall back to DEFAULT_PRICE; add explicit rates
    # before reporting cost/savings KPIs for any other model.
    "openai/gpt-oss-20b": (0.00017, 0.00036),
    "openai/gpt-oss-120b": (0.00033, 0.00071),
    # Groq Qwen3.8 27B (checked 2026-12-29, $0.80 in / $4.00 out per 1M tokens)
    "qwen/qwen3.8-27b": (0.00080, 0.00400),
}
# simulated per-call base latency (ms) by model
LATENCY_MS: dict[str, float] = {
    "mock-large": 800.0,
    "mock-small": 250.0,
}
DEFAULT_PRICE = (0.005, 0.015)
DEFAULT_LATENCY = 800.0

logger = logging.getLogger(__name__)

#: HTTP statuses that are worth retrying (throttling + transient upstream faults)
_RETRYABLE_STATUS = frozenset({429})


@dataclass
class ChatRequest:
    model: str
    messages: list[dict]
    tools: list[dict] = field(default_factory=list)
    tool_choice: Optional[Any] = None
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 512
    stop: Optional[list[str]] = None
    response_format: Optional[Any] = None
    seed: Optional[int] = None
    reasoning_effort: Optional[str] = None


@dataclass
class ChatResponse:
    text: str
    model: str
    tokens_in: int = 0
    tokens_out: int = 0
    cost: float = 0.0
    latency_ms: float = 0.0
    finish_reason: str = "stop"
    tool_calls: list[dict] = field(default_factory=list)
    raw_message: dict = field(default_factory=dict)
    origin_route: Optional[str] = None


class ProviderError(Exception):
    """An upstream provider failure (fail-loud, never masked as empty success)."""

    def __init__(self, message: str, *, status_code: int = 502, cause: Optional[BaseException] = None):
        super().__init__(message)
        self.status_code = int(status_code)
        self.cause = cause


class LLMProvider(Protocol):
    def complete(self, request: ChatRequest) -> ChatResponse: ...


def content_to_text(value: Any) -> str:
    """Plain-text view of an OpenAI message content field.

    Accepts a string, None (assistant tool-call turns), or a content-parts list
    such as ``[{"type": "text", "text": "..."}]``.
    """
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for part in value:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "\n".join(parts)
    return ""


def prompt_text(request: ChatRequest) -> str:
    """Role-labelled plain text of a request (canonical mock-oracle view)."""
    lines: list[str] = []
    for m in request.messages or []:
        role = m.get("role", "") if isinstance(m, dict) else ""
        text = content_to_text(m.get("content")) if isinstance(m, dict) else ""
        if not text and isinstance(m, dict) and m.get("tool_calls"):
            text = json.dumps(m["tool_calls"], sort_keys=True, separators=(",", ":"))
        lines.append(f"{role}: {text}")
    return "\n".join(lines)


def _sha(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def normalize_prompt(text: str) -> str:
    """Formatting-invariant view of a prompt: lowercase, collapse whitespace,
    strip trailing punctuation. Two prompts differing ONLY in formatting map to
    the same answer -- so a semantic cache hit on a formatting variant is SAFE
    (same true answer). Deeper paraphrase-equivalence is intentionally NOT
    modelled (that needs a real model), so paraphrases still differ."""
    t = (text or "").strip().lower()
    t = re.sub(r"\s+", " ", t)
    return t.rstrip(" ?!.")


def canonical_answer(prompt: str) -> str:
    """The single 'correct' answer for a prompt (model-independent ground truth).

    Keyed on the formatting-normalized prompt, so formatting variants share an
    answer while genuinely different questions do not."""
    return f"ANS::{_sha(normalize_prompt(prompt))[:12]}"


def prompt_difficulty(prompt: str) -> int:
    """Stable difficulty 0..9 derived from the normalized prompt (>=7 == 'hard')."""
    return int(_sha("diff::" + normalize_prompt(prompt))[:6], 16) % 10


def _est_tokens(text: str) -> int:
    return max(1, len(text) // 4)


class MockProvider:
    """Deterministic, offline provider. No randomness -> reproducible benchmarks."""

    HARD_THRESHOLD = 7

    def complete(self, request: ChatRequest) -> ChatResponse:
        prompt = prompt_text(request)
        answer = canonical_answer(prompt)
        difficulty = prompt_difficulty(prompt)
        model = request.model

        # Small model degrades on hard prompts -> measurable quality delta.
        if model == "mock-small" and difficulty >= self.HARD_THRESHOLD:
            answer = answer + "::DEGRADED"

        tokens_in = _est_tokens(prompt)
        tokens_out = _est_tokens(answer)
        in_price, out_price = PRICING.get(model, DEFAULT_PRICE)
        cost = (tokens_in / 1000.0) * in_price + (tokens_out / 1000.0) * out_price
        latency = LATENCY_MS.get(model, DEFAULT_LATENCY)
        return ChatResponse(
            text=answer,
            model=model,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost=cost,
            latency_ms=latency,
        )


class OpenAICompatibleProvider:
    """Real provider speaking the OpenAI `/v1/chat/completions` shape.

    Works with OpenAI, Azure OpenAI, and any OpenAI-compatible gateway. The
    platform is designed/benchmarked against the MockProvider, so it never
    depends on a paid endpoint at its own runtime -- this is opt-in via config.
    A pre-built httpx client can be injected (used by tests + LocalLLMProvider).
    """

    #: whether a cache-hit-equivalent cost should be applied (overridden to 0 for local)
    _free = False

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        timeout: float = 60.0,
        client=None,
        *,
        max_retries: int = 3,
        retry_backoff_s: float = 0.5,
        retry_max_s: float = 8.0,
        sleep=None,
        rand=None,
        pricing: Optional[dict] = None,
    ):
        import httpx  # lazy

        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.base_url = base_url
        self._client = client or httpx.Client(base_url=base_url, timeout=timeout, headers=headers)
        self.max_retries = max(0, int(max_retries))
        self.retry_backoff_s = max(0.0, float(retry_backoff_s))
        self.retry_max_s = max(0.0, float(retry_max_s))
        self._sleep = sleep or time.sleep
        self._rand = rand or random.random
        # config [pricing] rates override the built-in table (per 1k tokens)
        self.pricing = {
            str(k): (float(v[0]), float(v[1])) for k, v in (pricing or {}).items()
        }

    def _price(self, model: str, tin: int, tout: int) -> float:
        if self._free:
            return 0.0  # local model -> negligible runtime cost (the AEGIS thesis)
        in_price, out_price = self.pricing.get(
            model, PRICING.get(model, DEFAULT_PRICE)
        )
        return (tin / 1000.0) * in_price + (tout / 1000.0) * out_price

    @staticmethod
    def _is_retryable_status(status: int) -> bool:
        return status in _RETRYABLE_STATUS or 500 <= status < 600

    def _retry_delay(self, attempt: int, response=None) -> float:
        """Bounded exponential backoff with equal-jitter; honours Retry-After."""
        if response is not None:
            raw = response.headers.get("Retry-After")
            if raw:
                try:
                    return min(max(0.0, float(raw)), self.retry_max_s)
                except ValueError:
                    pass  # HTTP-date form -> fall back to exponential backoff
        cap = min(self.retry_max_s, self.retry_backoff_s * (2 ** attempt))
        return cap * (0.5 + 0.5 * self._rand())

    def _post_with_retry(self, payload: dict[str, Any]):
        import httpx  # lazy

        attempts = self.max_retries + 1
        for attempt in range(attempts):
            last = attempt == attempts - 1
            try:
                r = self._client.post("/chat/completions", json=payload)
                r.raise_for_status()
                return r
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                if last or not self._is_retryable_status(status):
                    raise
                delay = self._retry_delay(attempt, exc.response)
                logger.warning(
                    "provider HTTP %s (attempt %d/%d), retrying in %.2fs",
                    status, attempt + 1, attempts, delay,
                )
                self._sleep(delay)
            except httpx.TimeoutException:
                if last:
                    raise
                delay = self._retry_delay(attempt)
                logger.warning(
                    "provider timeout (attempt %d/%d), retrying in %.2fs",
                    attempt + 1, attempts, delay,
                )
                self._sleep(delay)
        raise AssertionError("unreachable")  # pragma: no cover

    def complete(self, request: ChatRequest) -> ChatResponse:
        t0 = time.time()
        payload: dict[str, Any] = {
            "model": request.model,
            "messages": request.messages,
            "temperature": request.temperature,
            "top_p": request.top_p,
            "max_tokens": request.max_tokens,
        }
        # Forward optional OpenAI-compatible fields only when set; never silently drop.
        if request.tools:
            payload["tools"] = request.tools
        if request.tool_choice is not None:
            payload["tool_choice"] = request.tool_choice
        if request.stop is not None:
            payload["stop"] = request.stop
        if request.response_format is not None:
            payload["response_format"] = request.response_format
        if request.seed is not None:
            payload["seed"] = request.seed
        if request.reasoning_effort:
            payload["reasoning_effort"] = request.reasoning_effort
        r = self._post_with_retry(payload)
        data = r.json()
        choice = data["choices"][0]
        message = choice.get("message") or {}
        text = content_to_text(message.get("content"))
        tool_calls = message.get("tool_calls") or []
        usage = data.get("usage", {})
        token_text = text or json.dumps(tool_calls, sort_keys=True, separators=(",", ":"))
        tin = int(usage.get("prompt_tokens", _est_tokens(prompt_text(request))))
        tout = int(usage.get("completion_tokens", _est_tokens(token_text)))
        return ChatResponse(
            text=text,
            model=data.get("model") or request.model,
            tokens_in=tin,
            tokens_out=tout,
            cost=self._price(request.model, tin, tout),
            latency_ms=(time.time() - t0) * 1000.0,
            finish_reason=choice.get("finish_reason") or "stop",
            tool_calls=list(tool_calls),
            raw_message=dict(message),
        )

    def close(self) -> None:
        """Release the underlying httpx client (idempotent)."""
        client = getattr(self, "_client", None)
        if client is not None:
            client.close()

    def __enter__(self) -> "OpenAICompatibleProvider":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class LocalLLMProvider(OpenAICompatibleProvider):
    """A LOCAL LLM server (Ollama / LM Studio / llama.cpp / vLLM).

    All of these expose the OpenAI `/v1/chat/completions` shape, so we reuse it
    with (a) no API key required and (b) zero runtime cost -- a local model is
    exactly the "negligible runtime cost" path AEGIS is built around. Point it at
    e.g. Ollama's http://localhost:11434/v1 and set config.small_model/large_model
    to local model names (e.g. "qwen2.5:1.5b" / "llama3.1:8b").
    """

    _free = True

    def __init__(self, base_url: str = "http://localhost:11434/v1", timeout: float = 120.0,
                 client=None, **retry_kwargs):
        super().__init__(base_url=base_url, api_key="", timeout=timeout, client=client,
                         **retry_kwargs)


class DualProvider:
    """Route requests to a small and/or large backend provider.

    Supports the v2 serving topologies in DESIGN.md §4.2 (local-local for
    Ollama/vLLM dual ports, or hybrid local-small + cloud-large). ``small`` and
    ``large`` may even be the same provider object. Routing prefers the explicit
    ``route`` supplied by the gateway; when absent it falls back to matching the
    request model against the configured small/large model names.
    """

    def __init__(self, small: LLMProvider, large: LLMProvider,
                 small_model: str = "", large_model: str = ""):
        self.small = small
        self.large = large
        self.small_model = small_model
        self.large_model = large_model

    def provider_for(self, model: str, route: Optional[str] = None) -> LLMProvider:
        if route == "small":
            return self.small
        if route == "large":
            return self.large
        if self.small_model and model == self.small_model:
            return self.small
        return self.large

    def complete(self, request: ChatRequest) -> ChatResponse:
        return self.provider_for(request.model).complete(request)

    def complete_route(self, request: ChatRequest, *, route: Optional[str] = None) -> ChatResponse:
        return self.provider_for(request.model, route=route).complete(request)

    def close(self) -> None:
        seen: set[int] = set()
        for p in (self.small, self.large):
            if id(p) in seen:
                continue
            seen.add(id(p))
            close = getattr(p, "close", None)
            if callable(close):
                close()

    def __enter__(self) -> "DualProvider":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def _retry_kwargs(config) -> dict:
    return {
        "max_retries": getattr(config, "provider_max_retries", 3),
        "retry_backoff_s": getattr(config, "provider_retry_backoff_s", 0.5),
        "retry_max_s": getattr(config, "provider_retry_max_s", 8.0),
    }


def _build_single_provider(config, kind: str, *, base_override: str = "") -> LLMProvider:
    if kind == "mock":
        return MockProvider()
    retry_kwargs = _retry_kwargs(config)
    if kind in ("local", "ollama"):
        base = (
            base_override
            or os.environ.get("AEGIS_LOCAL_BASE_URL")
            or getattr(config, "local_base_url", "http://localhost:11434/v1")
        )
        return LocalLLMProvider(base_url=base, **retry_kwargs)
    if kind in ("openai", "anthropic", "azure"):
        base = (
            base_override
            or os.environ.get("AEGIS_BASE_URL")
            or getattr(config, "provider_base_url", "")
        )
        if not base:
            raise ValueError(
                f"provider {kind!r} requires AEGIS_BASE_URL or config.provider_base_url"
            )
        key = os.environ.get("AEGIS_API_KEY", "")
        return OpenAICompatibleProvider(
            base_url=base, api_key=key,
            pricing=getattr(config, "pricing", None) or None,
            **retry_kwargs,
        )
    raise ValueError(
        f"unknown provider {kind!r}: supported values are "
        "'mock', 'local'/'ollama', 'openai', 'anthropic', 'azure'"
    )


def get_provider(config) -> LLMProvider:
    """Factory. Defaults to the offline MockProvider.

    provider = "mock"   -> deterministic offline (default)
             = "local" / "ollama" -> LocalLLMProvider (local model server, free)
             = "openai" / "anthropic" / "azure" -> OpenAICompatibleProvider (needs AEGIS_API_KEY)

    When any dual-serving field is set (small_provider / large_provider /
    small_base_url / large_base_url), returns a ``DualProvider`` wrapping the two
    configured backends. Unset sides fall back to the single ``provider`` config.
    """
    kind = getattr(config, "provider", "mock")
    small_kind = getattr(config, "small_provider", "") or kind
    large_kind = getattr(config, "large_provider", "") or kind
    small_base = getattr(config, "small_base_url", "") or ""
    large_base = getattr(config, "large_base_url", "") or ""
    dual_requested = bool(
        getattr(config, "small_provider", "")
        or getattr(config, "large_provider", "")
        or small_base or large_base
    )
    if not dual_requested:
        return _build_single_provider(config, kind)
    small = _build_single_provider(config, small_kind, base_override=small_base)
    large = _build_single_provider(config, large_kind, base_override=large_base)
    return DualProvider(
        small=small, large=large,
        small_model=getattr(config, "small_model", ""),
        large_model=getattr(config, "large_model", ""),
    )
