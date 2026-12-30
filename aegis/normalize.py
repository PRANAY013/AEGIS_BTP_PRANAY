"""Request normalization + canonical cache/replay keys.

The cache key MUST be the full normalized request (system prompt + all messages
+ tool defs + decoding params), never just the last user message (DESIGN.md §9.1,
addresses council finding C3). We expose two keys:

  * exact_key         : hash of the full request INCLUDING the requested model
                        -> safe exact-match caching.
  * request_fingerprint: hash EXCLUDING model + seed
                        -> lets semantic lookup and cross-model analysis group
                           logically-equivalent requests.

`semantic_text` is the text handed to the embedder for ANN lookup.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

from .providers import content_to_text


def _stable_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _hash(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


# decoding params that affect the output and therefore the cache identity
_PARAM_KEYS = (
    "temperature",
    "top_p",
    "max_tokens",
    "stop",
    "response_format",
    "seed",
    "tool_choice",
    "reasoning_effort",
)

# Defaults for params absent from a dict request, mirroring ChatRequest
# defaults so dict and ChatRequest forms fingerprint identically. A key
# present with value None is kept as None (only *missing* keys default).
_PARAM_DEFAULTS = {
    "temperature": 0.0,
    "top_p": 1.0,
    "max_tokens": 512,
    "stop": None,
    "response_format": None,
    "seed": None,
    "tool_choice": None,
    "reasoning_effort": None,
}


def _getter(request: Any):
    if isinstance(request, dict):
        return request.get
    return lambda k, default=None: getattr(request, k, default)


def toolset_fingerprint(tools: Any) -> str:
    """Stable fingerprint of the tool schema (part of every cache identity)."""
    return _hash(_stable_json(tools or []))[:32]


def _request_view(request: Any, include_model: bool, include_seed: bool) -> dict:
    """Build a canonical dict view of a ChatRequest-like object or dict."""
    get = _getter(request)
    view: dict[str, Any] = {
        "messages": get("messages", []) or [],
        "tools": get("tools", []) or [],
        "toolset_fingerprint": toolset_fingerprint(get("tools", []) or []),
    }
    for k in _PARAM_KEYS:
        if k == "seed" and not include_seed:
            continue
        view[k] = get(k, _PARAM_DEFAULTS[k])
    if include_model:
        view["model"] = get("model", None)
    return view


def exact_key(request: Any, *, namespace: str = "", agent_id: str = "") -> str:
    """Hash of the full normalized request + isolation scope (safe exact key)."""
    view = _request_view(request, include_model=True, include_seed=True)
    view["namespace"] = namespace
    view["agent_id"] = agent_id
    return _hash(_stable_json(view))


def cache_scope(request: Any, *, namespace: str = "", agent_id: str = "") -> str:
    """Isolation key for semantic cache entries.

    Includes namespace, agent identity, toolset fingerprint, requested model
    (or the gateway's explicit ``"auto"`` sentinel), response format, and every
    decoding parameter -- never just the embedded text.
    """
    get = _getter(request)
    scope = {
        "namespace": namespace,
        "agent_id": agent_id,
        "toolset_fingerprint": toolset_fingerprint(get("tools", []) or []),
        "model": get("model", None),
    }
    for k in _PARAM_KEYS:
        scope[k] = get(k, _PARAM_DEFAULTS[k])
    return _hash(_stable_json(scope))


def request_fingerprint(request: Any) -> str:
    """Hash excluding model + seed (semantic / cross-model grouping key)."""
    return _hash(_stable_json(_request_view(request, include_model=False, include_seed=False)))


def semantic_text(request: Any) -> str:
    """Concatenate system + user (+ tool) message content for embedding."""
    if isinstance(request, dict):
        messages = request.get("messages", []) or []
    else:
        messages = getattr(request, "messages", []) or []
    parts: list[str] = []
    for m in messages:
        if isinstance(m, dict):
            role = m.get("role", "")
            content = content_to_text(m.get("content"))
            if not content and m.get("tool_calls"):
                content = _stable_json(m["tool_calls"])
        else:
            role = getattr(m, "role", "")
            content = content_to_text(getattr(m, "content", ""))
        if content:
            parts.append(f"{role}: {content}")
    return "\n".join(parts).strip()
