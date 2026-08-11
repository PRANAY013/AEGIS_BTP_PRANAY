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
)


def _request_view(request: Any, include_model: bool, include_seed: bool) -> dict:
    """Build a canonical dict view of a ChatRequest-like object or dict."""
    if isinstance(request, dict):
        get = request.get
    else:  # dataclass / object
        def get(k, default=None):
            return getattr(request, k, default)

    view: dict[str, Any] = {
        "messages": get("messages", []) or [],
        "tools": get("tools", []) or [],
    }
    for k in _PARAM_KEYS:
        if k == "seed" and not include_seed:
            continue
        view[k] = get(k, None)
    if include_model:
        view["model"] = get("model", None)
    return view


def exact_key(request: Any) -> str:
    """Hash of the full normalized request incl. requested model (safe exact key)."""
    return _hash(_stable_json(_request_view(request, include_model=True, include_seed=True)))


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
        role = m.get("role", "") if isinstance(m, dict) else getattr(m, "role", "")
        content = m.get("content", "") if isinstance(m, dict) else getattr(m, "content", "")
        if content:
            parts.append(f"{role}: {content}")
    return "\n".join(parts).strip()
