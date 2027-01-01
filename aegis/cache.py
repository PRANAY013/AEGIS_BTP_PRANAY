"""M2 caching layer: exact cache, semantic cache, and the safety verifier.

Safe-by-default is the whole point (DESIGN.md §5, §7 M2):
  * The **exact cache** keys on the full normalized request hash. It can only ever
    return the answer to a byte-identical request, so it is always correct.
  * The **semantic cache** is the risky one — it serves the answer of a *similar*
    (not identical) past request. To bound false hits (council finding C1), every
    candidate above the similarity threshold must ALSO pass a second-stage
    ``HeuristicVerifier`` minimal-pair guard before it is served.

Everything here is numpy-only and offline; Redis is an optional, lazily-imported
store for the exact cache. Configuring ``cache_store = "redis"`` fails loudly if
Redis is unavailable rather than silently degrading to per-process memory.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from collections import Counter, OrderedDict
from dataclasses import asdict
from typing import Any, Optional

import numpy as np

from .providers import ChatResponse, content_to_text
from .schema import new_id

# --- minimal-pair guard patterns -------------------------------------------
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
_NEGATION_RE = re.compile(r"\bno\b|\bnot\b|\bnever\b|\bnone\b|n't")
# Ordered word/number tokens used for the sequence guard (case/punct/space invariant).
_TOKEN_RE = re.compile(r"\b[A-Za-z][A-Za-z'\-]*\b|\d+(?:\.\d+)?")
_UNSET = object()


class HeuristicVerifier:
    """Minimal-pair guard: reject a semantic hit if the two prompts differ in a
    way that almost certainly changes the answer.

    We check cheap, high-precision signals (DESIGN.md §7 M2, C1 / H3):
      * **numbers** differ (multiset AND order) — "add 2 and 3" vs "add 2 and 4",
      * **negation** count differs              — "is it safe" vs "is it not safe",
      * **ordered token sequence** differs      — catches word-order swaps
        ("profit before tax" vs "tax before profit"), antonyms, tense and entity
        changes with the same unordered token set,
      * **tool-schema fingerprint** differs when tools are supplied.

    Case, whitespace and punctuation differences preserve the token sequence, so
    formatting-only variants still hit. ``verify`` is intentionally conservative:
    a wrongly-rejected hit only costs a cache miss, whereas a wrongly-served hit
    is a correctness failure.
    """

    def _numbers(self, text: str) -> Counter:
        return Counter(_NUMBER_RE.findall(text))

    def _number_sequence(self, text: str) -> tuple[str, ...]:
        return tuple(_NUMBER_RE.findall(text))

    def _negations(self, text: str) -> int:
        return len(_NEGATION_RE.findall(text.lower()))

    def _token_sequence(self, text: str) -> tuple[str, ...]:
        """Ordered, case/punctuation/whitespace-normalized word+number sequence."""
        return tuple(t.lower() for t in _TOKEN_RE.findall(text or ""))

    def verify(self, query_text: str, cached_query_text: str, *,
               tools_a=_UNSET, tools_b=_UNSET) -> bool:
        # Tools: compare the canonical schema fingerprint when supplied.
        if tools_a is not _UNSET or tools_b is not _UNSET:
            if tools_a is _UNSET or tools_b is _UNSET:
                return False
            if toolset_fingerprint(tools_a) != toolset_fingerprint(tools_b):
                return False
        if self._numbers(query_text) != self._numbers(cached_query_text):
            return False
        if self._number_sequence(query_text) != self._number_sequence(cached_query_text):
            return False
        if self._negations(query_text) != self._negations(cached_query_text):
            return False
        # Ordered sequence equality subsumes the old content-token-set check and
        # closes the word-order hole: formatting-only variants still match, while
        # reordering words with an identical token multiset is rejected.
        if self._token_sequence(query_text) != self._token_sequence(cached_query_text):
            return False
        return True


class ExactCache:
    """TTL + max-entries (LRU) map ``exact_key -> ChatResponse``.

    In-memory by default; if ``config.cache_store == "redis"`` it lazily tries to
    connect to Redis. Failure is loud (RuntimeError) instead of silently falling
    back to per-process RAM; the default ``"memory"`` store remains fully offline.
    """

    def __init__(self, config):
        self.ttl_s = float(getattr(config, "cache_ttl_s", 3600.0))
        self.max_entries = int(getattr(config, "cache_max_entries", 10000))
        self._mem: "OrderedDict[str, tuple[ChatResponse, float]]" = OrderedDict()
        # Optional request embeddings paired with exact entries so an exact hit
        # never has to re-embed the prompt for recording/replay.
        self._embeddings: "dict[str, list[float]]" = {}
        self._redis = None
        if getattr(config, "cache_store", "memory") == "redis":
            self._redis = self._try_redis(getattr(config, "redis_url", ""))

    @staticmethod
    def _try_redis(url: str):
        try:
            import redis  # lazy, optional

            client = redis.Redis.from_url(url)
            client.ping()
            return client
        except Exception as exc:
            raise RuntimeError(
                f"cache_store='redis' requested but Redis is unavailable at {url!r}: {exc}"
            ) from exc

    # --- redis (de)serialization ---
    @staticmethod
    def _to_json(resp: ChatResponse) -> str:
        import json

        return json.dumps(asdict(resp))

    @staticmethod
    def _from_json(raw) -> ChatResponse:
        import json

        return ChatResponse(**json.loads(raw))

    def get(self, key: str) -> Optional[ChatResponse]:
        if self._redis is not None:
            raw = self._redis.get(f"aegis:exact:{key}")
            return self._from_json(raw) if raw is not None else None
        item = self._mem.get(key)
        if item is None:
            return None
        resp, ts = item
        if self.ttl_s > 0 and (time.time() - ts) > self.ttl_s:
            del self._mem[key]  # expired
            self._embeddings.pop(key, None)
            return None
        self._mem.move_to_end(key)  # LRU touch
        return resp

    def embedding_for(self, key: str) -> Optional[list[float]]:
        """Stored request embedding for ``key`` (if still live), else None."""
        if self._redis is not None:
            return None
        item = self._mem.get(key)
        if item is None:
            return None
        if self.ttl_s > 0 and (time.time() - item[1]) > self.ttl_s:
            del self._mem[key]
            self._embeddings.pop(key, None)
            return None
        return self._embeddings.get(key)

    def put(self, key: str, resp: ChatResponse,
            embedding: Optional[list[float]] = None) -> None:
        if self._redis is not None:
            ttl = max(1, int(self.ttl_s)) if self.ttl_s > 0 else None
            self._redis.set(f"aegis:exact:{key}", self._to_json(resp), ex=ttl)
            return
        self._mem[key] = (resp, time.time())
        self._mem.move_to_end(key)
        if embedding is not None:
            self._embeddings[key] = list(embedding)
        else:
            self._embeddings.pop(key, None)
        while len(self._mem) > self.max_entries:
            old_key, _ = next(iter(self._mem.items()))
            self._mem.pop(old_key)
            self._embeddings.pop(old_key, None)

    def __len__(self) -> int:
        return len(self._mem)


class SemanticCache:
    """ANN-backed cache that serves the answer of a *similar* prior request.

    A lookup is a hit only when the top-1 neighbour clears the similarity
    threshold AND the verifier confirms the two prompts are a true match. Entries
    carry a timestamp so an expired candidate is deleted and the search continues
    to the next live candidate. Each isolation scope has its own bounded ANN
    index, so a lookup never scans vectors belonging to other scopes.
    """

    def __init__(self, embedder, index, threshold: float, verifier: HeuristicVerifier,
                 ttl_s: float = 3600.0, max_entries: int = 10000):
        self.embedder = embedder
        # ``index`` is the template/index for scope=None; other scopes lazily
        # get an index of the same implementation.
        self.index = index
        self._index_cls = index.__class__
        self._scope_indexes: "dict[Optional[str], object]" = {}
        self._scope_counts: "dict[Optional[str], int]" = {}
        self.threshold = float(threshold)
        self.verifier = verifier
        self.ttl_s = float(ttl_s)
        self.max_entries = int(max_entries)
        self.dim = int(getattr(embedder, "dim", 0) or 0)
        self._entries: "OrderedDict[str, dict]" = OrderedDict()  # LRU order
        self._evicted = 0

    def _index_for(self, scope: Optional[str]):
        idx = self._scope_indexes.get(scope)
        if idx is None:
            idx = self.index if scope is None else self._index_cls(dim=self.dim)
            self._scope_indexes[scope] = idx
        return idx

    def _rebuild_index(self) -> None:
        """Rebuild per-scope ANN indexes from live entries (drops evicted ids)."""
        self._scope_indexes = {}
        self._scope_counts = {}
        self._evicted = 0
        dim = self.dim or (len(next(iter(self._entries.values()))["embedding"])
                           if self._entries else 0)
        if dim <= 0:
            return
        self.dim = dim
        # Each scope gets a fresh index; scope=None keeps the public ``.index``.
        for entry_id, entry in self._entries.items():
            scope = entry.get("scope")
            idx = self._scope_indexes.get(scope)
            if idx is None:
                idx = self._index_cls(dim=dim)
                self._scope_indexes[scope] = idx
                if scope is None:
                    self.index = idx
            idx.add(entry_id, entry["embedding"])
            self._scope_counts[scope] = self._scope_counts.get(scope, 0) + 1

    def _maybe_compact(self) -> None:
        if not self._entries:
            self._rebuild_index()
            return
        if self._evicted >= max(1, self.max_entries):
            self._rebuild_index()

    def _drop(self, entry_id: str) -> None:
        entry = self._entries.pop(entry_id, None)
        if entry is not None:
            scope = entry.get("scope")
            self._scope_counts[scope] = max(0, self._scope_counts.get(scope, 0) - 1)
            self._evicted += 1

    def put(self, semantic_text: str, embedding: np.ndarray, resp: ChatResponse,
            scope: Optional[str] = None, tools: Optional[list] = None) -> None:
        entry_id = new_id("sc_")
        vec = np.asarray(embedding, dtype=np.float32)
        if not self.dim and vec.ndim == 1:
            self.dim = int(vec.shape[0])
        self._index_for(scope).add(entry_id, vec)
        self._entries[entry_id] = {
            "query": semantic_text,
            "resp": resp,
            "ts": time.time(),
            "scope": scope,
            "tools": tools or [],
            "embedding": vec.copy(),
        }
        self._scope_counts[scope] = self._scope_counts.get(scope, 0) + 1
        while self.max_entries > 0 and len(self._entries) > self.max_entries:
            old_id, _ = next(iter(self._entries.items()))
            self._drop(old_id)  # evict LRU
        self._maybe_compact()

    def lookup(self, semantic_text: str, embedding: np.ndarray,
               scope: Optional[str] = None, tools: Optional[list] = None,
               timings: Optional[dict] = None):
        """Return (hit, resp, similarity, matched_query, verifier_pass).

        Only entries with the identical isolation ``scope`` are candidates, so
        tenancy/agent/toolset/model/decoding parameters can never cross-hit.
        The verifier additionally checks the canonical tool-schema fingerprint.
        If ``timings`` is given, accumulates ``ann_ms`` and ``verify_ms`` stages.
        """
        if not self._entries or self._scope_counts.get(scope, 0) <= 0:
            return (False, None, 0.0, None, None)
        idx = self._index_for(scope)
        t_ann = time.perf_counter()
        index_total = (len(idx) if hasattr(idx, "__len__")
                       else self._scope_counts.get(scope, 0))
        candidates = idx.query(
            np.asarray(embedding, dtype=np.float32),
            k=max(1, int(index_total)),
        )
        if timings is not None:
            timings["ann_ms"] = timings.get("ann_ms", 0.0) + (time.perf_counter() - t_ann) * 1000.0
        now = time.time()
        dirty = False
        for entry_id, sim in candidates:
            entry = self._entries.get(entry_id)
            if entry is None or entry.get("scope") != scope:
                continue
            if self.ttl_s > 0 and (now - entry["ts"]) > self.ttl_s:
                self._drop(entry_id)  # expired: delete and keep searching
                dirty = True
                continue
            matched_query = entry["query"]
            if sim < self.threshold:
                if dirty:
                    self._maybe_compact()
                return (False, None, float(sim), matched_query, None)
            t_ver = time.perf_counter()
            try:
                ok = self.verifier.verify(
                    semantic_text, matched_query,
                    tools_a=tools or [], tools_b=entry.get("tools") or [],
                )
            except TypeError:
                # Custom/legacy verifier that only accepts two positional args.
                ok = self.verifier.verify(semantic_text, matched_query)
            finally:
                if timings is not None:
                    timings["verify_ms"] = (
                        timings.get("verify_ms", 0.0) + (time.perf_counter() - t_ver) * 1000.0
                    )
            if not ok:
                if dirty:
                    self._maybe_compact()
                return (False, None, float(sim), matched_query, False)
            self._entries.move_to_end(entry_id)
            if dirty:
                self._maybe_compact()
            return (True, entry["resp"], float(sim), matched_query, True)
        if dirty:
            self._maybe_compact()
        # No entry in this isolation scope.
        return (False, None, 0.0, None, None)

    def __len__(self) -> int:
        return len(self._entries)


# ---------------------------------------------------------------------------
# Request normalization + canonical cache/replay keys
# ---------------------------------------------------------------------------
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
