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

import re
import time
from collections import Counter, OrderedDict
from dataclasses import asdict
from typing import Optional

import numpy as np

from .normalize import toolset_fingerprint
from .providers import ChatResponse
from .schema import new_id

# --- minimal-pair guard vocabulary -----------------------------------------
# Capitalized tokens that are almost always sentence-initial / function words
# rather than entities. Excluding them stops the guard from rejecting harmless
# near-duplicates like "What is X?" vs "what is X" while still catching real
# entity swaps (France -> Germany).
_ENTITY_STOPLIST = frozenset(
    {
        "The", "A", "An", "This", "That", "These", "Those", "It", "Its",
        "What", "Where", "When", "Who", "Whom", "Whose", "Why", "How", "Which",
        "Is", "Are", "Was", "Were", "Do", "Does", "Did", "Can", "Could",
        "Would", "Should", "Will", "Shall", "May", "Might", "Must", "Has",
        "Have", "Had", "If", "In", "On", "At", "To", "For", "And", "Or", "But",
        "I", "We", "You", "He", "She", "They", "My", "Your", "Our", "Their",
        "Please", "Give", "Tell", "List", "Explain", "Describe", "Write",
    }
)

_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
_NEGATION_RE = re.compile(r"\bno\b|\bnot\b|\bnever\b|\bnone\b|n't")
_WORD_RE = re.compile(r"\b[A-Za-z][A-Za-z'\-]*\b")
# Ordered word/number tokens used for the sequence guard (case/punct/space invariant).
_TOKEN_RE = re.compile(r"\b[A-Za-z][A-Za-z'\-]*\b|\d+(?:\.\d+)?")
_UNSET = object()

# Function words ignored when comparing content tokens (so pure formatting
# differences don't block a safe hit, but content-word changes do). Auxiliary
# verbs (is/was/...) are intentionally NOT here: an is->was change is a tense
# change that alters the answer, so it must be treated as a content difference.
_CONTENT_STOP = frozenset(
    "a an the of to in on at for and or "
    "how what why when where who which that this these those it its as by with from "
    "i you he she they we me my your our their".split()
)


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

    def _entity_tokens(self, text: str) -> frozenset:
        toks = _WORD_RE.findall(text)
        return frozenset(t for t in toks if t[:1].isupper() and t not in _ENTITY_STOPLIST)

    def _content_tokens(self, text: str) -> frozenset:
        """Lowercased content words (minus function words)."""
        return frozenset(
            t.lower() for t in _WORD_RE.findall(text) if t.lower() not in _CONTENT_STOP
        )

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
            return None
        self._mem.move_to_end(key)  # LRU touch
        return resp

    def put(self, key: str, resp: ChatResponse) -> None:
        if self._redis is not None:
            ttl = max(1, int(self.ttl_s)) if self.ttl_s > 0 else None
            self._redis.set(f"aegis:exact:{key}", self._to_json(resp), ex=ttl)
            return
        self._mem[key] = (resp, time.time())
        self._mem.move_to_end(key)
        while len(self._mem) > self.max_entries:
            self._mem.popitem(last=False)  # evict LRU

    def __len__(self) -> int:
        return len(self._mem)


class SemanticCache:
    """ANN-backed cache that serves the answer of a *similar* prior request.

    A lookup is a hit only when the top-1 neighbour clears the similarity
    threshold AND the verifier confirms the two prompts are a true match. Entries
    carry a timestamp so an expired top-1 is treated as a miss (the brute-force
    index has no delete, so TTL is enforced on read).
    """

    def __init__(self, embedder, index, threshold: float, verifier: HeuristicVerifier,
                 ttl_s: float = 3600.0):
        self.embedder = embedder
        self.index = index
        self.threshold = float(threshold)
        self.verifier = verifier
        self.ttl_s = float(ttl_s)
        self._entries: dict[str, dict] = {}  # id -> {query, resp, ts, scope}

    def put(self, semantic_text: str, embedding: np.ndarray, resp: ChatResponse,
            scope: Optional[str] = None, tools: Optional[list] = None) -> None:
        entry_id = new_id("sc_")
        self.index.add(entry_id, np.asarray(embedding, dtype=np.float32))
        self._entries[entry_id] = {
            "query": semantic_text,
            "resp": resp,
            "ts": time.time(),
            "scope": scope,
            "tools": tools or [],
        }

    def lookup(self, semantic_text: str, embedding: np.ndarray,
               scope: Optional[str] = None, tools: Optional[list] = None,
               timings: Optional[dict] = None):
        """Return (hit, resp, similarity, matched_query, verifier_pass).

        Only entries with the identical isolation ``scope`` are candidates, so
        tenancy/agent/toolset/model/decoding parameters can never cross-hit.
        The verifier additionally checks the canonical tool-schema fingerprint.
        If ``timings`` is given, accumulates ``ann_ms`` and ``verify_ms`` stages.
        """
        total = len(self._entries)
        if total == 0:
            return (False, None, 0.0, None, None)
        t_ann = time.perf_counter()
        candidates = self.index.query(np.asarray(embedding, dtype=np.float32), k=total)
        if timings is not None:
            timings["ann_ms"] = timings.get("ann_ms", 0.0) + (time.perf_counter() - t_ann) * 1000.0
        for entry_id, sim in candidates:
            entry = self._entries.get(entry_id)
            if entry is None:
                continue
            if entry.get("scope") != scope:
                continue
            if self.ttl_s > 0 and (time.time() - entry["ts"]) > self.ttl_s:
                return (False, None, float(sim), entry["query"], None)  # expired
            matched_query = entry["query"]
            if sim < self.threshold:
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
                return (False, None, float(sim), matched_query, False)
            return (True, entry["resp"], float(sim), matched_query, True)
        # No entry in this isolation scope.
        return (False, None, 0.0, None, None)

    def __len__(self) -> int:
        return len(self._entries)
