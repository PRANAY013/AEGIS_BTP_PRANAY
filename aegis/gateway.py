"""M2 · AgentGate — the always-on runtime gateway.

This is the only AEGIS component on the hot path. It transparently cuts an
agent's cost/latency by serving cache hits and down-routing easy requests, while
guaranteeing safety (DESIGN.md §7 M2, §9.3):

  * **Exact-first, then semantic.** Exact-match hits are always correct; semantic
    hits must clear the similarity threshold AND the verifier before they serve.
  * **Honest latency.** On a hit we bill zero tokens/cost and report the *measured*
    embedding+lookup overhead as latency — never a fabricated 0 ms (DESIGN.md §11.8).
  * **Honest savings.** ``cost_saved`` sums the ORIGINAL cost of each hit's stored
    entry (the money actually avoided), not a made-up figure.
  * **Policies in shadow by default.** Applied policy ids are always recorded, but
    they only change behavior when ``policy_engine.enforce`` is true (§9.3).
  * **Fail-open.** ANY internal error falls through to a direct provider call so
    AEGIS can never make an agent's request fail — it can only make it cheaper.

Core logic is numpy-only and offline. ``build_app`` (optional) lazily imports
FastAPI and is never required by the core tests.
"""
from __future__ import annotations

import dataclasses
import logging
import time
from dataclasses import dataclass
from typing import Any, Optional

from .ann import get_index
from .cache import ExactCache, HeuristicVerifier, SemanticCache
from .embeddings import get_embedder
from .normalize import cache_scope, exact_key, request_fingerprint, semantic_text
from .policy import PolicyEngine
from .providers import (
    ChatRequest,
    ChatResponse,
    ProviderError,
    content_to_text,
    get_provider,
)
from .router import get_router
from .schema import (
    CACHE_EXACT_HIT,
    CACHE_MISS,
    CACHE_SEMANTIC_HIT,
    KIND_LLM,
    ROUTE_LARGE,
    ROUTE_SMALL,
    Decision,
    Span,
    new_id,
)

logger = logging.getLogger("aegis.gateway")

# Fail-open above this fraction of requests is a red flag worth surfacing (§9.3).
FAIL_OPEN_WARN_THRESHOLD = 0.25
# Default cap on total message-content chars per HTTP request (DoS guard).
DEFAULT_MAX_REQUEST_CHARS = 1_000_000


@dataclass
class ChatResult:
    """Everything a caller (and M4) needs about how a request was served."""

    response: ChatResponse          # SERVED response (hit -> cost/tokens 0, latency=overhead)
    span_id: str                    # id of the LLM Span appended to the store
    cache_result: str               # CACHE_EXACT_HIT | CACHE_SEMANTIC_HIT | CACHE_MISS
    route_chosen: str               # ROUTE_SMALL | ROUTE_LARGE
    similarity: float
    verifier_pass: Optional[bool]
    fail_open: bool
    policy_applied: Optional[str]   # comma-joined applied policy ids, or None
    origin_route: Optional[str] = None  # route that originally produced a cache hit


def _hit_copy(resp: ChatResponse, overhead_ms: float) -> ChatResponse:
    """A served copy of a cached response: zero cost/tokens, honest overhead latency."""
    return ChatResponse(
        text=resp.text,
        model=resp.model,
        tokens_in=0,
        tokens_out=0,
        cost=0.0,
        latency_ms=overhead_ms,
        finish_reason=resp.finish_reason,
        tool_calls=list(resp.tool_calls),
        raw_message=dict(resp.raw_message),
        origin_route=resp.origin_route,
    )


def _provider_error(exc: BaseException) -> ProviderError:
    """Wrap an upstream provider exception with a 502 (bad gateway) / 503 status."""
    if isinstance(exc, ProviderError):
        return exc
    name = type(exc).__name__.lower()
    if any(k in name for k in ("timeout", "connect", "transport", "network")):
        status = 503
    elif isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        status = 503
    else:
        status = 502
    return ProviderError(f"upstream provider failed: {exc}", status_code=status, cause=exc)


class Gateway:
    def __init__(self, config, store, provider=None, embedder=None, index=None,
                 policy_engine=None):
        self.config = config
        self.store = store
        self.provider = provider or get_provider(config)
        self.embedder = embedder or get_embedder(config)
        self.index = index or get_index(config, self.embedder.dim)
        self.policy_engine = policy_engine or PolicyEngine.from_config(config)
        self.router = get_router(config)

        self.verifier = HeuristicVerifier()
        self.exact_cache = ExactCache(config)
        self.semantic_cache = SemanticCache(
            embedder=self.embedder,
            index=self.index,
            threshold=getattr(config, "similarity_threshold", 0.83),
            verifier=self.verifier,
            ttl_s=getattr(config, "cache_ttl_s", 3600.0),
        )
        self._metrics = {
            "requests": 0,
            "exact_hits": 0,
            "semantic_hits": 0,
            "misses": 0,
            "small_routes": 0,
            "large_routes": 0,
            "fail_open_count": 0,
            "cost_saved": 0.0,
        }

    # ------------------------------------------------------------------ chat
    def chat(self, messages: list[dict], *, trace_id: str, session_id: str,
             agent_id: str, requested_model: str | None = None,
             parent_id: str | None = None, cache_mode: str | None = None,
             tools: list[dict] | None = None,
             tool_choice: Any = None,
             temperature: float = 0.0, top_p: float = 1.0,
             max_tokens: int = 512, stop: Optional[list[str]] = None,
             response_format: Any = None, seed: Optional[int] = None,
             reasoning_effort: Optional[str] = None) -> ChatResult:
        self._metrics["requests"] += 1
        if reasoning_effort is None:
            reasoning_effort = getattr(self.config, "reasoning_effort", "") or None
        kwargs = dict(
            trace_id=trace_id, session_id=session_id, agent_id=agent_id,
            requested_model=requested_model, parent_id=parent_id,
            cache_mode=cache_mode, tools=tools, tool_choice=tool_choice,
            temperature=temperature, top_p=top_p, max_tokens=max_tokens,
            stop=stop, response_format=response_format, seed=seed,
            reasoning_effort=reasoning_effort,
        )
        try:
            return self._chat_impl(messages, **kwargs)
        except ProviderError:
            # Upstream provider failures are fail-loud, never masked as success.
            raise
        except Exception:
            # Fail-open: an INTERNAL AEGIS error falls through to a direct call.
            logger.warning(
                "fail-open: internal error serving well-formed request "
                "(trace_id=%s, agent_id=%s)", trace_id, agent_id, exc_info=True,
            )
            return self._fail_open(messages, **kwargs)

    def _call_provider(self, request: ChatRequest) -> ChatResponse:
        try:
            return self.provider.complete(request)
        except Exception as exc:
            raise _provider_error(exc) from exc

    def _chat_impl(self, messages, *, trace_id, session_id, agent_id,
                   requested_model, parent_id, cache_mode, tools, tool_choice,
                   temperature, top_p, max_tokens, stop, response_format,
                   seed, reasoning_effort=None) -> ChatResult:
        tools = tools or []
        namespace = getattr(self.config, "namespace", "default")
        # Cache identity uses the REQUESTED model (or explicit "auto"), never the
        # routed model, so tiny-model output cannot poison a large-model key.
        req = ChatRequest(
            model=requested_model or "auto", messages=messages, tools=tools,
            tool_choice=tool_choice, temperature=temperature, top_p=top_p,
            max_tokens=max_tokens, stop=stop, response_format=response_format,
            seed=seed, reasoning_effort=reasoning_effort,
        )

        # 1) keys + embedding, timing the embedding so hit latency is honest.
        ekey = exact_key(req, namespace=namespace, agent_id=agent_id)
        scope = cache_scope(req, namespace=namespace, agent_id=agent_id)
        fp = request_fingerprint(req)
        stext = semantic_text(req)
        t0 = time.perf_counter()
        embedding = self.embedder.embed(stext)

        # 2) resolve cache mode + policy (shadow vs enforce).
        mode = cache_mode or self.config.default_cache_mode
        pd = self.policy_engine.decide({"request_fingerprint": fp})
        policy_applied = ",".join(pd.applied_ids) if pd.applied_ids else None
        shadow = not self.policy_engine.enforce
        force_small = False
        if self.policy_engine.enforce:
            if pd.cache_eligible:
                mode = "semantic"          # upgrade to the opt-in semantic cache
            if pd.downroute:
                force_small = True         # force the cheap model

        cache_result = CACHE_MISS
        similarity = 0.0
        verifier_pass: Optional[bool] = None
        served: Optional[ChatResponse] = None
        route = ROUTE_LARGE

        # 3) exact cache (always safe) — consulted for exact/semantic modes.
        if mode in ("exact", "semantic"):
            hit_resp = self.exact_cache.get(ekey)
            if hit_resp is not None:
                overhead = (time.perf_counter() - t0) * 1000.0
                served = _hit_copy(hit_resp, overhead)
                cache_result = CACHE_EXACT_HIT
                route = hit_resp.origin_route or ROUTE_LARGE
                self._metrics["exact_hits"] += 1
                self._metrics["cost_saved"] += hit_resp.cost  # money avoided
            # 4) semantic cache (opt-in) — only if no exact hit and mode==semantic.
            elif mode == "semantic":
                hit, cresp, sim, _matched, vpass = self.semantic_cache.lookup(
                    stext, embedding, scope=scope, tools=tools
                )
                similarity = sim
                if hit:
                    overhead = (time.perf_counter() - t0) * 1000.0
                    served = _hit_copy(cresp, overhead)
                    cache_result = CACHE_SEMANTIC_HIT
                    route = cresp.origin_route or ROUTE_LARGE
                    verifier_pass = True
                    self._metrics["semantic_hits"] += 1
                    self._metrics["cost_saved"] += cresp.cost
                else:
                    # verifier failed => vpass is False; below threshold => None.
                    verifier_pass = vpass

        # 5) miss: route, call the provider, populate both caches.
        if served is None:
            if force_small:
                route = ROUTE_SMALL
            else:
                route, _conf = self.router.route(req)
            call_model = self.config.small_model if route == ROUTE_SMALL else self.config.large_model
            call_req = ChatRequest(
                model=call_model, messages=messages, tools=tools,
                tool_choice=tool_choice, temperature=temperature, top_p=top_p,
                max_tokens=max_tokens, stop=stop, response_format=response_format,
                seed=seed, reasoning_effort=reasoning_effort,
            )
            resp = self._call_provider(call_req)
            resp = dataclasses.replace(resp, origin_route=route)
            served = resp
            cache_result = CACHE_MISS
            # Populate caches with the ORIGINAL response (real cost preserved for
            # future savings accounting), stored under the request-scoped,
            # agent/namespace/toolset/param-isolated key + origin route.
            self.exact_cache.put(ekey, resp)
            self.semantic_cache.put(stext, embedding, resp, scope=scope, tools=tools)
            self._metrics["misses"] += 1
            self._metrics["small_routes" if route == ROUTE_SMALL else "large_routes"] += 1

        # 6) persist span + decision.
        span_id = self._record(
            trace_id=trace_id, parent_id=parent_id, served=served, req=req,
            ekey=ekey, fp=fp, embedding=embedding, messages=messages,
            cache_result=cache_result, similarity=similarity,
            verifier_pass=verifier_pass, route=route, policy_applied=policy_applied,
            shadow=shadow, fail_open=False,
        )
        return ChatResult(
            response=served, span_id=span_id, cache_result=cache_result,
            route_chosen=route, similarity=similarity, verifier_pass=verifier_pass,
            fail_open=False, policy_applied=policy_applied, origin_route=route,
        )

    def _fail_open(self, messages, *, trace_id, session_id, agent_id, parent_id,
                   requested_model, cache_mode, tools, tool_choice, temperature,
                   top_p, max_tokens, stop, response_format, seed,
                   reasoning_effort=None) -> ChatResult:
        self._metrics["fail_open_count"] += 1
        self._metrics["misses"] += 1
        self._metrics["large_routes"] += 1
        tools = tools or []
        model = self.config.large_model
        req = ChatRequest(
            model=model, messages=messages, tools=tools, tool_choice=tool_choice,
            temperature=temperature, top_p=top_p, max_tokens=max_tokens,
            stop=stop, response_format=response_format, seed=seed,
            reasoning_effort=reasoning_effort,
        )
        # Direct fallback to the large model. If the upstream also fails, raise
        # ProviderError (HTTP 502/503) instead of returning an empty 200.
        served = self._call_provider(req)
        # Best-effort keys/embedding; guarded so recording can't re-raise.
        try:
            namespace = getattr(self.config, "namespace", "default")
            ekey = exact_key(req, namespace=namespace, agent_id=agent_id)
            fp = request_fingerprint(req)
            emb = self.embedder.embed(semantic_text(req))
        except Exception:
            ekey, fp, emb = None, None, None
        span_id = self._record(
            trace_id=trace_id, parent_id=parent_id, served=served, req=req,
            ekey=ekey, fp=fp, embedding=emb, messages=messages,
            cache_result=CACHE_MISS, similarity=0.0, verifier_pass=None,
            route=ROUTE_LARGE, policy_applied=None, shadow=not self.policy_engine.enforce,
            fail_open=True,
        )
        return ChatResult(
            response=served, span_id=span_id, cache_result=CACHE_MISS,
            route_chosen=ROUTE_LARGE, similarity=0.0, verifier_pass=None,
            fail_open=True, policy_applied=None, origin_route=ROUTE_LARGE,
        )

    def _record(self, *, trace_id, parent_id, served, req, ekey, fp, embedding,
                messages, cache_result, similarity, verifier_pass, route,
                policy_applied, shadow, fail_open) -> str:
        span_id = new_id("sp_")
        emb_list = None
        if embedding is not None:
            emb_list = embedding.tolist() if hasattr(embedding, "tolist") else list(embedding)
        span = Span(
            span_id=span_id,
            trace_id=trace_id,
            kind=KIND_LLM,
            parent_id=parent_id,
            model=served.model,
            request_fingerprint=fp,
            exact_key=ekey,
            embedding=emb_list,
            request_params={
                "model": served.model,
                "requested_model": req.model,
                "origin_route": route,
                "temperature": req.temperature,
                "top_p": req.top_p,
                "max_tokens": req.max_tokens,
                "stop": req.stop,
                "response_format": req.response_format,
                "seed": req.seed,
                "tool_choice": req.tool_choice,
                "reasoning_effort": req.reasoning_effort,
            },
            input=messages,
            output=served.text,
            tokens_in=served.tokens_in,
            tokens_out=served.tokens_out,
            cost=served.cost,
            latency_ms=served.latency_ms,
        )
        self.store.add_span(span)
        self.store.add_decision(Decision(
            span_id=span_id,
            trace_id=trace_id,
            cache_result=cache_result,
            similarity=similarity,
            verifier_pass=verifier_pass,
            route_chosen=route,
            policy_applied=policy_applied,
            shadow=shadow,
            fail_open=fail_open,
        ))
        return span_id

    def metrics(self) -> dict:
        """Snapshot of counters plus derived rates (DESIGN.md §11.8).

        Emits a WARNING if the fail-open rate is unhealthily high at report time,
        so operators notice AEGIS silently degrading instead of adding value.
        """
        m = dict(self._metrics)
        requests = max(m["requests"], 1)
        m["fail_open_rate"] = m["fail_open_count"] / requests
        m["cache_hit_rate"] = (m["exact_hits"] + m["semantic_hits"]) / requests
        threshold = getattr(self.config, "fail_open_warn_threshold",
                            FAIL_OPEN_WARN_THRESHOLD)
        if m["fail_open_rate"] > threshold:
            logger.warning(
                "fail_open_rate %.3f exceeds threshold %.3f "
                "(fail_open_count=%d of %d requests)",
                m["fail_open_rate"], threshold, m["fail_open_count"], m["requests"],
            )
        return m


# ------------------------------------------------------------------- HTTP wrapper
def _validate_messages(messages: Any) -> Optional[str]:
    """Return an error string if ``messages`` is not a well-formed chat body, else None.

    A well-formed body is a NON-EMPTY list of dicts, each with string ``role`` and
    ``content`` that is a string, None (assistant tool-call turns), or an OpenAI
    content-parts list. Anything else is caller error -> HTTP 400.
    """
    if not isinstance(messages, list) or not messages:
        return "messages must be a non-empty list"
    for i, m in enumerate(messages):
        if not isinstance(m, dict):
            return f"messages[{i}] must be an object"
        if not isinstance(m.get("role"), str):
            return f"messages[{i}].role must be a string"
        if "content" not in m:
            return f"messages[{i}].content is required"
        content = m.get("content")
        if content is not None and not isinstance(content, (str, list)):
            return f"messages[{i}].content must be a string, null, or content-parts list"
        if isinstance(content, list):
            for j, part in enumerate(content):
                if not isinstance(part, (str, dict)):
                    return f"messages[{i}].content[{j}] must be a string or object"
        if "tool_calls" in m and m["tool_calls"] is not None and not isinstance(m["tool_calls"], list):
            return f"messages[{i}].tool_calls must be a list"
    return None


def _content_chars(messages: list) -> int:
    total = 0
    for m in messages:
        if not isinstance(m, dict):
            continue
        total += len(content_to_text(m.get("content")))
        if m.get("tool_calls"):
            total += len(str(m["tool_calls"]))
    return total


def build_app(gateway: "Gateway"):
    """Optional thin FastAPI wrapper (lazy import). Never required by core tests.

    Exposes an OpenAI-shaped chat endpoint plus ops routes. The core Gateway does
    all the work; this only translates HTTP <-> the ``chat`` contract, adds input
    validation (bad input -> 4xx, not a masked 200/500), and exposes metrics.
    """
    import os

    from fastapi import Body, FastAPI, Header  # lazy import (optional dependency)
    from fastapi.responses import JSONResponse, PlainTextResponse

    from . import __version__
    from .policy import Policy
    from .schema import new_id as _new_id

    app = FastAPI(title="AEGIS AgentGate", version=__version__)

    max_chars = getattr(gateway.config, "max_request_chars", DEFAULT_MAX_REQUEST_CHARS)

    def _err(status: int, message: str) -> JSONResponse:
        return JSONResponse(status_code=status, content={"error": message})

    # NB: this module uses `from __future__ import annotations`, so the FastAPI
    # `Request` special-param trick fails (annotations are strings). Parse the
    # JSON body explicitly via Body(...) instead.
    @app.post("/v1/chat/completions")
    async def chat_completions(body: dict = Body(...)):
        # --- input validation (finding: malformed input -> 400, not 500/masked 200) ---
        if not isinstance(body, dict):
            return _err(400, "request body must be a JSON object")
        if body.get("stream"):
            return _err(400, "streaming not supported")
        messages = body.get("messages")
        err = _validate_messages(messages)
        if err is not None:
            logger.info("POST /v1/chat/completions rejected (400): %s", err)
            return _err(400, err)
        # DoS guard: reject oversized bodies before doing any work.
        if _content_chars(messages) > max_chars:
            logger.info("POST /v1/chat/completions rejected (413): body too large")
            return _err(413, f"request too large (max {max_chars} content chars)")

        # `model` is optional here and defaults to the large model. This DIVERGES
        # from the OpenAI API (which requires `model`); it is intentional so an
        # agent can hand off model choice to AEGIS's router.
        model = body.get("model")
        agent_id = body.get("agent_id") or "http"
        logger.info(
            "POST /v1/chat/completions agent_id=%s messages=%d model=%s",
            agent_id, len(messages), model,
        )
        try:
            # Internal AEGIS faults fail open internally; upstream provider
            # failures raise ProviderError -> HTTP 502/503 (never an empty 200).
            result = gateway.chat(
                messages,
                trace_id=body.get("trace_id") or _new_id("tr_"),
                session_id=body.get("session_id") or _new_id("se_"),
                agent_id=agent_id,
                requested_model=model,
                cache_mode=body.get("cache_mode"),
                tools=body.get("tools"),
                tool_choice=body.get("tool_choice"),
                temperature=body.get("temperature", 0.0),
                top_p=body.get("top_p", 1.0),
                max_tokens=body.get("max_tokens", 512),
                stop=body.get("stop"),
                response_format=body.get("response_format"),
                seed=body.get("seed"),
                reasoning_effort=body.get("reasoning_effort"),
            )
        except ProviderError as exc:
            logger.warning("POST /v1/chat/completions upstream failure: %s", exc)
            return _err(exc.status_code, str(exc))
        r = result.response
        message: dict[str, Any] = {
            "role": "assistant",
            "content": r.text if r.text else (None if r.tool_calls else ""),
        }
        if r.tool_calls:
            message["tool_calls"] = r.tool_calls
        return {
            "id": result.span_id,
            "object": "chat.completion",
            "model": r.model,
            "choices": [{
                "index": 0,
                "message": message,
                "finish_reason": r.finish_reason,
            }],
            "usage": {
                "prompt_tokens": r.tokens_in,
                "completion_tokens": r.tokens_out,
                "total_tokens": r.tokens_in + r.tokens_out,
            },
            "aegis": {
                "cache_result": result.cache_result,
                "route_chosen": result.route_chosen,
                "similarity": result.similarity,
                "verifier_pass": result.verifier_pass,
                "fail_open": result.fail_open,
                "policy_applied": result.policy_applied,
                "cost": r.cost,
                "latency_ms": r.latency_ms,
            },
        }

    @app.get("/metrics")
    async def metrics():
        """Prometheus text exposition (dependency-free, hand-formatted)."""
        m = gateway.metrics()
        gauges = [
            ("aegis_requests", "total chat requests seen", m["requests"]),
            ("aegis_exact_hits", "exact-cache hits served", m["exact_hits"]),
            ("aegis_semantic_hits", "semantic-cache hits served", m["semantic_hits"]),
            ("aegis_misses", "cache misses (provider called)", m["misses"]),
            ("aegis_fail_open_count", "requests served via fail-open", m["fail_open_count"]),
            ("aegis_fail_open_rate", "fail_open_count / requests", m["fail_open_rate"]),
            ("aegis_cache_hit_rate", "(exact+semantic) / requests", m["cache_hit_rate"]),
            ("aegis_cost_saved", "original cost avoided by hits", m["cost_saved"]),
        ]
        lines: list[str] = []
        for name, help_text, value in gauges:
            lines.append(f"# HELP {name} {help_text}")
            lines.append(f"# TYPE {name} gauge")
            lines.append(f"{name} {value}")
        body = "\n".join(lines) + "\n"
        return PlainTextResponse(body, media_type="text/plain; version=0.0.4")

    @app.get("/stats")
    async def stats():
        """The full metrics dict as JSON (superset of the Prometheus gauges)."""
        return gateway.metrics()

    @app.get("/admin/policies")
    async def get_policies():
        # Read-only -> intentionally open (no auth).
        logger.info("GET /admin/policies")
        return {"enforce": gateway.policy_engine.enforce,
                "policies": [p.to_dict() for p in gateway.policy_engine.policies]}

    @app.post("/admin/policies")
    async def set_policies(body: Any = Body(...), authorization: str = Header(default="")):
        # --- auth: fail-closed unless a token matches or local dev explicitly opts in ---
        expected = os.environ.get("AEGIS_ADMIN_TOKEN")
        if expected:
            if authorization != f"Bearer {expected}":
                logger.info("POST /admin/policies rejected (401): bad/absent token")
                return _err(401, "unauthorized")
        elif not bool(getattr(gateway.config, "allow_insecure_local_admin", False)):
            logger.info("POST /admin/policies rejected (401): AEGIS_ADMIN_TOKEN not set")
            return _err(401, "unauthorized: AEGIS_ADMIN_TOKEN not configured")
        else:
            logger.warning(
                "POST /admin/policies accepted with NO AEGIS_ADMIN_TOKEN set "
                "(allow_insecure_local_admin=True)"
            )
        # --- validation: payload must be a list of Policy-parseable dicts ---
        if isinstance(body, list):
            raw = body
        elif isinstance(body, dict):
            raw = body.get("policies", [])
        else:
            return _err(400, "body must be a list of policies or {'policies': [...]}")
        if not isinstance(raw, list) or not all(isinstance(d, dict) for d in raw):
            return _err(400, "policies must be a list of objects")
        try:
            parsed = [Policy.from_dict(d) for d in raw]
        except (TypeError, ValueError, KeyError) as exc:
            logger.info("POST /admin/policies rejected (400): %s", exc)
            return _err(400, f"invalid policy: {exc}")
        gateway.policy_engine.policies = parsed
        logger.info("POST /admin/policies accepted: %d policies", len(parsed))
        return {"ok": True, "count": len(parsed)}

    return app
