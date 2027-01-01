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
import hashlib
import json
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Optional

from .cache import (
    ExactCache,
    HeuristicVerifier,
    SemanticCache,
    cache_scope,
    exact_key,
    request_fingerprint,
    semantic_text,
    toolset_fingerprint,
)
from .embeddings import get_embedder, get_index
from .policy import (
    PROBATION, STANDARD, AgentTier, PolicyEngine,
    agent_tier_for_store, evaluate_agent_tier,
)
from .predictor import TrajectoryPredictor
from .experience import (
    MAX_LESSON_TOKENS,
    ExperienceStore,
    FlatRAGStore,
    placebo_lesson_text,
)
from .providers import (
    ChatRequest,
    ChatResponse,
    ProviderError,
    content_to_text,
    get_provider,
)
from .policy import get_router
from .schema import (
    CACHE_EXACT_HIT,
    CACHE_MISS,
    CACHE_SEMANTIC_HIT,
    KIND_LLM,
    ROUTE_LARGE,
    ROUTE_SMALL,
    SCHEMA_VERSION,
    Decision,
    Span,
    new_id,
)

logger = logging.getLogger("aegis.gateway")

# Fail-open above this fraction of requests is a red flag worth surfacing (§9.3).
FAIL_OPEN_WARN_THRESHOLD = 0.25
# Default cap on total message-content chars per HTTP request (DoS guard).
DEFAULT_MAX_REQUEST_CHARS = 1_000_000
# Bounded ring buffer of cognitive-latency samples used for gateway p50/p95.
MAX_COGNITIVE_SAMPLES = 4096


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
    ger_lessons: list = field(default_factory=list)  # compiled lessons (shadow unless ger_enforce)
    ger_lesson_ids: list = field(default_factory=list)
    atp_risk_score: Optional[float] = None
    atp_small_prob: Optional[float] = None
    atp_conformal_set: Optional[list] = None
    cognitive_latency_ms: float = 0.0   # measured control-plane overhead (pre-provider)
    budget_exceeded: bool = False
    stage_latency_ms: dict = field(default_factory=dict)
    agent_tier: str = STANDARD          # probation | standard | trusted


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


def _enriched_call(req, messages, lesson_ids, texts, namespace, agent_id,
                   max_tokens: int = MAX_LESSON_TOKENS):
    """Build (call_messages, exact_key, scope) for a context-enforced request.

    The lesson/context block is appended as a system message and the cache
    identity is computed over the ENRICHED request, so different lesson/context
    sets isolate to different keys while the recorded span fingerprint stays
    pre-enrichment. Shared by all ablation context arms (B2-B5).
    """
    max_tokens = max(1, int(max_tokens))
    lines: list[str] = []
    used_tokens = 0
    for lid, txt in zip(lesson_ids, texts):
        if txt.startswith("[AEGIS_EXPERIENCE]"):
            line = txt.replace("[AEGIS_EXPERIENCE]",
                                 f"[AEGIS_EXPERIENCE] id={lid}", 1)
        else:
            line = f"[AEGIS_EXPERIENCE] id={lid} {txt}"
        n_tok = len(line.split())
        if used_tokens + n_tok > max_tokens:
            if lines:
                break
            # Never emit an oversized first line: truncate to the budget.
            line = " ".join(line.split()[:max_tokens])
            n_tok = len(line.split())
        lines.append(line)
        used_tokens += n_tok
    call_messages = list(messages) + [{"role": "system", "content": "\n".join(lines)}]
    enriched_req = dataclasses.replace(req, messages=call_messages)
    scope = cache_scope(enriched_req, namespace=namespace, agent_id=agent_id)
    # cache_scope() intentionally excludes message text; when GER enriches the
    # prompt, include the exact lesson block in the semantic scope so changed
    # lesson sets can never serve another set's cached answer.
    block_hash = hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
    scope = hashlib.sha256(f"{scope}|{block_hash}".encode("utf-8")).hexdigest()
    return (call_messages,
            exact_key(enriched_req, namespace=namespace, agent_id=agent_id),
            scope)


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
        # M3 models are optional: missing/uncalibrated artifacts fail closed.
        self.predictor: Optional[TrajectoryPredictor] = None
        atp_path = getattr(config, "atp_model_path", "")
        if atp_path:
            try:
                self.predictor = TrajectoryPredictor.load(atp_path, self.embedder)
            except Exception:
                logger.warning("ATP artifact %s failed to load; failing closed "
                               "to ROUTE_LARGE", atp_path, exc_info=True)
                self.predictor = None
        self.router = get_router(config, self.predictor)
        self.experience: Optional[ExperienceStore] = None
        exp_path = getattr(config, "experience_path", "")
        if exp_path:
            try:
                self.experience = ExperienceStore.load(exp_path, config, self.embedder)
            except Exception:
                logger.warning("GER artifact %s failed to load; coaching disabled",
                               exp_path, exc_info=True)
                self.experience = None
        # Ablation context arms (Step 6): none | placebo | flat_rag | ger.
        self.context_mode = str(getattr(config, "context_mode", "ger") or "ger")
        if self.context_mode not in ("none", "placebo", "flat_rag", "ger"):
            raise ValueError(
                "unknown context_mode {!r}: supported values are 'none', "
                "'placebo', 'flat_rag', 'ger'".format(self.context_mode))
        self.context_enforce = bool(
            getattr(config, "context_enforce", False)
            or getattr(config, "ger_enforce", False)
        )
        self.ger_risk_gate = bool(getattr(config, "ger_risk_gate", False))
        try:
            self.context_token_budget = max(
                1, int(getattr(config, "context_token_budget", MAX_LESSON_TOKENS)))
        except (TypeError, ValueError):
            self.context_token_budget = MAX_LESSON_TOKENS
        self.flat_rag: Optional[FlatRAGStore] = None
        flat_path = getattr(config, "flat_rag_path", "")
        if flat_path:
            try:
                self.flat_rag = FlatRAGStore.load(flat_path, config, self.embedder)
            except Exception:
                logger.warning("Flat-RAG artifact %s failed to load; retrieval disabled",
                               flat_path, exc_info=True)
                self.flat_rag = None

        self.verifier = HeuristicVerifier()
        self.exact_cache = ExactCache(config)
        self.semantic_cache = SemanticCache(
            embedder=self.embedder,
            index=self.index,
            threshold=getattr(config, "similarity_threshold", 0.83),
            verifier=self.verifier,
            ttl_s=getattr(config, "cache_ttl_s", 3600.0),
            max_entries=getattr(config, "cache_max_entries", 10000),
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
            "budget_exceeded_count": 0,
            "agent_probation_requests": 0,
            "agent_standard_requests": 0,
            "agent_trusted_requests": 0,
        }
        self._cognitive_samples: deque[float] = deque(maxlen=MAX_COGNITIVE_SAMPLES)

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

    def _call_provider(self, request: ChatRequest, *, route: Optional[str] = None) -> ChatResponse:
        try:
            complete_route = getattr(self.provider, "complete_route", None)
            if callable(complete_route):
                return complete_route(request, route=route)
            return self.provider.complete(request)
        except Exception as exc:
            raise _provider_error(exc) from exc

    def _budget_ms(self) -> float:
        try:
            return float(getattr(self.config, "cognitive_budget_ms", 15.0))
        except (TypeError, ValueError):
            return 15.0

    def _elapsed_ms(self, t0: float) -> float:
        return (time.perf_counter() - t0) * 1000.0

    def _has_context_source(self, mode: str) -> bool:
        if mode == "placebo":
            return True
        if mode == "flat_rag":
            return self.flat_rag is not None
        if mode == "ger":
            return self.experience is not None
        return False

    def _query_context(self, mode: str, prefix_spans: list, stext: str,
                       tools: list, trace_id: str) -> tuple[list[str], list[str]]:
        if mode == "placebo":
            return (["placebo:0"],
                    [placebo_lesson_text(self.context_token_budget)])
        namespace = getattr(self.config, "namespace", "default")
        if mode == "flat_rag":
            if self.flat_rag is None:
                return [], []
            items = self.flat_rag.query(
                prefix_spans, stext, namespace=namespace,
                toolset_fingerprint=toolset_fingerprint(tools),
                schema_version=SCHEMA_VERSION, t=time.time(),
                source_task_id=trace_id)
            return ([f"flat:{e.excerpt_id}" for e in items],
                    [e.text for e in items])
        if mode == "ger":
            if self.experience is None:
                return [], []
            lessons = self.experience.query(
                prefix_spans, stext, namespace=namespace,
                toolset_fingerprint=toolset_fingerprint(tools),
                schema_version=SCHEMA_VERSION, t=time.time(),
                source_task_id=trace_id)
            pairs = self.experience.compile_lesson_pairs(lessons)
            return [lid for lid, _txt in pairs], [txt for _lid, txt in pairs]
        return [], []

    def _risk_gate_allows(self, prediction) -> bool:
        """B5 gate: enrich only on a calibrated ATP failure-risk set."""
        if not getattr(self, "ger_risk_gate", False):
            return True
        return bool(
            prediction is not None
            and getattr(prediction, "calibrated", False)
            and 1 in tuple(getattr(prediction, "conformal_set_fail", ()) or ())
        )

    def _chat_impl(self, messages, *, trace_id, session_id, agent_id,
                   requested_model, parent_id, cache_mode, tools, tool_choice,
                   temperature, top_p, max_tokens, stop, response_format,
                   seed, reasoning_effort=None) -> ChatResult:
        tools = tools or []
        namespace = getattr(self.config, "namespace", "default")
        budget_ms = self._budget_ms()
        stages: dict[str, float] = {"norm_ms": 0.0, "embed_ms": 0.0, "ann_ms": 0.0,
                                    "verify_ms": 0.0, "route_ms": 0.0,
                                    "atp_ms": 0.0, "ger_ms": 0.0}
        budget_exceeded = False
        t0 = time.perf_counter()
        # Cache identity uses the REQUESTED model (or explicit "auto"), never the
        # routed model, so tiny-model output cannot poison a large-model key.
        req = ChatRequest(
            model=requested_model or "auto", messages=messages, tools=tools,
            tool_choice=tool_choice, temperature=temperature, top_p=top_p,
            max_tokens=max_tokens, stop=stop, response_format=response_format,
            seed=seed, reasoning_effort=reasoning_effort,
        )

        # 1) keys, timing each stage so hit latency is honest. The embedding is
        # computed lazily (after an exact hit has been ruled out) and reused by
        # the semantic cache, ATP featurizer, and cache population.
        t_stage = time.perf_counter()
        ekey = exact_key(req, namespace=namespace, agent_id=agent_id)
        scope = cache_scope(req, namespace=namespace, agent_id=agent_id)
        fp = request_fingerprint(req)
        stext = semantic_text(req)
        stages["norm_ms"] = (time.perf_counter() - t_stage) * 1000.0
        embedding: Optional[Any] = None

        def _embed():
            nonlocal embedding
            if embedding is None:
                t_emb = time.perf_counter()
                embedding = self.embedder.embed(stext)
                stages["embed_ms"] = (time.perf_counter() - t_emb) * 1000.0
            return embedding

        # 1b) deterministic agent trust tier (promotion / quarantine).
        if getattr(self.config, "agent_tiering", True):
            tier_info: AgentTier = agent_tier_for_store(
                self.store, agent_id,
                limit=int(getattr(self.config, "agent_recent_limit", 50)),
                min_promote=int(getattr(self.config, "agent_min_promote", 8)),
                promote_lcb=float(getattr(self.config, "agent_promote_lcb", 0.65)),
                min_probation=int(getattr(self.config, "agent_min_probation", 5)),
                probation_rate=float(getattr(self.config, "agent_probation_rate", 0.5)),
            )
        else:
            tier_info = evaluate_agent_tier([])
        agent_tier = tier_info.tier
        punished = agent_tier == PROBATION
        tier_key = f"agent_{agent_tier}_requests"
        if tier_key in self._metrics:
            self._metrics[tier_key] += 1

        # 2) resolve cache mode + policy (shadow vs enforce).
        mode = cache_mode or self.config.default_cache_mode
        if punished and mode == "semantic":
            mode = "exact"                 # quarantine removes semantic privileges
        pd = self.policy_engine.decide({"request_fingerprint": fp})
        policy_applied = ",".join(pd.applied_ids) if pd.applied_ids else None
        shadow = not self.policy_engine.enforce
        force_small = False
        if self.policy_engine.enforce and not punished:
            # An explicit per-request cache_mode override is authoritative.
            if pd.cache_eligible and cache_mode is None:
                mode = "semantic"          # upgrade to the opt-in semantic cache
            if pd.downroute:
                force_small = True         # force the cheap model

        cache_result = CACHE_MISS
        similarity = 0.0
        verifier_pass: Optional[bool] = None
        served: Optional[ChatResponse] = None
        route = ROUTE_LARGE
        ger_lesson_ids: list[str] = []
        ger_lesson_texts: list[str] = []
        atp_risk_score: Optional[float] = None
        atp_small_prob: Optional[float] = None
        atp_conformal_set: Optional[list] = None
        cognitive_ms = self._elapsed_ms(t0)

        # ATP prediction is computed lazily once and reused by the B5 risk gate
        # (pre-lookup) and the miss-path router decision, so gating never pays
        # for a second predictor inference.
        prefix_spans = None
        atp_decision = None
        atp_prediction = None

        def _prefix_spans():
            nonlocal prefix_spans
            if prefix_spans is None:
                prefix_spans = (
                    self.store.spans_for(trace_id)
                    if hasattr(self.store, "spans_for") else []
                )
            return prefix_spans

        def _ensure_prediction():
            nonlocal atp_decision, atp_prediction, atp_risk_score
            nonlocal atp_small_prob, atp_conformal_set
            if atp_decision is not None:
                return atp_decision
            router_decide = getattr(self.router, "decide", None)
            if not callable(router_decide):
                atp_decision = (ROUTE_LARGE, None)
                return atp_decision
            predictor = getattr(self.router, "predictor", None)
            calibrated = bool(
                predictor is not None
                and getattr(predictor, "calibrated", False)
            )
            t_atp = time.perf_counter()
            try:
                decided_route, pred = router_decide(
                    _prefix_spans(), stext, tools, request_embedding=embedding)
            except TypeError:
                decided_route, pred = router_decide(
                    _prefix_spans(), stext, tools)
            elapsed_atp = (time.perf_counter() - t_atp) * 1000.0
            if (calibrated and pred is not None
                    and getattr(pred, "calibrated", False)):
                stages["atp_ms"] = elapsed_atp
                atp_risk_score = float(pred.risk_score)
                atp_small_prob = float(pred.p_small)
                atp_conformal_set = list(pred.conformal_set_small)
            else:
                # Fail-closed router: record the conformal abstention only;
                # never fabricate calibrated probabilities/timings.
                stages["route_ms"] = elapsed_atp
                atp_conformal_set = (list(pred.conformal_set_small)
                                     if pred is not None else None)
            atp_prediction = pred
            atp_decision = (decided_route, pred)
            return atp_decision

        # 2b) Context-enforced mode (GER / flat-RAG / placebo; B2-B5): decide
        # injection BEFORE cache lookup so the lookup key is the enriched key
        # the response will be stored under. Shadow mode (default) is unchanged:
        # keys stay pre-enrichment and context runs on miss. B5 additionally
        # gates GER on a calibrated ATP failure-risk set and fails closed when
        # the predictor is missing/uncalibrated.
        lookup_ekey, lookup_scope = ekey, scope
        context_precomputed = False
        context_mode = getattr(self, "context_mode", "ger")
        context_enforce = getattr(self, "context_enforce", False)
        if (context_enforce and context_mode != "none" and not punished
                and mode in ("exact", "semantic")
                and self._elapsed_ms(t0) <= budget_ms):
            allow_context = True
            if self.ger_risk_gate:
                if callable(getattr(self.router, "decide", None)):
                    if embedding is None:
                        _embed()
                    if self._elapsed_ms(t0) <= budget_ms:
                        _ensure_prediction()
                    else:
                        budget_exceeded = True
                allow_context = (not budget_exceeded
                                 and self._risk_gate_allows(atp_prediction))
            if allow_context and self._has_context_source(context_mode):
                t_ger = time.perf_counter()
                ger_lesson_ids, ger_lesson_texts = self._query_context(
                    context_mode, _prefix_spans(), stext, tools, trace_id)
                stages["ger_ms"] = (time.perf_counter() - t_ger) * 1000.0
                if ger_lesson_texts:
                    _, lookup_ekey, lookup_scope = _enriched_call(
                        req, messages, ger_lesson_ids, ger_lesson_texts,
                        namespace, agent_id,
                        max_tokens=self.context_token_budget,
                    )
            context_precomputed = True

        # 3) exact cache (always safe) — consulted for exact/semantic modes.
        if mode in ("exact", "semantic"):
            hit_resp = self.exact_cache.get(lookup_ekey)
            if punished and hit_resp is not None \
                    and (hit_resp.origin_route or ROUTE_LARGE) == ROUTE_SMALL:
                # Quarantine: a probation agent never serves a small-model
                # answer from cache; only large-origin exact hits are safe.
                hit_resp = None
            if hit_resp is not None:
                cognitive_ms = self._elapsed_ms(t0)
                served = _hit_copy(hit_resp, cognitive_ms)
                cache_result = CACHE_EXACT_HIT
                route = hit_resp.origin_route or ROUTE_LARGE
                self._metrics["exact_hits"] += 1
                self._metrics["cost_saved"] += hit_resp.cost  # money avoided
                # Reuse the stored embedding (if any) solely for span recording.
                if embedding is None:
                    embedding = self.exact_cache.embedding_for(lookup_ekey)
            # 4) semantic cache (opt-in) — only if no exact hit and mode==semantic.
            elif mode == "semantic":
                if self._elapsed_ms(t0) > budget_ms:
                    # Budget spent before the optional ANN/verify stages: skip
                    # them and escalate to the large model (DESIGN.md §6.1).
                    budget_exceeded = True
                else:
                    hit, cresp, sim, _matched, vpass = self.semantic_cache.lookup(
                        stext, _embed(), scope=lookup_scope, tools=tools, timings=stages
                    )
                    similarity = sim
                    if hit:
                        cognitive_ms = self._elapsed_ms(t0)
                        served = _hit_copy(cresp, cognitive_ms)
                        cache_result = CACHE_SEMANTIC_HIT
                        route = cresp.origin_route or ROUTE_LARGE
                        verifier_pass = True
                        self._metrics["semantic_hits"] += 1
                        self._metrics["cost_saved"] += cresp.cost
                    else:
                        # verifier failed => vpass is False; below threshold => None.
                        verifier_pass = vpass

        # 5) miss: ATP conformal routing + optional GER, then provider call.
        atp_prediction = None
        if served is None:
            # Exact/semantic misses need the embedding for cache population and
            # recording; an ATP router consumes it before the provider call too.
            atp_router = (not punished
                          and callable(getattr(self.router, "decide", None)))
            if embedding is None and (mode != "off" or atp_router):
                _embed()
            if self._elapsed_ms(t0) > budget_ms:
                budget_exceeded = True
            # ATP uses ONLY the causal prefix already stored for this trace
            # (already fetched above when context-enforce pre-lookup ran).
            _prefix_spans()
            router_decide = getattr(self.router, "decide", None)
            if punished:
                # Quarantined agent: no down-routing and no ATP/GER benefits.
                route = ROUTE_LARGE
            elif not budget_exceeded and callable(router_decide):
                route, atp_prediction = _ensure_prediction()
            elif not budget_exceeded:
                t_stage = time.perf_counter()
                route, _conf = self.router.route(req)
                stages["route_ms"] = (time.perf_counter() - t_stage) * 1000.0
            if budget_exceeded:
                route = ROUTE_LARGE
            elif force_small and not punished:
                route = ROUTE_SMALL

            # Context arms (GER / flat-RAG / placebo): fail-closed, causal,
            # shadow by default when not enforced. B5's calibrated ATP risk gate
            # applies here for shadow/non-precomputed paths too (abstain on
            # missing/uncalibrated predictor or failure risk not in the set).
            context_wanted = bool(
                context_mode != "none" and not punished
                and self._has_context_source(context_mode)
            )
            if context_precomputed:
                # Enforced-mode context already decided/queried pre-lookup (it
                # defines the cache key); never re-decide it here.
                context_wanted = False
            elif context_wanted and self.ger_risk_gate:
                if not callable(router_decide):
                    context_wanted = False
                else:
                    if atp_decision is None and not budget_exceeded:
                        _ensure_prediction()
                    context_wanted = (not budget_exceeded
                                      and self._risk_gate_allows(atp_prediction))
            if context_wanted and self._elapsed_ms(t0) <= budget_ms:
                t_ger = time.perf_counter()
                ger_lesson_ids, ger_lesson_texts = self._query_context(
                    context_mode, _prefix_spans(), stext, tools, trace_id)
                stages["ger_ms"] = (time.perf_counter() - t_ger) * 1000.0

            # Enforced enrichment (explicit opt-in): cache key includes context
            # ids/provenance via the enriched request; pre-enrichment keys stay
            # untouched. Shadow mode never mutates the prompt.
            call_messages = messages
            call_ekey, call_scope = ekey, scope
            if (context_enforce and context_mode != "none"
                    and ger_lesson_texts and not punished):
                call_messages, call_ekey, call_scope = _enriched_call(
                    req, messages, ger_lesson_ids, ger_lesson_texts,
                    namespace, agent_id,
                    max_tokens=self.context_token_budget,
                )

            call_model = self.config.small_model if route == ROUTE_SMALL else self.config.large_model
            call_req = ChatRequest(
                model=call_model, messages=call_messages, tools=tools,
                tool_choice=tool_choice, temperature=temperature, top_p=top_p,
                max_tokens=max_tokens, stop=stop, response_format=response_format,
                seed=seed, reasoning_effort=reasoning_effort,
            )
            # Measured control-plane overhead ends at the provider boundary.
            cognitive_ms = self._elapsed_ms(t0)
            if cognitive_ms > budget_ms:
                budget_exceeded = True
                if route == ROUTE_SMALL:
                    route = ROUTE_LARGE
                    call_model = self.config.large_model
                    call_req = dataclasses.replace(call_req, model=call_model)
            resp = self._call_provider(call_req, route=route)
            resp = dataclasses.replace(resp, origin_route=route)
            served = resp
            cache_result = CACHE_MISS
            # Populate caches with the ORIGINAL response (real cost preserved for
            # future savings accounting), stored under the request-scoped,
            # agent/namespace/toolset/param-isolated key + scope. Mode "off"
            # means off entirely: no population, so a later mode switch cannot
            # serve entries created while caching was disabled.
            if mode in ("exact", "semantic"):
                # Best-effort: a cache-store failure must never fail the
                # request (the provider already answered and was billed).
                emb_list = (embedding.tolist() if hasattr(embedding, "tolist")
                            else list(embedding) if embedding is not None else None)
                try:
                    self.exact_cache.put(call_ekey, resp, embedding=emb_list)
                except Exception:
                    logger.warning("exact cache put failed; serving uncached", exc_info=True)
                try:
                    self.semantic_cache.put(stext, embedding, resp,
                                            scope=call_scope, tools=tools)
                except Exception:
                    logger.warning("semantic cache put failed; serving uncached", exc_info=True)
            elif embedding is None:
                # Cache-off requests only need the embedding for stored spans
                # (Plane-A replay); compute it after the provider boundary so it
                # is not billed as control-plane latency.
                _embed()
            self._metrics["misses"] += 1
            self._metrics["small_routes" if route == ROUTE_SMALL else "large_routes"] += 1

        if cognitive_ms > budget_ms:
            budget_exceeded = True
        stages["total_ms"] = float(cognitive_ms)

        # 6) persist span + decision. Best-effort AFTER the provider call:
        # a recording failure must never re-enter fail-open (that would call
        # and bill the provider a second time for one request).
        span_id = new_id("sp_")
        try:
            span_id = self._record(
                span_id=span_id,
                trace_id=trace_id, parent_id=parent_id, served=served, req=req,
                ekey=ekey, fp=fp, embedding=embedding, messages=messages,
                cache_result=cache_result, similarity=similarity,
                verifier_pass=verifier_pass, route=route, policy_applied=policy_applied,
                shadow=shadow, fail_open=False,
                cognitive_latency_ms=float(cognitive_ms),
                budget_exceeded=bool(budget_exceeded),
                stage_latency_ms=dict(stages),
                atp_risk_score=atp_risk_score,
                atp_small_prob=atp_small_prob,
                atp_conformal_set=atp_conformal_set,
                ger_lesson_ids=ger_lesson_ids,
            )
        except Exception:
            logger.warning("span recording failed after provider call; "
                           "serving response unrecorded (span_id=%s)", span_id,
                           exc_info=True)
        return ChatResult(
            response=served, span_id=span_id, cache_result=cache_result,
            route_chosen=route, similarity=similarity, verifier_pass=verifier_pass,
            fail_open=False, policy_applied=policy_applied, origin_route=route,
            ger_lessons=ger_lesson_texts,
            ger_lesson_ids=ger_lesson_ids,
            atp_risk_score=atp_risk_score,
            atp_small_prob=atp_small_prob,
            atp_conformal_set=atp_conformal_set,
            cognitive_latency_ms=float(cognitive_ms),
            budget_exceeded=bool(budget_exceeded),
            stage_latency_ms=dict(stages),
            agent_tier=agent_tier,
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
        served = self._call_provider(req, route=ROUTE_LARGE)
        # Best-effort keys/embedding; guarded so recording can't re-raise.
        try:
            namespace = getattr(self.config, "namespace", "default")
            ekey = exact_key(req, namespace=namespace, agent_id=agent_id)
            fp = request_fingerprint(req)
            emb = self.embedder.embed(semantic_text(req))
        except Exception:
            ekey, fp, emb = None, None, None
        tier = STANDARD
        try:
            if getattr(self.config, "agent_tiering", True):
                tier = agent_tier_for_store(self.store, agent_id).tier
        except Exception:
            tier = STANDARD
        span_id = new_id("sp_")
        try:
            span_id = self._record(
                span_id=span_id,
                trace_id=trace_id, parent_id=parent_id, served=served, req=req,
                ekey=ekey, fp=fp, embedding=emb, messages=messages,
                cache_result=CACHE_MISS, similarity=0.0, verifier_pass=None,
                route=ROUTE_LARGE, policy_applied=None,
                shadow=not self.policy_engine.enforce, fail_open=True,
            )
        except Exception:
            logger.warning("fail-open span recording failed; serving "
                           "response unrecorded (span_id=%s)", span_id,
                           exc_info=True)
        return ChatResult(
            response=served, span_id=span_id, cache_result=CACHE_MISS,
            route_chosen=ROUTE_LARGE, similarity=0.0, verifier_pass=None,
            fail_open=True, policy_applied=None, origin_route=ROUTE_LARGE,
            agent_tier=tier,
        )

    def _record(self, *, trace_id, parent_id, served, req, ekey, fp, embedding,
                messages, cache_result, similarity, verifier_pass, route,
                policy_applied, shadow, fail_open,
                cognitive_latency_ms: float = 0.0, budget_exceeded: bool = False,
                stage_latency_ms: Optional[dict] = None,
                atp_risk_score: Optional[float] = None,
                atp_small_prob: Optional[float] = None,
                atp_conformal_set: Optional[list] = None,
                ger_lesson_ids: Optional[list] = None,
                span_id: Optional[str] = None) -> str:
        self._cognitive_samples.append(float(cognitive_latency_ms or 0.0))
        if budget_exceeded:
            self._metrics["budget_exceeded_count"] += 1
        span_id = span_id or new_id("sp_")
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
                "toolset_fingerprint": toolset_fingerprint(req.tools),
            },
            input=messages,
            output=served.text,
            tokens_in=served.tokens_in,
            tokens_out=served.tokens_out,
            cost=served.cost,
            latency_ms=served.latency_ms,
        )
        # schema v2 causal span fields (step_idx counts prior spans in this trace)
        step_idx = self.store.count_spans(trace_id) if hasattr(self.store, "count_spans") else 0
        tool_calls = list(getattr(served, "tool_calls", []) or [])
        first_tool_call_id = None
        if tool_calls and isinstance(tool_calls[0], dict):
            first_tool_call_id = tool_calls[0].get("id")
        state_hash = hashlib.sha256(
            f"{trace_id}|{step_idx}|{cache_result}|{route}".encode("utf-8")
        ).hexdigest()[:16]
        origin_route = getattr(served, "origin_route", None) or route
        span.step_idx = step_idx
        span.tool_calls = tool_calls
        span.tool_call_id = first_tool_call_id
        span.state_hash = state_hash
        span.origin_route = origin_route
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
            cognitive_latency_ms=float(cognitive_latency_ms or 0.0),
            budget_exceeded=bool(budget_exceeded),
            stage_latency_ms=dict(stage_latency_ms or {"total_ms": float(cognitive_latency_ms or 0.0)}),
            origin_route=origin_route,
            atp_risk_score=atp_risk_score,
            atp_small_prob=atp_small_prob,
            atp_conformal_set=atp_conformal_set,
            ger_lesson_ids=list(ger_lesson_ids or []),
        ))
        return span_id

    def health(self, *, probe_timeout_s: float = 1.0) -> dict:
        """Non-blocking liveness/readiness snapshot (DESIGN.md §4.2).

        Never calls generation. For HTTP backends it issues one bounded
        ``GET /models`` probe (default 1s) and, when the model list is
        available, checks the configured model is warm/listed. Mock and
        injected test providers report ``reachable=None`` (probe unsupported)
        rather than faking a network result.
        """
        def _probe(label: str, provider) -> dict:
            info: dict[str, Any] = {
                "backend": label,
                "provider_type": type(provider).__name__,
                "reachable": None,
                "model_listed": None,
                "detail": "probe_not_supported",
            }
            if type(provider).__name__ == "MockProvider":
                info["reachable"] = True
                info["model_listed"] = True
                info["detail"] = "mock_offline"
                return info
            client = getattr(provider, "_client", None)
            base = getattr(provider, "base_url", "") or ""
            if client is None or not hasattr(client, "get"):
                return info
            info["base_url"] = base
            info["detail"] = "probe_failed"
            try:
                resp = client.get("/models", timeout=probe_timeout_s)
                if getattr(resp, "status_code", 0) == 200:
                    info["reachable"] = True
                    info["detail"] = "ok"
                    wanted = (self.config.small_model if label == "small"
                              else self.config.large_model)
                    try:
                        ids = [str(d.get("id")) for d in resp.json().get("data", [])
                               if isinstance(d, dict)]
                    except Exception:
                        ids = []
                    if ids:
                        info["model_listed"] = wanted in ids
                else:
                    info["reachable"] = False
                    info["detail"] = f"http_{getattr(resp, 'status_code', '?')}"
            except Exception as exc:  # bounded probe failure is data, not a crash
                info["reachable"] = False
                info["detail"] = f"{type(exc).__name__}: {exc}"
            return info

        backends: list[dict]
        if hasattr(self.provider, "small") and hasattr(self.provider, "large"):
            backends = [_probe("small", self.provider.small),
                        _probe("large", self.provider.large)]
        else:
            backends = [_probe("provider", self.provider)]
        degraded = any(b.get("reachable") is False for b in backends)
        return {
            "status": "degraded" if degraded else "ok",
            "backends": backends,
            "small_model": getattr(self.config, "small_model", ""),
            "large_model": getattr(self.config, "large_model", ""),
            "provider": getattr(self.config, "provider", ""),
            "small_provider": getattr(self.config, "small_provider", "") or None,
            "large_provider": getattr(self.config, "large_provider", "") or None,
            "cognitive_budget_ms": self._budget_ms(),
            "metrics": self.metrics(),
        }

    def models(self) -> dict:
        """OpenAI-shaped model list: ``aegis-auto`` + configured small/large."""
        ids: list[str] = []
        for mid in ("aegis-auto",
                    getattr(self.config, "small_model", ""),
                    getattr(self.config, "large_model", "")):
            if mid and mid not in ids:
                ids.append(mid)
        return {
            "object": "list",
            "data": [{"id": mid, "object": "model", "owned_by": "aegis",
                      "created": 0} for mid in ids],
        }

    def metrics(self) -> dict:
        """Snapshot of counters plus derived rates (DESIGN.md §11.8).

        Latency percentiles are computed over a bounded ring buffer of the most
        recent ``MAX_COGNITIVE_SAMPLES`` requests. Emits a WARNING if the
        fail-open rate is unhealthily high at report time, so operators notice
        AEGIS silently degrading instead of adding value.
        """
        m = dict(self._metrics)
        requests = max(m["requests"], 1)
        m["fail_open_rate"] = m["fail_open_count"] / requests
        m["cache_hit_rate"] = (m["exact_hits"] + m["semantic_hits"]) / requests
        m["budget_exceeded_rate"] = m.get("budget_exceeded_count", 0) / requests
        samples = sorted(self._cognitive_samples)
        if samples:
            def _pct(p: float) -> float:
                idx = min(len(samples) - 1, max(0, int(p * len(samples))))
                return float(samples[idx])
            m["cognitive_latency_p50_ms"] = _pct(0.50)
            m["cognitive_latency_p95_ms"] = _pct(0.95)
            m["cognitive_latency_max_ms"] = float(samples[-1])
            m["cognitive_latency_mean_ms"] = float(sum(samples) / len(samples))
        else:
            m["cognitive_latency_p50_ms"] = 0.0
            m["cognitive_latency_p95_ms"] = 0.0
            m["cognitive_latency_max_ms"] = 0.0
            m["cognitive_latency_mean_ms"] = 0.0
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


def _request_chars(body: dict, messages: list) -> int:
    """Serialized request size proxy covering EVERY field, not just messages.

    Guards against bypassing the message-content cap with huge ``tools`` /
    ``response_format`` / model payloads.
    """
    total = _content_chars(messages)
    for key, value in body.items():
        if key == "messages":
            continue
        try:
            total += len(json.dumps(value, default=str, separators=(",", ":")))
        except Exception:
            total += len(str(value))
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
        # DoS guard: reject oversized requests before doing any work. Count
        # all serialized fields, not only messages, so huge tool schemas cannot
        # bypass the cap.
        if _request_chars(body, messages) > max_chars:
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
                "cognitive_latency_ms": result.cognitive_latency_ms,
                "budget_exceeded": result.budget_exceeded,
                "stage_latency_ms": result.stage_latency_ms or {},
                "atp_risk_score": result.atp_risk_score,
                "atp_small_prob": result.atp_small_prob,
                "atp_conformal_set": result.atp_conformal_set,
                "ger_lesson_ids": result.ger_lesson_ids or [],
                "agent_tier": result.agent_tier,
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
            ("aegis_cognitive_latency_p95_ms", "p95 measured control-plane overhead ms", m.get("cognitive_latency_p95_ms", 0.0)),
            ("aegis_budget_exceeded_count", "requests exceeding cognitive budget", m.get("budget_exceeded_count", 0)),
            ("aegis_budget_exceeded_rate", "budget_exceeded_count / requests", m.get("budget_exceeded_rate", 0.0)),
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

    @app.get("/health")
    async def health():
        """Liveness + bounded backend probe (never calls generation)."""
        import asyncio

        return await asyncio.to_thread(gateway.health)

    @app.get("/v1/models")
    async def list_models():
        """OpenAI-shaped model list: aegis-auto, small_model, large_model."""
        return gateway.models()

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
